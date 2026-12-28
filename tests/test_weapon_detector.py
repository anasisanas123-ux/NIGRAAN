from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.weapon_detector import WeaponDetector


def detection(label='gun', score=.7):
    return {'weapon_type': label, 'confidence': score, 'box': [.1, .1, .3, .3]}


class WeaponTests(unittest.TestCase):
    def setUp(self):
        self.detector = WeaponDetector('unused.onnx')

    def test_two_frames_are_required_and_cooldown_is_per_weapon_and_camera(self):
        d = self.detector
        d._record_result('cam_a', [detection()], 1, now=1)
        self.assertEqual(d.snapshot(), [])
        d._record_result('cam_a', [detection()], 1.5, now=1.5)
        d._record_result('cam_a', [detection()], 2, now=2)
        self.assertEqual(len(d.snapshot()), 1)
        for moment in (2.5, 3):
            d._record_result('cam_a', [detection('knife')], moment, now=moment)
        self.assertEqual({x['weapon_type'] for x in d.snapshot()}, {'gun', 'knife'})
        for moment in (3, 3.5):
            d._record_result('cam_b', [detection()], moment, now=moment)
        self.assertEqual(len(d.snapshot()), 3)

    def test_one_missed_check_does_not_cancel_a_weapon(self):
        d = self.detector
        for time, items in ((1, [detection()]), (1.5, []), (2, [detection()])):
            d._record_result('cam_a', items, time, now=time)
        self.assertEqual(len(d.snapshot()), 1)

    def test_hits_too_far_apart_and_camera_gap_do_not_alert(self):
        d = self.detector
        for time, items in ((1, [detection()]), (1.5, []), (2, []), (2.5, []), (3, []), (3.5, [detection()])):
            d._record_result('cam_a', items, time, now=time)
        self.assertEqual(d.snapshot(), [])
        d._record_result('cam_b', [detection()], 1, now=1)
        d._record_result('cam_b', [detection()], 6, now=6)
        self.assertEqual(d.snapshot(), [])

    def test_one_very_confident_detection_is_not_enough(self):
        d = self.detector
        d._record_result('cam_a', [detection(score=.99)], 1, now=1)
        self.assertEqual(d.snapshot(), [])
        frame = np.zeros((100, 200, 3), np.uint8)
        self.assertIs(d.annotate('cam_a', frame, now=1.2), frame)  # and no box is drawn

    def test_detections_that_jump_around_do_not_alert(self):
        d = self.detector
        for moment, box in ((1, [.1, .1, .2, .2]), (1.5, [.6, .5, .7, .6]), (2, [.1, .8, .2, .9])):
            d._record_result('cam_a', [{**detection(), 'box': box}], moment, now=moment)
        self.assertEqual(d.snapshot(), [])

    def test_a_weapon_moving_with_the_hand_still_alerts(self):
        d = self.detector
        for moment, x in ((1, .10), (1.5, .16)):
            d._record_result('cam_a', [{**detection(), 'box': [x, .3, x + .08, .38]}], moment, now=moment)
        self.assertEqual(len(d.snapshot()), 1)

    def test_stale_result_does_not_alert_or_remain_on_video(self):
        d = self.detector
        d._record_result('cam_a', [detection()], 1, now=1)
        d._record_result('cam_a', [detection()], 1.5, now=10)
        self.assertEqual(d.snapshot(), [])
        image = np.zeros((100, 100, 3), np.uint8)
        self.assertIs(d.annotate('cam_a', image, now=10), image)

    def test_decode_letterboxing_per_class_thresholds_and_duplicate_boxes(self):
        # Raw view is 1280x720; letterboxed image is 640x640 with 140 top pad.
        output = np.array([[
            [320, 320, 50], [320, 320, 320], [100, 100, 20], [100, 100, 20],
            [.9, .8, .1], [.1, .1, .59],
        ]], dtype=np.float32)
        found = self.detector._decode(output, 1280, 720, .5, 0, 140)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['weapon_type'], 'gun')
        np.testing.assert_allclose(found[0]['box'], [540/1280, 260/720, 740/1280, 460/720])
        output[0, 5, 2] = .8
        self.assertEqual(len(self.detector._decode(output, 1280, 720, .5, 0, 140)), 2)

    def test_invalid_model_output_is_rejected(self):
        for output in (np.zeros((1, 84, 8400)), np.full((1, 6, 1), np.nan)):
            with self.assertRaises(ValueError):
                self.detector._decode(output, 640, 640, 1, 0, 0)

    def test_pending_frames_are_replaced_and_the_queue_is_bounded(self):
        d = self.detector
        d._started = True
        frame = np.zeros((20, 20, 3), np.uint8)
        with patch('python_engine.weapon_detector.os.path.isfile', return_value=True):
            for index in range(10):
                d.update('cam_a', frame, now=index)
            self.assertEqual(len(d._pending), 1)
            for index in range(10):
                d.update(f'other_{index}', frame, now=20)
            self.assertLessEqual(len(d._pending), 4)

    def test_draw_uses_normalized_boxes_and_does_not_modify_original(self):
        self.detector._record_result('cam_a', [detection()], .5, now=.5)
        self.detector._record_result('cam_a', [detection()], 1, now=1)
        frame = np.zeros((100, 200, 3), np.uint8)
        drawn = self.detector.annotate('cam_a', frame, now=1.2)
        self.assertEqual(int(frame.sum()), 0)
        self.assertGreater(int(drawn.sum()), 0)

    def test_knife_found_only_in_a_person_crop_maps_back_to_the_full_frame(self):
        d = self.detector
        frame = np.zeros((1080, 1920, 3), np.uint8)
        seen_sizes = []

        def fake_infer(image):
            seen_sizes.append(image.shape[:2])
            if image.shape[:2] == (1080, 1920):
                return []  # too small to see in the whole frame
            # Found in the lower-right quarter of the person crop.
            return [{'weapon_type': 'knife', 'confidence': .8, 'box': [.5, .5, 1., 1.]}]

        d._infer_image = fake_infer
        person = (0.40, 0.30, 0.50, 0.80)
        found = d._infer(frame, [person])
        self.assertEqual(len(seen_sizes), 2)
        self.assertEqual(len(found), 1)
        left, top, right, bottom = d._person_crops(frame, [person])[0]
        expected = [(left + (right - left) * .5) / 1920, (top + (bottom - top) * .5) / 1080,
                    right / 1920, bottom / 1080]
        np.testing.assert_allclose(found[0]['box'], expected, atol=1e-6)

    def test_tiny_or_whole_frame_people_get_no_extra_crop_and_crops_are_capped(self):
        d = self.detector
        frame = np.zeros((1080, 1920, 3), np.uint8)
        self.assertEqual(d._person_crops(frame, [(0.5, 0.5, 0.51, 0.52)]), [])
        self.assertEqual(d._person_crops(frame, [(0.0, 0.0, 1.0, 1.0)]), [])
        many = [(0.1 * i, 0.2, 0.1 * i + 0.08, 0.9) for i in range(9)]
        self.assertEqual(len(d._person_crops(frame, many)), d.MAX_PERSON_CROPS)

    def test_same_object_from_frame_and_crop_is_reported_once(self):
        merged = WeaponDetector._merge([
            {'weapon_type': 'gun', 'confidence': .7, 'box': [.1, .1, .3, .3]},
            {'weapon_type': 'gun', 'confidence': .9, 'box': [.11, .1, .31, .3]},
            {'weapon_type': 'knife', 'confidence': .8, 'box': [.1, .1, .3, .3]}])
        self.assertEqual(sorted((m['weapon_type'], m['confidence']) for m in merged), [('gun', .9), ('knife', .8)])

    def test_people_boxes_expire(self):
        d = self.detector
        d._started = True
        frame = np.zeros((20, 20, 3), np.uint8)
        d.set_people('cam_a', [[.1, .1, .5, .9]], now=0)
        with patch('python_engine.weapon_detector.os.path.isfile', return_value=True):
            d.update('cam_a', frame, now=1)
            self.assertEqual(d._pending['cam_a'][2], [(.1, .1, .5, .9)])
            d.update('cam_a', frame, now=5)
            self.assertEqual(d._pending['cam_a'][2], [])


if __name__ == '__main__':
    unittest.main()

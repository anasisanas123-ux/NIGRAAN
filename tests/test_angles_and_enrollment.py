"""Side-view matching rules and folder-based (additive) enrollment. Offline: no models."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from python_engine import engine_api
from python_engine.arcface_recognizer import ArcFaceRecognizer
from python_engine.face_quality import FaceEvidence, assess_quality


def clear_image(height=120, width=120, seed=7):
    return np.random.default_rng(seed).integers(50, 205, (height, width, 3), dtype=np.uint8)


def face(yaw=0.0, pitch=0.0):
    return Mock(det_score=0.99, bbox=np.array([10, 10, 110, 110]),
                pose=np.array([pitch, yaw, 0.0]), embedding=np.array([1., 0., 0., 0.]))


def recognizer():
    result = ArcFaceRecognizer.__new__(ArcFaceRecognizer)
    result.gallery_lock = threading.RLock()
    result.gallery_version = 0
    result.inference_lock = threading.RLock()
    result.evidence = FaceEvidence()
    result.crop_times = {}
    result.known_embeddings, result.known_names = {}, {}
    result.known_roles, result.valid_until = {}, {}
    result.emb_ids, result.emb_matrix = [], None
    result.app = Mock()
    # A black image has no face; anything else has one clear face.
    result.app.get.side_effect = lambda image: [] if image.max() == 0 else [face()]
    return result


class SideViewRuleTests(unittest.TestCase):
    def test_front_view_uses_the_normal_threshold_and_margin(self):
        result = assess_quality(face(yaw=20), clear_image(), config)
        self.assertTrue(result['accepted'])
        self.assertFalse(result['side'])
        self.assertEqual(result['match_threshold'], config.RECOGNITION_THRESHOLD)
        self.assertEqual(result['min_margin'], config.FACE_MIN_MARGIN)

    def test_side_view_is_matched_only_with_a_stronger_score_and_wider_margin(self):
        for yaw in (60, -60):
            result = assess_quality(face(yaw=yaw), clear_image(), config)
            self.assertTrue(result['accepted'])
            self.assertTrue(result['side'])
            self.assertEqual(result['reason'], 'side_view_requires_strong_match')
            self.assertEqual(result['match_threshold'], config.FACE_SIDE_MATCH_THRESHOLD)
            self.assertEqual(result['min_margin'], config.FACE_SIDE_MIN_MARGIN)

    def test_side_view_beyond_the_match_limit_is_rejected(self):
        result = assess_quality(face(yaw=config.FACE_MAX_MATCH_POSE + 5), clear_image(), config)
        self.assertEqual(result, {'accepted': False, 'reason': 'pose'})

    def test_enrollment_still_rejects_turns_beyond_the_front_limit(self):
        result = assess_quality(face(yaw=60), clear_image(), config, enrollment=True)
        self.assertEqual(result['reason'], 'pose')
        self.assertTrue(assess_quality(face(yaw=40), clear_image(), config, enrollment=True)['accepted'])


class MarginTests(unittest.TestCase):
    def test_side_view_needs_a_wider_lead_over_the_second_person(self):
        rec = recognizer()
        rec.emb_ids = ['A', 'B']
        rec.emb_matrix = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
        probe = np.array([0.70, 0.64, np.sqrt(1 - 0.70 ** 2 - 0.64 ** 2), 0.])  # lead of 0.06
        self.assertTrue(rec._open_set_check(probe, 'A', 0.70))
        self.assertTrue(rec._open_set_check(probe, 'A', 0.70, config.FACE_MIN_MARGIN))
        self.assertFalse(rec._open_set_check(probe, 'A', 0.70, config.FACE_SIDE_MIN_MARGIN))


class FolderEnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.embeddings = tempfile.TemporaryDirectory()
        self.photos = tempfile.TemporaryDirectory()
        self.addCleanup(self.embeddings.cleanup)
        self.addCleanup(self.photos.cleanup)
        for name, value in (('EMBEDDINGS_DIR', self.embeddings.name), ('RAW_IMAGES_DIR', self.photos.name)):
            patcher = patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.folder = Path(self.photos.name) / 'S9__Test_Person'
        self.folder.mkdir()
        self.rec = recognizer()

    def save(self, name, image):
        self.assertTrue(cv2.imwrite(str(self.folder / name), image))

    def test_every_saved_photo_is_used_and_rejected_ones_are_reported(self):
        self.save('a.jpg', clear_image(seed=1))
        self.save('b.jpg', clear_image(seed=2))
        self.save('black.jpg', np.zeros((120, 120, 3), np.uint8))
        result = self.rec.enroll_from_folder('S9', 'Test Person', 'S9__Test_Person')
        self.assertEqual(result['photos'], 3)
        self.assertEqual(result['embeddings'], 2)
        self.assertEqual(result['rejected'], {'black.jpg': 'no_face'})

    def test_adding_photos_later_keeps_the_earlier_ones(self):
        self.save('first.jpg', clear_image(seed=1))
        self.assertEqual(self.rec.enroll_from_folder('S9', 'Test Person', 'S9__Test_Person')['embeddings'], 1)
        self.save('later.jpg', clear_image(seed=2))
        self.assertEqual(self.rec.enroll_from_folder('S9', 'Test Person', 'S9__Test_Person')['embeddings'], 2)
        self.assertEqual(len(np.load(Path(self.embeddings.name) / 'S9.npy')), 2)

    def test_folder_must_be_a_direct_subfolder_of_the_photo_directory(self):
        for folder in ('..', '../S9__Test_Person', 'S9__Test_Person/..', '', 'missing_folder'):
            with self.assertRaises(ValueError):
                self.rec.enroll_from_folder('S9', 'Test Person', folder)

    def test_api_enrolls_from_the_named_folder(self):
        identity = Mock()
        identity.enroll_from_folder.return_value = {'identity_id': 'S9', 'embeddings': 2, 'photos': 3}
        with patch.object(engine_api, 'identity_recognizer', identity):
            response = engine_api.app.test_client().post('/enroll-folder', json={
                'identity_id': 'S9', 'name': 'Test Person', 'folder': 'S9__Test_Person'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(identity.enroll_from_folder.call_args.args, ('S9', 'Test Person', 'S9__Test_Person'))
        identity.enroll_from_folder.side_effect = ValueError('Photo folder was not found.')
        with patch.object(engine_api, 'identity_recognizer', identity):
            response = engine_api.app.test_client().post('/enroll-folder', json={'folder': 'x'})
        self.assertEqual(response.status_code, 400)


if __name__ == '__main__':
    unittest.main()

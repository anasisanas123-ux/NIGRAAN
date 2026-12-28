from pathlib import Path
import os
import sys
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.training.dataset import DatasetError
from python_engine.training.run_video_job import best_threshold, metrics_at
from python_engine.training.video_dataset import (CLIP_FRAMES, FRAME_SIZE, import_video_dataset, load_clip,
                                                   save_clip, video_clips)
from python_engine.violence_versions import ViolenceVersions


def write_video(path, frames=60, fps=12, size=(96, 72)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), (i * 4) % 255, np.uint8))
    writer.release()


class VideoClipTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_short_long_and_unreadable_videos(self):
        write_video(self.root / 'short.avi', frames=10)
        write_video(self.root / 'one.avi', frames=58, fps=12)    # ~4.8 s -> one clip
        write_video(self.root / 'long.avi', frames=600, fps=12)  # 50 s -> capped
        (self.root / 'bad.avi').write_bytes(b'nope')
        self.assertEqual(video_clips(str(self.root / 'short.avi')), [])
        self.assertEqual(video_clips(str(self.root / 'bad.avi')), [])
        one = video_clips(str(self.root / 'one.avi'))
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0].shape, (CLIP_FRAMES, FRAME_SIZE, FRAME_SIZE, 3))
        self.assertEqual(len(video_clips(str(self.root / 'long.avi'))), 8)

    def test_clip_round_trip(self):
        ramp = np.linspace(0, 255, FRAME_SIZE, dtype=np.uint8)
        clip = np.stack([np.dstack([np.tile(ramp, (FRAME_SIZE, 1))] * 3) // (i + 1) for i in range(CLIP_FRAMES)])
        save_clip(clip, str(self.root / 'c.jpg'))
        back = load_clip(str(self.root / 'c.jpg'))
        self.assertEqual(back.shape, clip.shape)
        self.assertLess(np.abs(back.astype(int) - clip.astype(int)).mean(), 3)  # JPEG, so close not equal

    def test_import_makes_per_class_split_and_rejects_bad_layouts(self):
        for cls in ('Fight', 'NonFight'):
            for i in range(10):
                write_video(self.root / f'{cls}{i}.avi')
        with zipfile.ZipFile(self.root / 'd.zip', 'w') as z:
            for cls in ('Fight', 'NonFight'):
                for i in range(10):
                    z.write(self.root / f'{cls}{i}.avi', f'data/{cls}/{i}.avi')
            z.write(self.root / 'Fight0.avi', 'misc/unsorted.avi')
        report = import_video_dataset(str(self.root / 'd.zip'), str(self.root / 'out'), 'Demo')
        self.assertEqual(report['type'], 'violence')
        self.assertEqual(report['videos'], 20)
        self.assertEqual(report['splits']['train']['videos'], {'violent': 7, 'non_violent': 7})
        self.assertEqual(report['splits']['val']['videos'], {'violent': 2, 'non_violent': 2})
        self.assertTrue(report['has_test_split'])
        self.assertTrue(any('not in a recognised class folder' in w for w in report['warnings']))
        self.assertTrue((self.root / 'out' / 'clips.json').exists())

        with zipfile.ZipFile(self.root / 'one.zip', 'w') as z:
            z.write(self.root / 'Fight0.avi', 'Fight/0.avi')
        with self.assertRaises(DatasetError):
            import_video_dataset(str(self.root / 'one.zip'), str(self.root / 'out2'), 'x')
        self.assertFalse((self.root / 'out2').exists())


class ViolenceMetricTests(unittest.TestCase):
    def test_metrics_and_threshold_choice(self):
        probabilities = np.array([.9, .8, .3, .2, .6, .1])
        labels = np.array([1, 1, 1, 0, 0, 0])
        m = metrics_at(probabilities, labels, .5)
        self.assertEqual(m['confusion'], {'tp': 2, 'fp': 1, 'fn': 1, 'tn': 2})
        self.assertAlmostEqual(m['f1'], 0.6667, places=3)
        # 0.30 finds one more fight but one of three calm clips triggers; no false alarm is preferred
        self.assertEqual(best_threshold(probabilities, labels), 0.65)
        # without a false alarm to avoid, equal results go to the level nearest 0.5
        self.assertEqual(best_threshold(np.array([.9, .8, .1, .1]), np.array([1, 1, 0, 0])), 0.5)


class FakeClassifier:
    def __init__(self):
        self.calls = []

    def switch_model(self, path, threshold):
        self.calls.append((os.path.basename(path), threshold))


class ViolenceVersionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.incoming = root / 'incoming'
        self.incoming.mkdir()
        self.original = root / 'original.pt'
        self.original.write_bytes(b'x')
        self.classifier = FakeClassifier()
        self.versions = ViolenceVersions(str(root / 'violence'), str(self.incoming), self.classifier,
                                         str(self.original), .4)

    def tearDown(self):
        self.folder.cleanup()

    def weights(self, name):
        path = self.incoming / name
        path.write_bytes(b'w')
        return str(path)

    def test_deploy_switch_rollback_and_delete(self):
        data = self.versions.deploy(self.weights('a.pt'), .55, {'f1': .9}, 'job-1', 'Demo')
        self.assertEqual(data['active_version'], 1)
        self.assertEqual(self.classifier.calls[-1], ('v1.pt', .55))
        self.versions.activate(0)
        self.assertEqual(self.classifier.calls[-1], ('original.pt', .4))
        self.versions.activate(1)
        self.versions.delete(1)  # deleting the active version falls back to the original
        self.assertEqual(self.versions.describe()['active_version'], 0)
        self.assertEqual(self.classifier.calls[-1], ('original.pt', .4))
        with self.assertRaises(ValueError):
            self.versions.delete(0)
        with self.assertRaises(ValueError):
            self.versions.activate(7)

    def test_rejects_outside_weights_and_bad_threshold(self):
        with self.assertRaises(ValueError):
            self.versions.deploy(str(self.original), .5)
        with self.assertRaises(ValueError):
            self.versions.deploy(self.weights('b.pt'), 2)

    def test_choice_survives_restart(self):
        self.versions.deploy(self.weights('a.pt'), .6)
        again = ViolenceVersions(self.versions.folder, str(self.incoming), FakeClassifier(), str(self.original), .4)
        self.assertEqual(again.describe()['active_version'], 1)


if __name__ == '__main__':
    unittest.main()

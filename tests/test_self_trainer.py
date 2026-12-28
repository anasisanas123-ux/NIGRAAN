"""What the self-trainer does by itself: camera-style copies, alert score, plain accuracy."""
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.custom_detectors import CustomDetectors
from python_engine.training import run_job
from python_engine.training.camera_copies import add_camera_copies, camera_look, label_path


class SelfTrainerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def dataset(self, count=20):
        for split in ("train", "val"):
            (self.root / "set/images" / split).mkdir(parents=True)
            (self.root / "set/labels" / split).mkdir(parents=True)
            for i in range(count):
                image = np.random.default_rng(i).integers(0, 255, (60, 80, 3), dtype=np.uint8)
                cv2.imwrite(str(self.root / f"set/images/{split}/p{i}.jpg"), image)
                (self.root / f"set/labels/{split}/p{i}.txt").write_text("0 0.5 0.5 0.2 0.2" if i % 2 else "")
        path = self.root / "set/data.yaml"
        path.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": ["fire"]}))
        return str(path)

    def test_camera_copies_keep_labels_and_never_touch_the_dataset(self):
        data = self.dataset()
        before = sorted(p.name for p in (self.root / "set").rglob("*"))
        job = self.root / "job"
        job.mkdir()
        path, made = run_job.training_yaml({"data_yaml": data}, str(job))
        self.assertEqual(made, 6)  # 30% of 20
        self.assertEqual(before, sorted(p.name for p in (self.root / "set").rglob("*")))
        copies = sorted((job / "camera_copies/images").iterdir())
        self.assertEqual(len(copies), 6)
        for copy in copies:
            self.assertTrue(Path(label_path(str(copy))).is_file())
            image = cv2.imread(str(copy))
            self.assertLess(int(np.abs(image[..., 0].astype(int) - image[..., 2]).max()), 12)  # grey
        written = yaml.safe_load(open(path))
        self.assertEqual(len(written["train"]), 2)
        self.assertTrue(Path(written["val"][0]).is_dir())
        self.assertEqual(run_job.training_yaml({"data_yaml": data, "camera_copies": False}, str(job)), (data, 0))
        self.assertEqual(run_job.training_yaml({"data_yaml": "missing.yaml"}, str(job)), ("missing.yaml", 0))

    def test_flames_stay_bright_in_a_night_copy(self):
        flame = np.zeros((40, 40, 3), np.uint8)
        flame[:] = (0, 60, 255)  # pure orange-red is dark in ordinary grey
        looks = [camera_look(flame, random.Random(i), i).mean() for i in range(20)]
        self.assertGreater(max(looks), 200)

    def test_alert_score_is_taken_from_the_validation_curve(self):
        scores = np.linspace(0, 1, 1000)
        box = types.SimpleNamespace(px=scores, f1_curve=np.stack([1 - abs(scores - 0.34), 1 - abs(scores - 0.36)]))
        self.assertAlmostEqual(run_job.best_threshold(types.SimpleNamespace(box=box)), 0.35, delta=0.02)
        box.f1_curve = 1 - abs(scores - 0.02)[None]
        self.assertEqual(run_job.best_threshold(types.SimpleNamespace(box=box)), 0.20)  # never hair-trigger
        self.assertEqual(run_job.best_threshold(types.SimpleNamespace(box=None)), 0.5)

    def test_accuracy_cannot_hide_false_alarms_or_misses(self):
        always = run_job.picture_accuracy([True] * 100, [True] * 95 + [False] * 5)
        self.assertEqual((always["accuracy"], always["false_alarms"]), (0.5, 5))
        self.assertEqual(run_job.picture_accuracy([True, True, False, False], [True] * 2 + [False] * 2)["accuracy"], 1.0)
        self.assertIsNone(run_job.picture_accuracy([], [])["accuracy"])

    def test_alert_score_travels_with_each_deployed_version(self):
        detectors = CustomDetectors(str(self.root / "models"))
        detectors._start_worker = lambda: None

        def weights(name):
            path = Path(detectors.incoming) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"w")
            return str(path)
        first = detectors.deploy("Fire", weights("a.pt"), ["fire"], threshold=0.35)
        self.assertEqual(first["threshold"], 0.35)
        second = detectors.deploy("Fire", weights("b.pt"), ["fire"], model_id=first["id"], threshold=0.6)
        self.assertEqual(second["threshold"], 0.6)
        self.assertEqual(detectors.update_model(first["id"], {"active_version": 1})["threshold"], 0.35)
        self.assertEqual(detectors.deploy("Other", weights("c.pt"), ["cat"], threshold="bad")["threshold"], 0.5)


if __name__ == "__main__":
    unittest.main()

"""Sensitivity, wrong-alert marks, ignored spots, normal footage and the trainer's false-alert limit."""
from pathlib import Path
import json
import sys
import tempfile
import time
import types
import unittest

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from python_engine.alert_feedback import AlertFeedback, new_alert_id
from python_engine.behavior_monitor import BehaviorMonitor
from python_engine.custom_detectors import CustomDetectors
from python_engine.normal_footage import NormalFootage
from python_engine.training import normal_pictures as N
from python_engine.training import run_job, run_video_job
from python_engine.training.video_dataset import load_clip
from python_engine.violence_classifier import ViolenceClassifier
from python_engine.weapon_detector import WeaponDetector

FRAME = np.full((720, 1920, 3), 90, np.uint8)
BOX = [.40, .40, .50, .60]


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.feedback = AlertFeedback(str(self.root / "alert_feedback"))

    def saved(self, detector="weapon", label="knife", box=BOX, clip=None):
        alert = {"id": new_alert_id(), "camera_id": "cam_a", "timestamp": "t", "event_type": "e"}
        self.assertTrue(self.feedback.save(alert, detector, FRAME, label=label, box=box, clip=clip))
        return alert["id"]


class FeedbackTests(Base):
    def test_mark_undo_and_reload_from_disk(self):
        alert_id = self.saved()
        self.assertEqual(self.feedback.describe(alert_id)["wrong"], False)
        self.feedback.mark(alert_id, True)
        again = AlertFeedback(self.feedback.folder)
        self.assertTrue(again.describe(alert_id)["wrong"])
        self.assertEqual(cv2.imread(again.picture(alert_id)).shape[1], 1280)
        again.mark(alert_id, False)
        self.assertEqual(again.summary()["wrong"], 0)
        with self.assertRaises(KeyError):
            again.mark("al-20260101000000-abcdef")
        self.assertIsNone(again.picture("../../config"))
        self.assertIsNone(again.describe("nothing"))

    def test_only_the_same_object_in_the_same_place_is_ignored(self):
        alert_id = self.saved()
        self.feedback.mark(alert_id, True, ignore_spot=True)
        near = [v + .01 for v in BOX]
        self.assertTrue(self.feedback.ignored("cam_a", "weapon", "knife", near))
        self.assertFalse(self.feedback.ignored("cam_b", "weapon", "knife", near))   # another camera
        self.assertFalse(self.feedback.ignored("cam_a", "weapon", "gun", near))     # another object
        self.assertFalse(self.feedback.ignored("cam_a", "weapon", "knife", [.44, .45, .47, .52]))  # much smaller
        self.assertFalse(self.feedback.ignored("cam_a", "weapon", "knife", [.5, .4, .6, .6]))
        self.feedback.mark(alert_id, False)  # undo also gives the spot back
        self.assertFalse(self.feedback.ignored("cam_a", "weapon", "knife", BOX))

    def test_violence_has_a_clip_and_no_spot(self):
        alert_id = self.saved("violence", None, None, clip=[FRAME] * 16)
        with self.assertRaises(ValueError):
            self.feedback.mark(alert_id, True, ignore_spot=True)
        self.feedback.mark(alert_id, True)
        clips = N.wrong_violence_clips(str(self.root))
        self.assertEqual(load_clip(clips[0]).shape, (16, 224, 224, 3))  # usable for training as it is

    def test_old_pictures_go_but_wrong_ones_stay(self):
        self.feedback.KEEP_UNMARKED = 2
        first = self.saved()
        self.feedback.mark(first, True)
        others = [self.saved() for _ in range(4)]
        self.assertIsNotNone(self.feedback.describe(first))
        self.assertEqual([bool(self.feedback.describe(i)) for i in others], [False, False, True, True])
        self.feedback.clear()
        self.assertEqual(list((self.root / "alert_feedback/alerts").iterdir()), [])

    def test_sensitivity_is_checked_saved_and_forgotten_with_its_detector(self):
        self.feedback.set_sensitivity("custom:fire-1", "low")
        with self.assertRaises(ValueError):
            self.feedback.set_sensitivity("weapon", "extreme")
        again = AlertFeedback(self.feedback.folder)
        self.assertEqual((again.sensitivity("custom:fire-1"), again.sensitivity("weapon")), ("low", "normal"))
        again.forget_detector("custom:fire-1")
        self.assertEqual(AlertFeedback(self.feedback.folder).sensitivity("custom:fire-1"), "normal")

    def test_damaged_settings_do_not_stop_the_engine(self):
        for text in ("{", "[]", '{"spots": [1, {"box": [1]}], "sensitivity": {"weapon": 5}}'):
            Path(self.feedback.settings_path).parent.mkdir(exist_ok=True)
            Path(self.feedback.settings_path).write_text(text)
            loaded = AlertFeedback(self.feedback.folder)
            self.assertEqual((loaded.spots(), loaded.sensitivity("weapon")), ([], "normal"))


class DetectorTests(Base):
    def test_weapon_levels_alert_picture_and_ignored_spot(self):
        d = WeaponDetector("missing.onnx", thresholds=config.WEAPON_MODEL_THRESHOLDS,
                           sensitivities=config.WEAPON_MODEL_SENSITIVITY)
        order = []
        for level in ("low", "normal", "high"):
            d.set_sensitivity(level)
            order.append((d.thresholds["gun"], d.thresholds["knife"]))
        self.assertEqual(order, sorted(order, reverse=True))
        d.on_alert = lambda alert, frame, label, box: self.feedback.save(alert, "weapon", frame, label=label, box=box)
        d.ignore = lambda camera, label, box: self.feedback.ignored(camera, "weapon", label, box)
        hit = [{"weapon_type": "knife", "confidence": .9, "box": BOX}]
        for i in range(3):
            d._record_result("cam_a", hit, i * .5, now=i * .5, frame=FRAME)
        alert, = d.snapshot()
        self.feedback.mark(alert["id"], True, ignore_spot=True)
        for i in range(100, 104):
            d._record_result("cam_a", hit, i * .5, now=i * .5, frame=FRAME)
        self.assertEqual(len(d.snapshot()), 1)
        self.assertEqual(d.status()["cameras"]["cam_a"]["detections"], [])  # not drawn either
        d._record_result("cam_a", hit + [{"weapon_type": "gun", "confidence": .9, "box": BOX}], 52., now=52., frame=FRAME)
        d._record_result("cam_a", [{"weapon_type": "gun", "confidence": .9, "box": BOX}], 52.5, now=52.5, frame=FRAME)
        self.assertEqual(d.snapshot()[0]["weapon_type"], "gun")  # a real gun there still alerts

    def custom(self):
        d = CustomDetectors(str(self.root / "models"))
        d._start_worker = lambda: None
        path = Path(d.incoming) / "w.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"w")
        return d, d.deploy("Fire", str(path), ["fire"], threshold=.4)

    def test_custom_detector_never_alerts_on_one_check_and_low_needs_three(self):
        d, model = self.custom()
        found = [{"label": "fire", "confidence": .99, "box": BOX}]
        calls = []
        d.on_alert = lambda *a: calls.append(a[0])
        d.record("cam_a", model, found, 0, now=0, frame=FRAME)
        self.assertEqual(d.snapshot(), [])
        d.record("cam_a", model, found, 1, now=1, frame=FRAME)
        self.assertEqual((len(d.snapshot()), calls), (1, [model["id"]]))
        d.set_sensitivity(model["id"], "low")
        self.assertEqual(d.rule(model), (.5, 3, 5))
        for i in range(3):
            self.assertEqual(len(d.snapshot()), 1)
            d.record("cam_a", model, found, 100 + i, now=100 + i, frame=FRAME)
        self.assertEqual(len(d.snapshot()), 2)
        d.set_sensitivity(model["id"], "high")
        self.assertAlmostEqual(d.rule(model)[0], .3)

    def test_violence_level_survives_a_model_change(self):
        c = ViolenceClassifier("x.pt", threshold=.65, confirm_windows=2, confirm_window=3)
        c.set_sensitivity("low")
        self.assertEqual((round(c.threshold, 2), c.confirm_windows, c.confirm_window), (.75, 3, 4))
        c.switch_model("y.pt", .5)
        self.assertAlmostEqual(c.threshold, .6)
        c.set_sensitivity("normal")
        self.assertEqual((c.threshold, c.confirm_windows, c.confirm_window), (.5, 2, 3))
        c._record_score("cam_a", .9)
        self.assertTrue(c._record_score("cam_a", .9)["id"].startswith("al-"))

    def test_one_jumping_box_is_not_rapid_movement(self):
        def run(boxes, level="normal"):
            m = BehaviorMonitor()
            m.set_sensitivity(level)
            for i, b in enumerate(boxes):
                m.update("cam_a", [{"tracker_id": "1", "bbox": b}], (1000, 4000), (), now=i * .3)
            return len(m.snapshot())
        box = lambda x, h=200: [x, 100, x + 80, 100 + h]
        self.assertEqual(run([box(0), box(400), box(400), box(400)]), 0)   # one jump
        self.assertEqual(run([box(0), box(400), box(800)]), 1)              # really running
        self.assertEqual(run([box(0), box(400), box(800)], "low"), 0)
        self.assertEqual(run([box(0), box(400)], "high"), 1)
        self.assertEqual(run([box(0), box(400, 600), box(800, 200)]), 0)   # the box changed shape


class FootageTests(Base):
    def test_records_stops_and_deletes(self):
        footage = NormalFootage(str(self.root / "normal_footage"), lambda cam: FRAME if cam == "cam_a" else None)
        footage.INTERVAL = .02
        for bad in (("cam_b", 5), ("cam_a", 0), ("cam_a", "x"), ("cam_a", 999)):
            with self.assertRaises(ValueError):
                footage.start(*bad)
        footage.start("cam_a", 1)
        with self.assertRaises(ValueError):
            footage.start("cam_a", 1)
        with self.assertRaises(ValueError):
            footage.clear()
        deadline = time.time() + 10
        while footage.status()["recording"]["cam_a"]["pictures"] < 5 and time.time() < deadline:
            time.sleep(.02)
        footage.stop("cam_a")
        while footage.status()["recording"] and time.time() < deadline:
            time.sleep(.02)
        status = footage.status()
        self.assertGreaterEqual(status["pictures"], 5)
        self.assertEqual(status["recording"], {})
        self.assertEqual(N.sessions(str(self.root))[0][1], "cam_a")
        footage.clear()
        self.assertEqual(footage.status()["pictures"], 0)


class TrainerTests(Base):
    def footage(self, count=90):
        folder = self.root / "normal_footage/nf-20260101000000-cam_a"
        folder.mkdir(parents=True)
        for i in range(count):
            cv2.imwrite(str(folder / f"{i:06d}.jpg"), np.full((20, 30, 3), i, np.uint8))

    def test_the_trial_part_is_never_trained_on(self):
        self.footage()
        learn, trial = N.split_footage(str(self.root))
        self.assertEqual((len(learn), len(trial[0][1])), (20, 30))
        self.assertFalse(set(learn) & set(trial[0][1]))
        self.assertLess(max(learn), min(trial[0][1]))

    def test_wrong_alerts_are_only_used_for_the_same_kind_of_object(self):
        for label, detector in (("gun", "weapon"), ("smoke", "custom:x"), (None, "violence")):
            self.feedback.mark(self.saved(detector, label, BOX if label else None, [FRAME] * 16 if not label else None))
        self.saved()  # not marked
        root = str(self.root)
        self.assertEqual(len(N.wrong_pictures(root, ["Pistol", "knife"])), 1)
        self.assertEqual(len(N.wrong_pictures(root, ["fire", "smoke"])), 1)
        self.assertEqual(N.wrong_pictures(root, ["helmet"]), [])
        self.assertEqual(N.available(root)["wrong_alerts"], {"gun": 1, "smoke": 1, "violence": 1})

    def test_normal_pictures_join_training_only_and_stay_a_minority(self):
        self.footage()
        for split in ("train", "val"):
            (self.root / f"set/images/{split}").mkdir(parents=True)
            for i in range(10):
                (self.root / f"set/images/{split}/{i}.jpg").write_bytes(b"x")
        data = self.root / "set/data.yaml"
        data.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": ["fire"]}))
        job = {"use_normal": True, "normal_dir": str(self.root), "classes": ["fire"]}
        folder = self.root / "job"
        folder.mkdir()
        path, added = run_job.with_normal_pictures(job, str(folder), str(data))
        self.assertEqual(added, {"footage": 5, "wrong_alerts": 0})  # a third of 15
        written = yaml.safe_load(open(path))
        self.assertEqual(len(written["train"]), 2)
        self.assertEqual(len(written["val"]), 1)
        self.assertEqual(run_job.with_normal_pictures({**job, "use_normal": False}, str(folder), str(data)), (str(data), {}))

    def test_alert_level_keeps_false_alerts_to_one_in_a_hundred(self):
        scores = [0.0] * 990 + [.45] * 10 + [.9] * 0
        self.assertEqual(run_job.limit_false_alerts(.26, scores), (.26, True))
        scores = [0.0] * 970 + [.45] * 30
        level, measured = run_job.limit_false_alerts(.26, scores)
        self.assertTrue(measured and sum(s >= level for s in scores) <= 10)
        self.assertEqual(run_job.limit_false_alerts(.60, scores)[0], .60)      # never lowered
        self.assertEqual(run_job.limit_false_alerts(.26, [.99] * 100)[0], .70)  # still usable
        self.assertEqual(run_job.limit_false_alerts(.26, [0.0] * 5), (.40, False))

    def test_violence_level_prefers_few_false_alarms_but_not_a_blind_model(self):
        labels = np.array([1] * 20 + [0] * 20)
        scores = np.concatenate([np.full(18, .9), np.full(2, .3), np.full(17, .1), np.full(3, .5)])
        level = run_video_job.best_threshold(scores, labels)
        self.assertEqual(run_video_job.metrics_at(scores, labels, level)["confusion"]["fp"], 0)
        mixed = np.concatenate([np.full(20, .4), np.full(20, .4)])
        self.assertLessEqual(run_video_job.best_threshold(mixed, labels), .4)

    def test_trial_counts_alerts_like_the_live_rule(self):
        on, off = {"smoke": .8}, {}
        self.assertEqual(N.count_alerts([on, off, off, off, on], .5), {})
        self.assertEqual(N.count_alerts([on, on, on, on], .5), {"smoke": 1})
        self.assertEqual(N.count_alerts(([on, on] + [off] * 40) * 2, .5), {"smoke": 2})
        self.footage()
        trial = N.split_footage(str(self.root))[1]
        result = N.trial_run(lambda p: {"smoke": .55, "cat": .9}, trial, .5, ["smoke"])
        self.assertEqual(result, {"minutes": .5, "false_alerts": 1, "by_class": {"smoke": 1}, "false_alerts_low": 0})
        self.assertIsNone(N.trial_run(lambda p: {}, [], .5, ["smoke"]))


if __name__ == "__main__":
    unittest.main()

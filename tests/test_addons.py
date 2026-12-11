"""Offline tests for the add-on modules: sightings, visitor watch list,
exam-mode cue rules and the recorder. No camera or model is needed."""
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from python_engine.presence_log import PresenceLog
from python_engine.visitor_watchlist import VisitorWatchlist
from python_engine import exam_monitor as exam


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class PresenceLogTests(unittest.TestCase):
    def test_known_people_are_logged_once_per_interval(self):
        log = PresenceLog(interval=30)
        ali = {"is_known": True, "student_id": "S1", "name": "Ali", "confidence": 0.8}
        stranger = {"is_known": False, "global_id": "UNK-1"}
        log.record("cam_a", [ali, stranger], now=0)
        log.record("cam_a", [ali], now=10)
        log.record("cam_b", [ali], now=10)
        log.record("cam_a", [ali], now=31)
        events = log.since(0)["events"]
        self.assertEqual([(e["person_id"], e["camera_id"]) for e in events],
                         [("S1", "cam_a"), ("S1", "cam_b"), ("S1", "cam_a")])
        self.assertEqual(log.since(events[1]["seq"])["events"][0]["seq"], 3)


class VisitorWatchlistTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_expired_visitor_seen_twice_raises_one_alert(self):
        face = unit(np.arange(1, 513))
        watch = VisitorWatchlist(self.folder, threshold=0.5, confirm=2, cooldown=60)
        watch.add("V100", "Sara", face[None], reason="expired")
        unknown = {"is_known": False, "face_embedding": face}
        other = {"is_known": False, "face_embedding": unit(np.r_[np.ones(256), -np.ones(256)])}
        watch.check("cam_a", [unknown, other], now=0)
        self.assertEqual(watch.snapshot(), [])
        watch.check("cam_a", [unknown], now=1)
        watch.check("cam_a", [unknown], now=2)
        alerts = watch.snapshot()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["event_type"], "expired_visitor_seen")
        self.assertIn("Sara", alerts[0]["description"])
        self.assertIn("expired", alerts[0]["description"])

    def test_known_people_and_faceless_results_are_ignored(self):
        face = unit(np.ones(512))
        watch = VisitorWatchlist(self.folder, threshold=0.5, confirm=1)
        watch.add("V1", "A", face[None])
        watch.check("cam_a", [{"is_known": True, "face_embedding": face}, {"is_known": False}], now=0)
        self.assertEqual(watch.snapshot(), [])

    def test_entries_survive_restart_and_are_deleted_after_keep_days(self):
        watch = VisitorWatchlist(self.folder, keep_days=7)
        watch.add("V1", "A", unit(np.ones(512))[None])
        reloaded = VisitorWatchlist(self.folder, keep_days=7)
        reloaded.load()
        self.assertEqual(reloaded.status()["watched_visitors"], 1)
        reloaded.prune(now=datetime.now(timezone.utc) + timedelta(days=8))
        self.assertEqual(reloaded.status()["watched_visitors"], 0)
        self.assertEqual(os.listdir(self.folder), [])


def person(box, nose=None, eyes=None, ears=None, shoulders=None):
    """Pose keypoints for one person; unspecified points are invisible."""
    kps, conf = np.zeros((17, 2)), np.zeros(17)
    for index, point in ((exam.NOSE, nose),):
        if point:
            kps[index], conf[index] = point, 0.9
    if eyes:
        for index, point in zip((exam.L_EYE, exam.R_EYE), eyes):
            if point:
                kps[index], conf[index] = point, 0.9
    if ears:
        for index, point in zip((exam.L_EAR, exam.R_EAR), ears):
            if point:
                kps[index], conf[index] = point, 0.9
    if shoulders:
        for index, point in zip((exam.L_SHOULDER, exam.R_SHOULDER), shoulders):
            kps[index], conf[index] = point, 0.9
    return {"box": list(box), "kps": kps, "kconf": conf}


def facing(x, y=100):
    """A student facing the camera, head at (x, y)."""
    return person((x - 40, y - 30, x + 40, y + 150), nose=(x, y), eyes=((x + 10, y - 8), (x - 10, y - 8)),
                  shoulders=((x + 35, y + 40), (x - 35, y + 40)))


def turned(x, y=100):
    """Head turned sideways: nose far off the centre between the eyes."""
    return person((x - 40, y - 30, x + 40, y + 150), nose=(x + 18, y), eyes=((x + 10, y - 8), (x - 4, y - 8)),
                  shoulders=((x + 35, y + 40), (x - 35, y + 40)))


class HeadDirectionTests(unittest.TestCase):
    def test_directions(self):
        p = facing(200)
        self.assertEqual(exam.head_direction(p["kps"], p["kconf"]), "forward")
        p = turned(200)
        self.assertEqual(exam.head_direction(p["kps"], p["kconf"]), "turned")
        p = person((0, 0, 80, 180), nose=(40, 20), eyes=((45, 12), None))
        self.assertEqual(exam.head_direction(p["kps"], p["kconf"]), "turned")
        p = person((0, 0, 80, 180), ears=((60, 20), (20, 20)), shoulders=((70, 60), (10, 60)))
        self.assertEqual(exam.head_direction(p["kps"], p["kconf"]), "turned")
        p = person((0, 0, 80, 180))
        self.assertIsNone(exam.head_direction(p["kps"], p["kconf"]))


class ExamRuleTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        config = types.SimpleNamespace(DATA_DIR=self.folder, EXAM_DIR=self.folder, EXAM_SAMPLE_INTERVAL=0.1,
                                       EXAM_SEAT_LEARN_SECONDS=2, EXAM_SEAT_EMPTY_SECONDS=5,
                                       EXAM_LOOK_SECONDS=3, EXAM_CLOSE_SECONDS=4, EXAM_ALERT_COOLDOWN=30)
        self.monitor = exam.ExamMonitor(config)
        self.session = exam._Session("cam_a", "Maths", self.folder, 0)
        self.session.learn_until = 2.0
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def run_frames(self, frames):
        for now, people, phones in frames:
            self.monitor.evaluate(self.session, self.frame, people, phones, now)
        return [event["type"] for event in self.session.events]

    def test_phone_needs_two_frames(self):
        phone = [{"box": [100, 150, 120, 180], "conf": 0.7}]
        self.assertEqual(self.run_frames([(0, [facing(100)], phone), (0.4, [facing(100)], [])]), [])
        self.assertEqual(self.run_frames([(0.8, [facing(100)], phone), (1.2, [facing(100)], phone)]),
                         ["exam_phone"])
        snapshot = self.session.events[0]["snapshot"]
        self.assertTrue(os.path.isfile(os.path.join(self.folder, snapshot)))
        alert = self.monitor.snapshot()[0]
        self.assertEqual(alert["event_type"], "exam_phone")
        self.assertIn("Maths", alert["description"])

    def test_looking_around_only_after_three_seconds(self):
        frames = [(t / 2, [turned(100), facing(400)], []) for t in range(0, 6)]
        self.assertEqual(self.run_frames(frames), [])
        self.assertEqual(self.run_frames([(3.1, [turned(100), facing(400)], [])]), ["exam_looking_around"])
        # Seats are learned after 2 s here, so the student is called by seat number.
        self.assertEqual(self.session.events[0]["who"], "Student 1")

    def test_people_get_simple_ids_before_and_after_seat_learning(self):
        self.run_frames([(0, [facing(100), facing(400)], [])])
        labels = [p[5] for p in self.session.overlay["people"]]
        self.assertEqual(labels, ["#1", "#2"])
        self.run_frames([(t / 2, [facing(100), facing(400)], []) for t in range(1, 7)])
        labels = sorted(p[5] for p in self.session.overlay["people"])
        self.assertEqual(labels, ["S1", "S2"])

    def test_exam_pauses_recognition_flag_and_report_delete(self):
        self.assertFalse(self.monitor.is_active("cam_a"))
        self.monitor._sessions["cam_a"] = self.session
        self.assertTrue(self.monitor.is_active("cam_a"))
        with self.assertRaises(ValueError):
            self.monitor.delete_report(self.session.id)  # still running
        self.monitor.stop("cam_a")
        self.assertFalse(self.monitor.is_active("cam_a"))
        self.assertTrue(self.monitor.delete_report(self.session.id))
        self.assertEqual(self.monitor.reports(), [])
        self.assertFalse(self.monitor.delete_report(self.session.id))
        self.assertFalse(self.monitor.delete_report("../../etc"))

    def test_left_seat_after_learning(self):
        both = [facing(100), facing(400)]
        frames = [(t / 2, both, []) for t in range(0, 5)]           # learn seats for 2 s
        frames += [(2.5 + t / 2, [facing(400)], []) for t in range(0, 12)]  # left student gone 5.5 s
        types_seen = self.run_frames(frames)
        self.assertEqual(types_seen, ["exam_left_seat"])
        self.assertEqual(len(self.session.seats), 2)
        self.run_frames([(9.0, both, [])])
        self.assertIsNotNone(self.session.events[0]["returned_at"])

    def test_heads_close_together(self):
        pair = [facing(200), facing(230)]
        self.assertEqual(self.run_frames([(t, pair, []) for t in (0, 1, 2, 3)]), [])
        self.assertEqual(self.run_frames([(4.1, pair, [])]), ["exam_too_close"])
        apart = [facing(100), facing(400)]
        self.monitor.evaluate(self.session, self.frame, apart, [], 5)
        self.assertEqual(self.session.pairs, {})

    def test_report_is_written_and_listed(self):
        self.monitor._sessions["cam_a"] = self.session
        self.session.events.append({"type": "exam_phone"})
        result = self.monitor.stop("cam_a")
        self.assertEqual(result["counts"], {"exam_phone": 1})
        listed = self.monitor.reports()
        self.assertEqual(listed[0]["id"], self.session.id)
        self.assertNotIn("events", listed[0])
        self.assertEqual(self.monitor.report(self.session.id)["counts"], {"exam_phone": 1})


class RestrictedAreaTests(unittest.TestCase):
    def setUp(self):
        from python_engine import restricted_monitor as rm
        self.rm = rm
        self.folder = tempfile.mkdtemp()
        config = types.SimpleNamespace(DATA_DIR=self.folder, CAMERA_SOURCES={"cam_a": 0})
        self.zone = {"id": "lab", "name": "Server room", "box": [0.5, 0.0, 1.0, 1.0], "dwell_seconds": 0,
                     "access": "closed"}
        store = types.SimpleNamespace(get=lambda cam: {"recognition": [0, 0, 0.4, 1], "restricted": [self.zone]})
        self.monitor = rm.RestrictedAreaMonitor(config, store)
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.inside = [0.6, 0.2, 0.8, 0.9]    # outside the recognition zone, on purpose
        self.outside = [0.05, 0.2, 0.25, 0.9]

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_anyone_inside_a_closed_area_is_alerted_and_logged(self):
        m = self.monitor
        m.evaluate("cam_a", self.frame, [self.outside], [self.zone], 0)
        m.evaluate("cam_a", self.frame, [self.inside], [self.zone], 1)
        self.assertEqual(m.snapshot(), [], "one frame is not enough")
        m.evaluate("cam_a", self.frame, [self.inside, self.outside], [self.zone], 1.5)
        alerts = m.snapshot()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["event_type"], "restricted_area_entry")
        self.assertIn("Server room", alerts[0]["description"])
        m.evaluate("cam_a", self.frame, [self.inside, [0.7, 0.1, 0.95, 0.9]], [self.zone], 2)
        m.evaluate("cam_a", self.frame, [], [self.zone], 3)
        m.evaluate("cam_a", self.frame, [], [self.zone], 6.5)   # gone longer than the exit grace
        today = datetime.now().strftime("%Y-%m-%d")
        log = m.log(today)
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["max_people"], 2)
        self.assertIsNotNone(log[0]["left_at"])
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "restricted_log", log[0]["snapshot"])))
        self.assertEqual(len(m.snapshot()), 1, "no repeat alert within the repeat interval")

    def test_opening_hours(self):
        zone = {"access": "hours", "open_days": [1, 2, 3, 4, 5], "open_from": "08:00", "open_to": "17:00"}
        monday_10 = datetime(2026, 11, 16, 10, 0)
        monday_18 = datetime(2026, 11, 16, 18, 0)
        sunday_10 = datetime(2026, 11, 15, 10, 0)
        self.assertFalse(self.rm.zone_is_restricted(zone, monday_10))
        self.assertTrue(self.rm.zone_is_restricted(zone, monday_18))
        self.assertTrue(self.rm.zone_is_restricted(zone, sunday_10))
        self.assertTrue(self.rm.zone_is_restricted({"access": "closed"}, monday_10))
        night = {"access": "hours", "open_days": [0, 1, 2, 3, 4, 5, 6], "open_from": "22:00", "open_to": "06:00"}
        self.assertFalse(self.rm.zone_is_restricted(night, datetime(2026, 11, 16, 23, 0)))
        self.assertTrue(self.rm.zone_is_restricted(night, datetime(2026, 11, 16, 12, 0)))
        self.assertIn("Mon", self.rm.describe_access(zone))

    def test_zone_store_validates_hours(self):
        from python_engine.zone_store import ZoneStore
        settings = types.SimpleNamespace(CAMERA_SOURCES={"a": 0}, DETECTION_ZONE={}, BEHAVIOR_RESTRICTED_ZONES={},
                                         DATA_DIR=self.folder)
        store = ZoneStore(settings, os.path.join(self.folder, "zones.json"))
        good = {"id": "z", "name": "Lab", "box": [0, 0, 0.5, 0.5], "access": "hours",
                "open_days": [5, 1, 1], "open_from": "08:00", "open_to": "17:00"}
        saved = store.save("a", {"recognition": None, "restricted": [good]})["restricted"][0]
        self.assertEqual(saved["open_days"], [1, 5])
        for bad in ({"open_from": "8am"}, {"open_days": [7]}, {"access": "sometimes"}, {"open_to": "08:00"}):
            with self.assertRaises(ValueError):
                store.save("a", {"recognition": None, "restricted": [{**good, **bad}]})


class UnknownMergeTests(unittest.TestCase):
    """One person given UNK-001 on camera B and UNK-002 on camera A."""

    def setUp(self):
        import config
        from python_engine.reid_manager import ReIDManager
        from python_engine.anonymous_face_reid import AnonymousFaceReID
        self.folder = tempfile.mkdtemp()
        self.saved_data_dir = config.DATA_DIR
        config.DATA_DIR = self.folder
        self.addCleanup(setattr, config, "DATA_DIR", self.saved_data_dir)
        self.ReIDManager = ReIDManager
        self.reid = ReIDManager()
        self.faces = AnonymousFaceReID(gallery_dir=os.path.join(self.folder, "faces"))
        rng = np.random.default_rng(0)
        self.body_b = unit(rng.normal(size=512))          # how camera B sees the person
        self.body_a = unit(rng.normal(size=512))          # how camera A sees them (very different)
        self.stranger = unit(rng.normal(size=512))
        self.face = unit(rng.normal(size=512))
        self.id_b = self.reid._create_identity(self.body_b, "cam_b")            # UNK-001, body only
        self.id_a = self.reid._create_identity(self.body_a, "cam_a")            # UNK-002
        self.id_x = self.reid._create_identity(self.stranger, "cam_b")          # UNK-003, someone else
        self.faces.add(self.id_a, self.face)                                    # face saved on A

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_body_evidence_only_counts_identities_seen_on_that_camera(self):
        found, score, margin = self.reid.body_evidence(self.body_b, "cam_b", exclude=self.id_a)
        self.assertEqual(found, self.id_b)
        self.assertGreater(score, 0.99)
        self.assertGreater(margin, 0.5)
        # Same body on camera A: UNK-001 was never seen there, so no evidence.
        self.assertIsNone(self.reid.body_evidence(self.body_b, "cam_a", exclude=self.id_a)[0])

    def test_merge_keeps_older_id_and_combines_everything(self):
        self.reid.track_states["cam_a_7"] = {"global_id": self.id_a, "last_seen": time.time()}
        keep, drop = self.reid.merge_identities(self.id_a, self.id_b, current_track="cam_b_9")
        self.assertEqual((keep, drop), ("UNK-001", "UNK-002"))
        self.assertNotIn(drop, self.reid.unknown_gallery)
        self.assertEqual(self.reid.get_cameras_for(drop), self.reid.get_cameras_for(keep))
        self.assertEqual(set(self.reid.get_cameras_for(keep)), {"cam_a", "cam_b"})
        self.assertEqual(self.reid.resolve(drop), keep)
        self.assertEqual(self.reid.track_states["cam_a_7"]["global_id"], keep)
        self.assertFalse(os.path.exists(self.reid._embedding_file(drop)))
        # Both views now match the kept ID on both cameras.
        self.assertEqual(self.reid.body_evidence(self.body_a, "cam_a")[0], keep)
        self.assertEqual(self.reid.body_evidence(self.body_b, "cam_b")[0], keep)
        # Face samples follow, and a face bind to the old ID lands on the kept one.
        self.assertEqual(self.faces.merge(keep, drop), 1)
        self.assertEqual(self.faces.match(self.face)[0], keep)
        self.assertTrue(self.reid.bind_track_identity("cam_b_10", drop, "cam_b"))
        self.assertEqual(self.reid.track_states["cam_b_10"]["global_id"], keep)
        # Merges survive a restart.
        restarted = self.ReIDManager()
        self.assertEqual(restarted.resolve(drop), keep)
        self.assertNotIn(drop, restarted.unknown_gallery)

    def test_merge_refused_when_both_ids_are_visible_as_two_people(self):
        now = time.time()
        self.reid.track_states["cam_a_1"] = {"global_id": self.id_a, "last_seen": now}
        self.reid.track_states["cam_b_2"] = {"global_id": self.id_b, "last_seen": now}
        self.assertIsNone(self.reid.merge_identities(self.id_a, self.id_b, current_track="cam_b_3"))
        self.assertIn(self.id_a, self.reid.unknown_gallery)
        self.assertIsNone(self.reid.merge_identities(self.id_a, self.id_a))
        self.assertIsNone(self.reid.merge_identities(self.id_a, "UNK-999"))


class RecorderTests(unittest.TestCase):
    def test_recording_writes_playable_mp4_and_sidecar(self):
        from python_engine.recorder import CameraRecorder
        import av

        folder = tempfile.mkdtemp()
        try:
            finished = []
            recorder = CameraRecorder(folder, fps=10, max_width=640, encoder="libx264",
                                      on_finished=finished.append)
            recorder.start("cam_a", "Lab test")
            for index in range(12):
                frame = np.full((720, 1280, 3), index * 20 % 255, np.uint8)
                recorder.update("cam_a", frame)
                time.sleep(0.11)
            self.assertTrue(recorder.status()["cameras"]["cam_a"]["recording"])
            result = recorder.stop("cam_a")
            self.assertEqual(len(result["files"]), 1)
            meta_path = os.path.join(folder, result["files"][0][:-4] + ".json")
            with open(meta_path, encoding="utf-8") as handle:
                meta = json.load(handle)
            self.assertEqual((meta["status"], meta["label"], meta["width"]), ("complete", "Lab test", 640))
            with av.open(os.path.join(folder, result["files"][0])) as container:
                frames = sum(1 for _ in container.decode(video=0))
            self.assertGreaterEqual(frames, 8)
            self.assertEqual(finished[0]["id"], meta["id"])
            self.assertEqual(recorder.status()["cameras"], {})
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class AppearanceColourTests(unittest.TestCase):
    """Clothing colour matching for appearance search (no models needed)."""

    @staticmethod
    def patch(bgr):
        rng = np.random.default_rng(0)
        image = np.full((80, 60, 3), bgr, np.int32) + rng.integers(-12, 12, (80, 60, 3))
        return np.clip(image, 0, 255).astype(np.uint8)

    def track(self, upper_bgr, lower_bgr, upper_clip=None, lower_clip=None):
        from python_engine.appearance_search import colour_shares
        return {"colours": {
            "upper": {"pixels": colour_shares(self.patch(upper_bgr)), "clip": upper_clip or {}},
            "lower": {"pixels": colour_shares(self.patch(lower_bgr)), "clip": lower_clip or {}}}}

    def test_white_shirt_in_dim_light_and_lit_black_pants_match(self):
        from python_engine.appearance_search import _colour_ok, colour_terms
        # The old single-label rule called both of these "gray".
        person = self.track((165, 170, 172), (85, 80, 90))
        self.assertTrue(_colour_ok(person, colour_terms("person in white shirt black pants")))
        self.assertFalse(_colour_ok(person, colour_terms("red shirt")))

    def test_clip_overrules_dark_pixels_when_sure_of_another_colour(self):
        from python_engine.appearance_search import colour_score
        jeans = self.track((200, 200, 200), (90, 60, 45), lower_clip={"blue": 0.95, "black": 0.03})
        self.assertLess(colour_score(jeans, "black", "lower"), 0.7)
        self.assertGreaterEqual(colour_score(jeans, "blue", "lower"), 0.7)

    def test_close_up_without_colours_never_matches_a_colour(self):
        from python_engine.appearance_search import colour_score
        close_up = {"colours": {"upper": {"pixels": {}, "clip": {}}, "lower": {"pixels": {}, "clip": {}}}}
        self.assertEqual(colour_score(close_up, "white", "upper"), 0.0)

    def test_old_indexes_still_use_their_colour_names(self):
        from python_engine.appearance_search import colour_score
        self.assertEqual(colour_score({"upper_colour": "red", "lower_colour": None}, "red", "upper"), 1.0)


if __name__ == "__main__":
    unittest.main()

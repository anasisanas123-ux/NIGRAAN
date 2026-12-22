"""Several people in view: unknown-face galleries stay one person each, and
person crops do not re-identify faces already found. Offline: no models."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.anonymous_face_reid import AnonymousFaceReID
from python_engine.arcface_recognizer import ArcFaceRecognizer
from python_engine.identity_cache import face_contradicts_identity, update_novel_face


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def face_at(similarity, base, other):
    """A unit vector with the given cosine similarity to `base`."""
    return unit(similarity * base + np.sqrt(1 - similarity ** 2) * other)


class UnknownGalleryTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.faces = AnonymousFaceReID(gallery_dir=self.folder.name)
        rng = np.random.default_rng(1)
        self.child = unit(rng.normal(size=512))
        self.other = unit(rng.normal(size=512) - self.child * float(np.dot(rng.normal(size=512), self.child)))
        self.other = unit(self.other - np.dot(self.other, self.child) * self.child)
        self.faces.add("UNK-014", self.child)

    def test_a_sibling_face_is_not_added_to_another_childs_samples(self):
        sibling = face_at(0.50, self.child, self.other)   # measured sibling similarity
        self.assertFalse(self.faces.add("UNK-014", sibling))
        self.assertEqual(len(self.faces.gallery["UNK-014"]), 1)

    def test_the_same_childs_new_view_is_still_added(self):
        same_child = face_at(0.80, self.child, self.other)
        self.assertTrue(self.faces.add("UNK-014", same_child))
        self.assertEqual(len(self.faces.gallery["UNK-014"]), 2)

    def test_a_sibling_does_not_match_the_other_childs_unknown_id(self):
        sibling = face_at(0.57, self.child, self.other)   # worst case seen live
        self.assertIsNone(self.faces.match(sibling)[0])
        self.assertEqual(self.faces.match(face_at(0.80, self.child, self.other))[0], "UNK-014")


class NovelFaceTests(unittest.TestCase):
    def check(self, counts, enrolled, unknown, now):
        return update_novel_face(counts, "cam_a_7", enrolled, unknown, now,
                                 max_score=0.40, required=3, window=3.0)

    def test_three_clear_unmatched_face_checks_make_a_new_person(self):
        counts = {}
        self.assertFalse(self.check(counts, 0.20, 0.17, 10.0))
        self.assertFalse(self.check(counts, 0.22, 0.25, 10.4))
        self.assertTrue(self.check(counts, 0.18, 0.28, 10.8))
        self.assertEqual(counts, {})

    def test_a_matching_check_or_a_long_gap_starts_again(self):
        counts = {}
        self.check(counts, 0.2, 0.2, 0.0)
        self.check(counts, 0.2, 0.2, 0.5)
        self.assertFalse(self.check(counts, 0.2, 0.55, 1.0))   # resembles an existing unknown
        self.check(counts, 0.2, 0.2, 1.5)
        self.check(counts, 0.2, 0.2, 2.0)
        self.assertFalse(self.check(counts, 0.2, 0.2, 6.0))   # gap too long: count restarts at 1

    def test_an_enrolled_person_never_becomes_a_new_unknown_this_way(self):
        counts = {}
        for t in range(10):
            self.assertFalse(self.check(counts, 0.45, 0.10, t * 0.3))


class SwappedBoxTests(unittest.TestCase):
    def test_two_non_matching_faces_in_a_row_release_the_id(self):
        counts = {}
        self.assertFalse(face_contradicts_identity(counts, "cam_a_5", 0.30, 0.50, 2))
        self.assertTrue(face_contradicts_identity(counts, "cam_a_5", 0.25, 0.50, 2))

    def test_a_matching_face_or_an_id_without_faces_keeps_it(self):
        counts = {}
        face_contradicts_identity(counts, "cam_a_5", 0.30, 0.50, 2)
        self.assertFalse(face_contradicts_identity(counts, "cam_a_5", 0.82, 0.50, 2))  # the same child
        self.assertFalse(face_contradicts_identity(counts, "cam_a_5", 0.30, 0.50, 2))  # count restarted
        self.assertFalse(face_contradicts_identity({}, "cam_a_6", None, 0.50, 2))

    def test_face_similarity_is_measured_against_that_ids_own_faces(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        faces = AnonymousFaceReID(gallery_dir=folder.name)
        rng = np.random.default_rng(5)
        boy, girl = unit(rng.normal(size=512)), unit(rng.normal(size=512))
        faces.add("UNK-016", boy)
        self.assertAlmostEqual(faces.similarity("UNK-016", boy), 1.0, places=5)
        self.assertLess(faces.similarity("UNK-016", girl), 0.2)
        self.assertIsNone(faces.similarity("UNK-099", boy))

    def test_released_track_is_resolved_again_instead_of_keeping_the_old_id(self):
        import config
        from python_engine.reid_manager import ReIDManager
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        saved = config.DATA_DIR
        config.DATA_DIR = folder.name
        self.addCleanup(setattr, config, "DATA_DIR", saved)
        reid = ReIDManager()
        rng = np.random.default_rng(6)
        boy_id = reid.create_from_face("cam_a_5", "cam_a", unit(rng.normal(size=512)))
        self.assertTrue(reid.release_track("cam_a_5"))
        girl_id = reid.create_from_face("cam_a_5", "cam_a", unit(rng.normal(size=512)))
        self.assertNotEqual(girl_id, boy_id)
        self.assertIn(boy_id, reid.unknown_gallery)  # the boy's ID itself is kept
        self.assertFalse(reid.release_track("cam_a_404"))


class ConsistentNewFaceTests(unittest.TestCase):
    def check(self, counts, emb, now):
        return update_novel_face(counts, "cam_a_248", 0.1, 0.2, now, max_score=0.40, required=3,
                                 window=3.0, embedding=emb, min_consistency=0.50)

    def test_a_steady_new_face_creates_an_id(self):
        rng = np.random.default_rng(31)
        face, other = unit(rng.normal(size=512)), unit(rng.normal(size=512))
        counts = {}
        self.assertFalse(self.check(counts, face_at(0.90, face, other), 0.0))
        self.assertFalse(self.check(counts, face_at(0.85, face, other), 0.3))
        self.assertTrue(self.check(counts, face_at(0.88, face, other), 0.6))

    def test_a_face_that_keeps_changing_behind_a_hand_does_not(self):
        rng = np.random.default_rng(32)
        counts = {}
        for t in range(10):                      # unrelated-looking faces each check
            self.assertFalse(self.check(counts, unit(rng.normal(size=512)), t * 0.3))


class FaceCreatedIdentityTests(unittest.TestCase):
    def test_new_identity_is_created_once_and_bound_to_the_track(self):
        import config
        from python_engine.reid_manager import ReIDManager
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        saved = config.DATA_DIR
        config.DATA_DIR = folder.name
        self.addCleanup(setattr, config, "DATA_DIR", saved)
        reid = ReIDManager()
        body = unit(np.random.default_rng(3).normal(size=512))
        first = reid.create_from_face("cam_a_7", "cam_a", body, bbox=[10, 10, 110, 300])
        self.assertTrue(first.startswith("UNK-"))
        self.assertIn(first, reid.unknown_gallery)
        self.assertEqual(reid.track_states["cam_a_7"]["global_id"], first)
        self.assertEqual(reid.create_from_face("cam_a_7", "cam_a", body), first)
        self.assertEqual(len(reid.unknown_gallery), 1)
        self.assertIsNone(reid.create_from_face("cam_a_8", "cam_a", None))


class CropScanTests(unittest.TestCase):
    @staticmethod
    def kps(box):
        x1, y1, x2, y2 = box[:4]
        w, h = x2 - x1, y2 - y1
        return np.array([[x1 + .3*w, y1 + .4*h], [x1 + .7*w, y1 + .4*h], [x1 + .5*w, y1 + .6*h],
                         [x1 + .35*w, y1 + .8*h], [x1 + .65*w, y1 + .8*h]])

    def recognizer(self, frame_boxes, crop_boxes):
        rec = ArcFaceRecognizer.__new__(ArcFaceRecognizer)
        rec.inference_lock = threading.RLock()
        rec.crop_times, rec.crop_offsets = {}, {}
        identity = Mock(input_size=(112, 112))
        identity.get_feat.side_effect = lambda crops: np.ones((len(crops), 512), np.float32)
        landmark = Mock()
        detections = [(np.array(boxes, dtype=float).reshape(-1, 5),
                       np.array([self.kps(b) for b in boxes]).reshape(-1, 5, 2))
                      for boxes in (frame_boxes, crop_boxes)]
        rec.app = SimpleNamespace(
            get=Mock(side_effect=AssertionError("full analysis should not run")),
            det_model=SimpleNamespace(detect=Mock(side_effect=detections)),
            models={"detection": Mock(), "recognition": identity, "landmark_3d_68": landmark},
        )
        return rec, identity, landmark

    def test_faces_already_found_are_not_identified_again(self):
        # Region (100,90)-(400,500) is padded by 15% of its width (45 px), so the
        # crop starts at (55, 45). First crop box is the face the full-frame pass
        # already found at (100,100)-(160,160); second is a new face.
        rec, identity, landmark = self.recognizer(
            [[100, 100, 160, 160, 0.9]],
            [[45, 55, 105, 115, 0.9], [200, 40, 260, 100, 0.8]])
        faces = rec._detect_faces(np.zeros((600, 800, 3), np.uint8), "cam_a", [[100, 90, 400, 500]])
        self.assertEqual(len(faces), 2)
        self.assertEqual(identity.get_feat.call_count, 2)     # full frame, then only the new face
        self.assertEqual(len(identity.get_feat.call_args.args[0]), 1)
        np.testing.assert_allclose(faces[1].bbox, [255, 85, 315, 145])  # moved into frame coordinates
        self.assertEqual(rec.app.det_model.detect.call_args.kwargs["input_size"], (640, 640))

    def test_faces_too_small_to_use_are_not_embedded(self):
        # Under FACE_POSSIBLE_MIN_SIZE (40 px) or FACE_POSSIBLE_MIN_CONFIDENCE
        # every later check rejects a face before reading its embedding.
        rec, identity, landmark = self.recognizer(
            [[100, 100, 160, 160, 0.9], [300, 100, 330, 130, 0.9], [400, 100, 470, 170, 0.2]], [])
        faces = rec._detect_faces(np.zeros((600, 800, 3), np.uint8), "cam_a", [])
        self.assertEqual(len(faces), 3)
        self.assertIsNotNone(faces[0].embedding)
        self.assertIsNone(faces[1].embedding)
        self.assertIsNone(faces[2].embedding)
        self.assertEqual(identity.get_feat.call_count, 1)      # one batch
        self.assertEqual(len(identity.get_feat.call_args.args[0]), 1)
        self.assertEqual(landmark.get.call_count, 1)


class PoorFaceHoldTests(unittest.TestCase):
    """A rejected (poor) face that resembles an enrolled person holds the
    track instead of letting the body create a false unknown."""

    def recognizer(self, det_score, embedding):
        import config
        from python_engine.face_quality import FaceEvidence
        rec = ArcFaceRecognizer.__new__(ArcFaceRecognizer)
        rec.inference_lock = threading.RLock()
        rec.gallery_lock = threading.RLock()
        rec.evidence = FaceEvidence()
        rec.crop_times, rec.crop_offsets = {}, {}
        rec.gallery_version = 0
        rec.known_embeddings = {"1": [np.array([1., 0., 0., 0.])]}
        rec.known_names, rec.known_roles, rec.valid_until = {"1": "Umair"}, {"1": "student"}, {}
        rec.emb_ids, rec.emb_matrix = ["1"], np.array([[1., 0., 0., 0.]])
        face = SimpleNamespace(det_score=det_score, bbox=np.array([20., 20., 140., 140.]),
                               pose=np.array([-30., 18., 0.]), embedding=np.asarray(embedding))
        rec.app = SimpleNamespace(get=Mock(return_value=[face]))
        return rec

    def image(self):
        return np.random.default_rng(7).integers(60, 200, (200, 200, 3), dtype=np.uint8)

    def test_poor_face_like_an_enrolled_person_is_held_not_named(self):
        rec = self.recognizer(0.58, [0.53, np.sqrt(1 - 0.53 ** 2), 0., 0.])  # measured case
        result = rec.detect_and_recognize(self.image(), cam_id="cam_a")
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["identity_pending"])
        self.assertFalse(result[0]["is_known"])
        self.assertIsNone(result[0]["student_id"])
        self.assertIsNone(result[0]["embedding"])          # never used for unknown galleries

    def test_poor_face_of_someone_else_is_ignored_as_before(self):
        rec = self.recognizer(0.58, [0.20, np.sqrt(1 - 0.20 ** 2), 0., 0.])
        self.assertEqual(rec.detect_and_recognize(self.image(), cam_id="cam_a"), [])

    def test_held_frames_never_count_toward_naming(self):
        rec = self.recognizer(0.58, [0.70, np.sqrt(1 - 0.70 ** 2), 0., 0.])
        for _ in range(5):
            result = rec.detect_and_recognize(self.image(), cam_id="cam_a")
            self.assertFalse(result[0]["is_known"])


class NewIdentityQualityTests(unittest.TestCase):
    def face(self, size=120, level=120, seed=3):
        rng = np.random.default_rng(seed)
        return np.clip(rng.normal(level, 40, (size, size, 3)), 0, 255).astype(np.uint8)

    def test_only_a_clear_lit_frontal_face_may_create_a_new_id(self):
        import config
        from python_engine.face_quality import good_enough_for_new_identity as ok
        self.assertTrue(ok(self.face(), 10, config))
        self.assertFalse(ok(self.face(level=30), 10, config))      # backlit silhouette
        self.assertFalse(ok(self.face(size=60), 10, config))       # too small to enroll
        self.assertFalse(ok(self.face(), 60, config))              # turned beyond 45 degrees
        self.assertFalse(ok(self.face(), None, config))            # angle unknown
        self.assertFalse(ok(np.full((120, 120, 3), 120, np.uint8), 10, config))  # blurred/flat
        self.assertFalse(ok(None, 10, config))


class BodyOnlyNewIdTests(unittest.TestCase):
    def test_body_only_id_waits_until_the_person_has_been_in_view_long_enough(self):
        import config
        from python_engine.reid_manager import ReIDManager
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        saved = config.DATA_DIR
        config.DATA_DIR = folder.name
        self.addCleanup(setattr, config, "DATA_DIR", saved)
        reid = ReIDManager()
        rng = np.random.default_rng(11)
        reid._create_identity(unit(rng.normal(size=512)), "cam_a")      # someone else, seen before
        body = unit(rng.normal(size=512))                               # clearly a new body
        clock = {"t": 1000.0}
        with patch("python_engine.reid_manager.time.time", lambda: clock["t"]):
            created = None
            for frame in range(120):                                    # 8.5 AI frames per second, 14 s
                clock["t"] = 1000.0 + frame / 8.5
                created, _ = reid.find_or_create(body + rng.normal(0, 0.01, 512), "cam_a", "cam_a_1",
                                                 bbox=[100, 100, 300, 600])
                if created:
                    break
        self.assertIsNotNone(created)
        self.assertGreaterEqual(clock["t"] - 1000.0, config.REID_NEW_ID_MIN_SECONDS)


class RecentBodyMatchTests(unittest.TestCase):
    def setUp(self):
        import config
        from python_engine.reid_manager import ReIDManager
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        saved = config.DATA_DIR
        config.DATA_DIR = folder.name
        self.addCleanup(setattr, config, "DATA_DIR", saved)
        self.reid = ReIDManager()
        rng = np.random.default_rng(21)
        self.dress = unit(rng.normal(size=512))
        self.woman = self.reid._create_identity(self.dress, "cam_a")
        self.other = unit(rng.normal(size=512))

    def test_same_body_seen_moments_ago_on_this_camera_is_found(self):
        import time as clock
        now = clock.time()
        self.assertEqual(self.reid.recent_body_match(self.dress, "cam_a", now, 0.80, 120), self.woman)

    def test_different_body_other_camera_or_long_ago_is_not(self):
        import time as clock
        now = clock.time()
        self.assertIsNone(self.reid.recent_body_match(self.other, "cam_a", now, 0.80, 120))
        self.assertIsNone(self.reid.recent_body_match(self.dress, "cam_b", now, 0.80, 120))
        self.assertIsNone(self.reid.recent_body_match(self.dress, "cam_a", now + 300, 0.80, 120))
        similar = face_at(0.5, self.dress, self.other)   # children in similar clothes
        self.assertIsNone(self.reid.recent_body_match(similar, "cam_a", now, 0.80, 120))


class SafeSaveTests(unittest.TestCase):
    def test_saved_file_is_complete_and_no_temporary_file_is_left(self):
        from python_engine.runtime_helpers import save_npy_atomic
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "UNK-015.npy"
        path.write_bytes(b"\x00" * 64)                     # a damaged earlier file
        data = np.arange(1024, dtype=np.float32).reshape(2, 512)
        save_npy_atomic(path, data)
        np.testing.assert_array_equal(np.load(path), data)
        self.assertEqual([p.name for p in Path(folder.name).iterdir()], ["UNK-015.npy"])


class RetireEnrolledUnknownTests(unittest.TestCase):
    def setUp(self):
        import config
        from python_engine.reid_manager import ReIDManager
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        saved = config.DATA_DIR
        config.DATA_DIR = self.folder.name
        self.addCleanup(setattr, config, "DATA_DIR", saved)
        self.reid = ReIDManager()
        self.faces = AnonymousFaceReID(gallery_dir=str(Path(self.folder.name) / "faces"))
        rng = np.random.default_rng(9)
        self.ayan_face = unit(rng.normal(size=512))
        self.old_id = self.reid.create_from_face("cam_a_697", "cam_a", unit(rng.normal(size=512)))
        self.faces.add(self.old_id, self.ayan_face)
        self.backup = str(Path(self.folder.name) / "backup")

    def test_old_unknown_id_stops_matching_and_is_backed_up(self):
        self.assertEqual(self.faces.match(self.ayan_face)[0], self.old_id)
        faces_backup = str(Path(self.backup) / "faces")
        body_backup = str(Path(self.backup) / "body")
        self.assertTrue(self.faces.retire(self.old_id, faces_backup))
        self.assertTrue(self.reid.retire_identity(self.old_id, body_backup))
        self.assertIsNone(self.faces.match(self.ayan_face)[0])
        self.assertNotIn(self.old_id, self.reid.unknown_gallery)
        self.assertIsNone(self.reid.track_states["cam_a_697"]["global_id"])
        # Both files are kept, one per folder (they share a name).
        for folder in (faces_backup, body_backup):
            self.assertEqual([p.name for p in Path(folder).iterdir()], [f"{self.old_id}.npy"])
        self.assertFalse(self.faces.retire(self.old_id, faces_backup))
        self.assertFalse(self.reid.retire_identity(self.old_id, body_backup))

    def test_retired_id_is_dropped_from_presence_without_an_exit(self):
        from python_engine.presence_events import PresenceTracker
        presence = PresenceTracker(gap=30)
        presence.observe(self.old_id, "cam_a", 0, known=False)
        presence.observe(self.old_id, "cam_b", 0, known=False)
        self.assertEqual(sorted(presence.forget_identity(self.old_id)), ["cam_a", "cam_b"])
        self.assertEqual(presence.sweep("cam_a", 100) + presence.sweep("cam_b", 100), [])


if __name__ == "__main__":
    unittest.main()

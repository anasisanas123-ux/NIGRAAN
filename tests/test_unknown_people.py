"""Unknown-person IDs: who gets one, who keeps it, and deleting them. Offline: no models."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from python_engine import engine_api
from python_engine import reid_manager as module
from python_engine.identity_cache import heavily_overlapped


def person(seed):
    vector = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return vector / np.linalg.norm(vector)


def view(base, similarity, seed=99):
    """A crop of the same clothing with the given similarity to `base`."""
    other = person(seed)
    other = other - np.dot(other, base) * base
    other /= np.linalg.norm(other)
    return similarity * base + np.sqrt(1 - similarity ** 2) * other


LEFT, RIGHT, FAR_RIGHT = [50, 100, 200, 500], [600, 100, 750, 500], [1000, 100, 1150, 500]


class UnknownPeopleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = 1_000_000.0
        for item in (patch.object(config, "DATA_DIR", folder.name),   # never the real gallery
                     patch.object(module.time, "time", lambda: self.clock)):
            item.start()
            self.addCleanup(item.stop)
        self.reid = module.ReIDManager()
        self.assertTrue(self.reid.gallery_dir.startswith(folder.name))
        self.assertTrue(self.reid.snapshot_dir.startswith(folder.name))

    def watch(self, track, embedding, box, seconds=8.0, camera="cam_a"):
        """Show a person to the manager for some seconds; return their ID (or None)."""
        found, end = None, self.clock + seconds
        while self.clock < end and found is None:
            self.clock += 0.25
            found = self.reid.find_or_create(embedding, camera, track, bbox=box)[0]
        return found

    def test_two_people_get_two_ids_within_a_few_seconds(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        self.reid.touch_tracks("cam_a", {"cam_a_1": (first, LEFT)})
        second = self.watch("cam_a_2", person(2), RIGHT)
        self.assertTrue(first and second)
        self.assertNotEqual(first, second)

    def test_a_person_who_returns_keeps_the_id(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        self.clock += 60
        self.assertEqual(self.watch("cam_a_9", view(person(1), 0.86), RIGHT), first)

    def test_an_in_between_score_does_not_stay_unknown_forever(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        self.clock += 60
        self.assertEqual(self.watch("cam_a_9", view(person(1), 0.73), RIGHT, 12), first)
        self.clock += 60
        other = self.watch("cam_a_10", view(person(1), 0.62, seed=5), RIGHT, 12)
        self.assertIsNotNone(other)
        self.assertNotEqual(other, first)

    def test_an_id_visible_elsewhere_in_the_picture_is_not_given_twice(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        found = None
        for _ in range(48):
            self.clock += 0.25
            self.reid.touch_tracks("cam_a", {"cam_a_1": (first, LEFT)})
            found = found or self.reid.find_or_create(view(person(1), 0.9), "cam_a", "cam_a_2", bbox=FAR_RIGHT)[0]
        self.assertIsNotNone(found)
        self.assertNotEqual(found, first)

    def test_a_second_box_on_the_same_person_gets_no_id(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        for _ in range(48):
            self.clock += 0.25
            self.reid.touch_tracks("cam_a", {"cam_a_1": (first, LEFT)})
            found = self.reid.find_or_create(view(person(1), 0.9), "cam_a", "cam_a_2", bbox=[52, 105, 203, 498])[0]
            self.assertIsNone(found)
        self.assertEqual(len(self.reid.unknown_gallery), 1)

    def test_other_views_of_a_tracked_person_are_learned(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        back = view(person(1), 0.70)
        self.assertTrue(self.reid.learn_view(first, back, "cam_a"))
        self.assertGreater(self.reid._identity_score(back, self.reid.unknown_gallery[first]), 0.75)

    def test_a_track_that_jumped_to_another_known_person_is_reported(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        self.reid.touch_tracks("cam_a", {"cam_a_1": (first, LEFT)})
        self.watch("cam_a_2", person(2), RIGHT)
        self.assertFalse(self.reid.learn_view(first, person(2), "cam_a"))

    def test_a_look_that_fits_somebody_else_better_is_not_learned(self):
        first, second = self.make(person(1), "cam_a"), self.make(person(2), "cam_a")
        mix = lambda x: self.reid._normalize(x * person(1) + person(2))
        stored = len(self.reid.unknown_gallery[first]["embeddings"])
        for share, keeps in ((0.80, False), (0.97, True)):   # clearly the other one / unsure
            look = mix(share)
            own, other = (self.reid._identity_score(look, self.reid.unknown_gallery[g]) for g in (first, second))
            self.assertGreater(other, own)
            self.reid.swap_score, self.reid.swap_margin = 0.6, 0.10
            self.assertEqual(self.reid.learn_view(first, look, "cam_a"), keeps, (own, other))
            self.assertEqual(len(self.reid.unknown_gallery[first]["embeddings"]), stored)

    def make(self, embedding, camera, count=6):
        views = [view(embedding, 0.97, seed=200 + n) for n in range(count)]
        return self.reid._create_identity(embedding, camera, initial_embeddings=views)

    def test_one_person_numbered_on_two_cameras_is_found_and_merged(self):
        on_a, other = self.make(person(1), "cam_a"), self.make(person(2), "cam_a")
        on_b = self.make(view(person(1), 0.90), "cam_b")
        pair = self.reid.cross_camera_duplicate()
        self.assertEqual({pair[0], pair[1]}, {on_a, on_b})
        self.assertIsNone(self.reid.cross_camera_duplicate(lambda a, b: False))   # faces differ
        self.reid.touch_tracks("cam_a", {"cam_a_1": (on_a, LEFT)})                # visible on both at once
        self.reid.touch_tracks("cam_b", {"cam_b_1": (on_b, LEFT)})
        self.assertEqual(self.reid.merge_identities(on_a, on_b), (on_a, on_b))
        self.assertIsNone(self.reid.cross_camera_duplicate())
        self.assertTrue(self.reid.exists(other))

    def test_two_similar_candidates_are_left_alone(self):
        self.make(person(1), "cam_a")
        self.make(view(person(1), 0.97, seed=50), "cam_a")
        self.make(view(person(1), 0.90, seed=51), "cam_b")
        self.assertIsNone(self.reid.cross_camera_duplicate())

    def test_shared_camera_look_does_not_hide_the_same_person(self):
        # Everyone on a camera shares its light and colours, so the plain margin is too small.
        def seen(number, camera):
            look = person(number) + 1.8 * person(100 + camera) + 1.8 * person(200)
            return look / np.linalg.norm(look)
        ids = {(n, cam): self.make(seen(n, cam), f"cam_{'ab'[cam]}") for cam in (0, 1) for n in (1, 2, 3)}
        self.reid.cross_merge_relative_people = 99       # the plain rule alone finds nobody
        self.reid.cross_merge_score = 0.99
        self.assertIsNone(self.reid.cross_camera_duplicate())
        self.reid.cross_merge_relative_people, self.reid.cross_merge_relative_score = 3, 0.5
        pair = self.reid.cross_camera_duplicate()
        self.assertIn({pair[0], pair[1]}, [{ids[n, 0], ids[n, 1]} for n in (1, 2, 3)])
        self.reid.cross_merge_relative_people = 4        # too few people to know the camera's look
        self.assertIsNone(self.reid.cross_camera_duplicate())

    def test_someone_filling_the_picture_waits_longer_for_an_unknown_id(self):
        def seconds_to_id(track, embedding, box, close_up):
            start = self.clock
            while self.clock < start + 8:
                self.clock += 0.25
                if self.reid.find_or_create(embedding, "cam_a", track, bbox=box, close_up=close_up)[0]:
                    return self.clock - start
        self.assertLess(seconds_to_id("cam_a_1", person(1), LEFT, False), 2.0)
        self.assertGreaterEqual(seconds_to_id("cam_a_2", person(2), RIGHT, True), 2.5)

    def test_two_people_in_one_picture_are_never_merged(self):
        a, b = self.make(person(1), "cam_a"), self.make(view(person(1), 0.95), "cam_a")
        self.assertIsNone(self.reid.cross_camera_duplicate())
        self.reid.touch_tracks("cam_a", {"cam_a_1": (a, LEFT), "cam_a_2": (b, RIGHT)})
        self.assertIsNone(self.reid.merge_identities(a, b))

    def test_deleted_people_are_gone_and_their_numbers_are_not_reused(self):
        first = self.watch("cam_a_1", person(1), LEFT)
        self.assertTrue(self.reid.remove(first))
        self.assertFalse(self.reid.exists(first))
        self.assertFalse(self.reid.remove(first))
        again = module.ReIDManager()          # also after a restart
        self.assertFalse(again.unknown_gallery)
        self.reid = again
        second = self.watch("cam_a_5", person(1), LEFT)
        self.assertGreater(int(second[4:]), int(first[4:]))
        self.assertEqual(self.reid.clear(), [second])
        self.assertFalse(self.reid.unknown_gallery)

    def test_only_the_hidden_person_is_skipped_in_an_overlap(self):
        front, behind = [100, 100, 300, 600], [120, 105, 290, 480]
        self.assertEqual(heavily_overlapped({"front": front, "behind": behind, "far": FAR_RIGHT}, 0.9), {"behind"})


class DeleteRouteTests(unittest.TestCase):
    def setUp(self):
        self.reid, self.faces, self.presence = Mock(), Mock(), Mock()
        self.reid.resolve.side_effect = lambda value: value
        self.reid.clear.return_value = ["UNK-001"]
        self.faces.identities.return_value = ["UNK-002"]
        patcher = patch.object(engine_api, "unknown_stores", (self.reid, self.faces, self.presence))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = engine_api.app.test_client()

    def test_one_and_all(self):
        self.assertEqual(self.client.delete("/unknowns/UNK-007").status_code, 200)
        self.reid.remove.assert_called_once_with("UNK-007")
        reply = self.client.delete("/unknowns").get_json()
        self.assertEqual(reply["data"]["removed"], ["UNK-001", "UNK-002"])

    def test_bad_ids_and_other_computers_are_refused(self):
        self.assertEqual(self.client.delete("/unknowns/..%5Cconfig").status_code, 400)
        self.assertEqual(self.client.delete("/unknowns", environ_base={"REMOTE_ADDR": "10.0.0.9"}).status_code, 403)
        self.assertEqual(self.client.post("/restart", environ_base={"REMOTE_ADDR": "10.0.0.9"}).status_code, 403)
        self.reid.clear.assert_not_called()

    def test_restart_replies_before_the_engine_stops(self):
        with patch("python_engine.restart.restart") as restart:
            reply = self.client.post("/restart")
        self.assertEqual(reply.status_code, 200)
        restart.assert_called_once()


if __name__ == "__main__":
    unittest.main()

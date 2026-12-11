"""Arrival and exit log events from per-frame identities. Offline."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.presence_events import PresenceTracker


class PresenceTests(unittest.TestCase):
    def setUp(self):
        self.p = PresenceTracker(gap=30, transition_window=120)

    def test_one_entry_per_visit_and_an_exit_with_the_time_stayed(self):
        self.assertEqual(self.p.observe('S1', 'cam_a', 100, known=True, track=1)['event_type'], 'entered')
        for t in (101, 110, 125, 140):  # still there, including short gaps
            self.assertIsNone(self.p.observe('S1', 'cam_a', t, known=True, track=1))
        self.assertEqual(self.p.sweep('cam_a', 165), [])  # 25 s since last seen: not gone yet
        exits = self.p.sweep('cam_a', 171)
        self.assertEqual(len(exits), 1)
        self.assertEqual((exits[0]['identity'], exits[0]['left'], exits[0]['duration']), ('S1', 140, 40))
        self.assertEqual(self.p.sweep('cam_a', 200), [])  # logged once only

    def test_coming_back_later_is_a_new_entry(self):
        self.p.observe('S1', 'cam_a', 0, known=True)
        self.p.sweep('cam_a', 31)
        self.assertEqual(self.p.observe('S1', 'cam_a', 600, known=True)['event_type'], 'entered')

    def test_returning_after_a_long_gap_without_a_sweep_is_still_a_new_entry(self):
        self.p.observe('S1', 'cam_a', 0, known=True)
        self.assertEqual(self.p.observe('S1', 'cam_a', 100, known=True)['event_type'], 'entered')

    def test_unknown_person_is_first_seen_then_reappeared(self):
        self.assertEqual(self.p.observe('UNK-001', 'cam_a', 0, known=False)['event_type'], 'first_seen')
        self.p.sweep('cam_a', 40)
        self.assertEqual(self.p.observe('UNK-001', 'cam_a', 300, known=False)['event_type'], 'reappeared')

    def test_moving_to_another_camera_is_a_camera_change_from_that_camera(self):
        self.p.observe('S1', 'cam_a', 0, known=True)
        arrival = self.p.observe('S1', 'cam_b', 20, known=True)
        self.assertEqual(arrival, {'event_type': 'camera_transition', 'previous_camera': 'cam_a'})

    def test_a_camera_seen_long_ago_is_not_a_camera_change(self):
        self.p.observe('S1', 'cam_a', 0, known=True)
        self.assertEqual(self.p.observe('S1', 'cam_b', 500, known=True)['event_type'], 'entered')

    def test_cameras_are_swept_independently(self):
        self.p.observe('S1', 'cam_a', 0, known=True)
        self.p.observe('S2', 'cam_b', 0, known=True)
        self.assertEqual([e['identity'] for e in self.p.sweep('cam_b', 40)], ['S2'])
        self.assertEqual([e['identity'] for e in self.p.sweep('cam_a', 40)], ['S1'])

    def test_stray_unknown_on_the_same_track_is_dropped_once_recognised(self):
        self.p.observe('UNK-004', 'cam_a', 0, known=False, track=7)
        self.p.observe('UNK-009', 'cam_a', 0, known=False, track=8)  # someone else
        self.assertEqual(self.p.forget_unknown_on_track('cam_a', 7, 'S1'), ['UNK-004'])
        self.p.observe('S1', 'cam_a', 1, known=True, track=7)
        self.assertEqual(sorted(e['identity'] for e in self.p.sweep('cam_a', 60)), ['S1', 'UNK-009'])


if __name__ == '__main__':
    unittest.main()

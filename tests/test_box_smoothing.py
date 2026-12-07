"""Steady display boxes: no tremble when still, follows real movement. Offline."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_engine.box_smoothing import BoxSmoother


class BoxSmootherTests(unittest.TestCase):
    def test_a_still_person_gets_a_steady_box_despite_detector_jitter(self):
        smoother = BoxSmoother()
        rng = np.random.default_rng(0)
        base = np.array([100.0, 60.0, 280.0, 300.0])     # a seated person in the preview
        drawn = [smoother.smooth(("7", "body_bbox"), base + rng.uniform(-4, 4, 4), t * 0.05)
                 for t in range(40)]
        moves = [max(abs(a - b) for a, b in zip(x, y)) for x, y in zip(drawn, drawn[1:])]
        self.assertEqual(max(moves), 0)                   # raw jitter up to 8 px: no visible change

    def test_real_movement_is_followed_and_settles_on_the_new_place(self):
        smoother = BoxSmoother()
        smoother.smooth(("7", "body_bbox"), [100, 60, 280, 300], 0.0)
        target = [140, 60, 320, 300]                      # moved 40 px to the right
        drawn = [smoother.smooth(("7", "body_bbox"), target, 0.05 * (t + 1)) for t in range(12)]
        xs = [box[0] for box in drawn]
        self.assertTrue(all(b >= a for a, b in zip(xs, xs[1:])))   # moves one way, no overshoot
        self.assertLessEqual(abs(drawn[-1][0] - 140), 8)            # within the dead band (4% of 180 px)

    def test_a_big_jump_snaps_instead_of_sliding_across_the_screen(self):
        smoother = BoxSmoother()
        smoother.smooth(("7", "body_bbox"), [100, 60, 280, 300], 0.0)
        self.assertEqual(smoother.smooth(("7", "body_bbox"), [400, 60, 580, 300], 0.05),
                         [400, 60, 580, 300])

    def test_tracks_are_independent_and_unseen_ones_are_forgotten(self):
        smoother = BoxSmoother(forget_after=2.0)
        smoother.smooth(("7", "body_bbox"), [100, 60, 280, 300], 0.0)
        self.assertEqual(smoother.smooth(("8", "body_bbox"), [102, 61, 282, 301], 0.0),
                         [102, 61, 282, 301])             # a new track starts exactly where it is
        smoother.smooth(("8", "body_bbox"), [102, 61, 282, 301], 3.0)
        smoother.forget_stale(3.0)
        self.assertEqual(set(smoother.boxes), {("8", "body_bbox")})


if __name__ == "__main__":
    unittest.main()

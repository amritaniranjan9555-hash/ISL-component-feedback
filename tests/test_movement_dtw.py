"""Movement measure v3 (DTW-based, speed-invariant) on hand-made trajectories."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from isl import movement_dtw as mv  # noqa: E402
from test_movement_measure import clip, line  # noqa: E402


def curve(n, scale=1.0, angle=0.0):
    """An arc (not a straight line, so the shape term is informative)."""
    t = np.linspace(0, 1, n)
    P = np.c_[t * 0.6, 0.15 * np.sin(np.pi * t)] * scale
    a = np.radians(angle)
    return P @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def refs(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return [clip(curve(10, scale=rng.uniform(0.85, 1.15), angle=rng.uniform(-8, 8)) + rng.normal(0, 0.01, (10, 2)))
            for _ in range(n)]


class TestMovementDTW(unittest.TestCase):
    def setUp(self):
        self.refs = refs()
        self.scale = mv.fit_align_scale([X for X, _ in self.refs])
        self.spread = mv.fit_spread([mv.reference_descriptors(X, lab) for X, lab in self.refs])
        self.ref_X, self.ref_lab = clip(curve(10))

    def eff(self, X):
        return mv.attempt_vs_reference(X, self.ref_X, self.ref_lab, self.spread, self.scale)[0]

    def test_speed_change_is_not_an_error(self):
        for n in (14, 20):                       # same path, slower (more frames)
            X, _ = clip(curve(n))
            self.assertLess(self.eff(X), 2.0, n)

    def test_smaller_and_reversed_movement_are_errors(self):
        X, _ = clip(curve(10, scale=0.2))
        self.assertGreaterEqual(self.eff(X), 2.0)
        X, _ = clip(curve(10, angle=180))
        self.assertGreaterEqual(self.eff(X), 2.0)

    def test_short_reference_segment_is_not_measurable(self):
        X, lab = clip(line(0.5, n=1))
        self.assertIsNone(mv.reference_descriptors(X, lab))
        e, parts = mv.attempt_vs_reference(self.ref_X, X, lab, self.spread, self.scale)
        self.assertIsNone(e)
        self.assertEqual(parts, {})

    def test_scorer_and_threshold(self):
        sc = mv.MovementScorer(self.refs, self.scale, self.spread)
        good = [sc.score(clip(curve(10, scale=s))[0]) for s in (0.95, 1.0, 1.05, 0.98)]
        sc.tau = mv.fit_threshold(good, max_false_alarm=0.0)
        self.assertFalse(any(sc.flag(g) for g in good))
        self.assertTrue(sc.flag(sc.score(clip(curve(10, scale=0.2))[0])))
        self.assertFalse(sc.flag(None))           # not measurable is never flagged

    def test_fit_threshold_rate(self):
        v = list(range(100))
        tau = mv.fit_threshold(v, 0.05)
        self.assertLessEqual(sum(x > tau for x in v), 5)
        self.assertIsNone(mv.fit_threshold([None, None]))


if __name__ == "__main__":
    unittest.main()

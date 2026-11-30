"""Movement effect measure v2 on hand-made trajectories."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.features_v2 import FEATURE_NAMES_V2, N_FEATURES  # noqa: E402
from isl.movement_measure import (active_range_from_labels, movement_descriptors,  # noqa: E402
                                  movement_effect, movement_spread)

PX = FEATURE_NAMES_V2.index("dominant.location.palm_x")
PY = FEATURE_NAMES_V2.index("dominant.location.palm_y")
SP = FEATURE_NAMES_V2.index("dominant.movement.speed")


def clip(path, rest=3, hold=4):
    """rest, hold, `path` (move), hold, rest; palm positions in sw."""
    path = np.asarray(path, float)
    pts = ([path[0]] * (rest + hold) + list(path) + [path[-1]] * (hold + rest))
    T = len(pts)
    X = np.full((T, N_FEATURES), 0.0, np.float32)
    X[:, PX] = [p[0] for p in pts]
    X[:, PY] = [p[1] for p in pts]
    X[:, SP] = np.r_[0, np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1)] * 15
    labels = np.array(["rest"] * rest + ["hold"] * hold + ["move"] * len(path) + ["hold"] * hold + ["rest"] * rest)
    return X, labels


def line(length, n=10, angle=0.0):
    t = np.linspace(0, 1, n)[:, None]
    return t * length * np.array([[np.cos(np.radians(angle)), np.sin(np.radians(angle))]])


class TestMovementMeasure(unittest.TestCase):
    def test_active_range_rule(self):
        lab = np.array(["rest", "missing", "hold", "move", "missing", "rest"])
        self.assertEqual(active_range_from_labels(lab), (1, 4))
        self.assertIsNone(active_range_from_labels(np.array(["rest", "missing"])))

    def test_descriptors_of_a_straight_line(self):
        X, lab = clip(line(1.0, n=11, angle=90))
        d = movement_descriptors(X, lab)
        self.assertAlmostEqual(d["extent"], 1.0, places=5)
        self.assertAlmostEqual(d["path_length"], 1.0, places=5)
        self.assertAlmostEqual(d["direction"], 90.0, places=5)
        s, e = d["segment"]
        self.assertEqual((s, e), (6, 18))           # end of first hold .. start of last hold

    def test_effects(self):
        ref = [movement_descriptors(*clip(line(L, angle=a))) for L, a in
               ((0.9, 0), (1.0, 5), (1.1, -5), (1.0, 3), (0.95, -2))]
        spread = movement_spread(ref)
        src = movement_descriptors(*clip(line(1.0)))
        small = movement_descriptors(*clip(line(0.2)))
        rev = movement_descriptors(*clip(line(1.0, angle=180)))
        same = movement_descriptors(*clip(line(1.0)))
        self.assertGreater(movement_effect(src, small, spread)[0], 2)
        self.assertGreater(movement_effect(src, rev, spread)[1]["direction"], 2)
        self.assertEqual(movement_effect(src, same, spread)[0], 0.0)

    def test_tiny_net_displacement_has_no_direction(self):
        circle = 0.5 * np.c_[np.cos(np.linspace(0, 2 * np.pi, 13)), np.sin(np.linspace(0, 2 * np.pi, 13))]
        d = movement_descriptors(*clip(circle))
        self.assertIsNone(d["direction"])
        self.assertGreater(d["path_length"], 2.5)

    def test_missing_frames_ignored(self):
        X, lab = clip(line(1.0, n=11))
        X[10, [PX, PY]] = np.nan
        lab[10] = "missing"
        d = movement_descriptors(X, lab)
        self.assertTrue(np.isfinite(d["extent"]) and np.isfinite(d["path_length"]))


if __name__ == "__main__":
    unittest.main()

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isl.cleaning import clean_sequence, mirror_clean  # noqa: E402
from isl.features import (HANDSHAPE_NAMES, LOCATION_NAMES, MOVEMENT_NAMES,  # noqa: E402
                          compute_features, handshape_features)
from isl.segmentation import segment_hand  # noqa: E402
from helpers import drop_hand, synthetic_raw  # noqa: E402


def rotation(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.raw = synthetic_raw(T=30)
        self.F = compute_features(clean_sequence(self.raw))

    def test_dimensions(self):
        for hand in ("left", "right"):
            self.assertEqual(self.F[f"handshape_{hand}"].shape, (30, len(HANDSHAPE_NAMES)))
            self.assertEqual(self.F[f"location_{hand}"].shape, (30, len(LOCATION_NAMES)))
            self.assertEqual(self.F[f"movement_{hand}"].shape, (30, len(MOVEMENT_NAMES)))
            self.assertEqual(self.F[f"orientation_{hand}"].shape, (30, 6))

    def test_handshape_invariant_to_rotation_scale_translation(self):
        w = self.raw["right_hand_world"][:1].astype(float)
        base = handshape_features(w)
        moved = (w[0] @ rotation("z", 40).T @ rotation("y", 25).T) * 1.7 + 0.3
        # arccos near 0 deg amplifies float rounding to ~1e-6 deg
        np.testing.assert_allclose(handshape_features(moved[None]), base, atol=1e-4)

    def test_handshape_flat_hand_is_straight(self):
        # PIP and DIP joints of index..pinky (columns: finger*3 + [1, 2]).
        # MCP angles are not 0 for a flat hand: wrist->MCP bones fan out.
        cols = [3 * f + k for f in range(1, 5) for k in (1, 2)]
        flex = self.F["handshape_right"][0, cols]
        self.assertTrue((flex < 1.0).all(), flex)

    def test_palm_normal_unit_and_perpendicular(self):
        o = self.F["orientation_right"][self.F["orientation_right_valid"]]
        self.assertGreater(len(o), 0)
        np.testing.assert_allclose(np.linalg.norm(o[:, :3], axis=1), 1, atol=1e-6)
        self.assertTrue((np.abs((o[:, :3] * o[:, 3:]).sum(1)) < 0.2).all())

    def test_left_right_normals_mirror(self):
        # same flat hand in both slots: mirrored hands should give normals
        # with opposite X when the hand geometry is mirrored
        c = clean_sequence(self.raw)
        m = mirror_clean(c)
        F, Fm = compute_features(c), compute_features(m)
        np.testing.assert_allclose(Fm["orientation_left"][:, 0], -F["orientation_right"][:, 0], atol=1e-6)
        np.testing.assert_allclose(Fm["handshape_left"], F["handshape_right"], atol=1e-6)

    def test_missing_frames_are_nan_not_zero(self):
        raw = drop_hand(synthetic_raw(T=30), "right", slice(8, 20))
        F = compute_features(clean_sequence(raw))
        for g in ("handshape", "location", "movement", "orientation"):
            self.assertFalse(F[f"{g}_right_valid"][8:20].any())
            self.assertTrue(np.isnan(F[f"{g}_right"][8:20]).all())

    def test_velocity_units(self):
        T = 30
        path = np.zeros((T, 2))
        # 4 px / frame upwards (moving sideways would run into the left hand,
        # which the duplicate rule would then correctly remove)
        path[:, 1] = -np.arange(T) * 4.0
        F = compute_features(clean_sequence(synthetic_raw(T=T, hand_path=path, shoulder_px=80)))
        vy = F["movement_right"][10, 5]
        self.assertAlmostEqual(vy, 4.0 / 80.0 * 15.0, places=2)   # shoulder widths / s, up = +
        self.assertAlmostEqual(F["movement_right"][10, 4], 0.0, places=6)
        s = F["movement_summary_right"]
        self.assertAlmostEqual(s[0], (T - 1) * 4.0 / 80.0, places=2)   # path length


class TestSegmentation(unittest.TestCase):
    def _movement(self, speeds, y=0.0):
        m = np.full((len(speeds), 9), 0.0)
        m[:, 1] = y
        m[:, 6] = speeds
        return m

    def test_hold_move_hold(self):
        sp = [0.1] * 5 + [3.0] * 6 + [0.1] * 5
        seg = segment_hand(self._movement(sp), np.ones(16, bool), 15.0)
        self.assertEqual([s["label"] for s in seg["segments"]], ["hold", "move", "hold"])
        self.assertEqual(seg["segments"][1]["start_frame"], 5)

    def test_missing_is_not_hold(self):
        sp = np.array([0.1] * 5 + [np.nan] * 5 + [0.1] * 5)
        valid = np.isfinite(sp)
        seg = segment_hand(self._movement(sp), valid, 15.0)
        self.assertTrue((seg["labels"][5:10] == "missing").all())

    def test_rest_and_active_range(self):
        sp = [0.1] * 4 + [3.0] * 4 + [0.1] * 4
        m = self._movement(sp, y=0.0)
        m[:4, 1] = -1.8                          # hands down at the start
        seg = segment_hand(m, np.ones(12, bool), 15.0)
        self.assertTrue((seg["labels"][:4] == "rest").all())
        self.assertEqual(seg["active_range"], (4, 11))

    def test_active_range_extends_over_missing_until_rest(self):
        sp = np.array([0.1] * 3 + [np.nan] * 3 + [3.0] * 3 + [np.nan] * 3 + [0.1] * 3)
        m = self._movement(sp, y=0.0)
        m[:3, 1] = -1.8
        m[12:, 1] = -1.8
        seg = segment_hand(m, np.isfinite(sp), 15.0)
        self.assertEqual(seg["active_range"], (3, 11))

    def test_fast_frames_in_rest_zone_are_rest(self):
        sp = [1.5] + [0.1] * 3 + [3.0] * 4
        m = self._movement(sp, y=0.0)
        m[:4, 1] = -1.8
        seg = segment_hand(m, np.ones(8, bool), 15.0)
        self.assertTrue((seg["labels"][:4] == "rest").all())
        self.assertEqual(seg["active_range"], (4, 7))

    def test_single_slow_frame_is_not_a_hold(self):
        sp = [3.0] * 4 + [0.1] + [3.0] * 4
        seg = segment_hand(self._movement(sp), np.ones(9, bool), 15.0)
        self.assertEqual(seg["labels"][4], "move")


if __name__ == "__main__":
    unittest.main()

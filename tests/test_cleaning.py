import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isl.cleaning import (clean_sequence, interpolate_short_gaps, mirror_clean,  # noqa: E402
                          runs, smooth_valid_runs)
from helpers import drop_hand, synthetic_raw  # noqa: E402


class TestGapInterpolation(unittest.TestCase):
    def test_short_gap_is_filled_linearly(self):
        v = np.arange(10, dtype=float)[:, None]
        valid = np.ones(10, bool)
        valid[4:7] = False
        v[~valid] = np.nan
        filled, interp = interpolate_short_gaps(v, valid, max_gap=5)
        np.testing.assert_allclose(filled[:, 0], np.arange(10))
        self.assertEqual(interp.tolist(), (~valid).tolist())

    def test_long_gap_stays_missing(self):
        v = np.arange(20, dtype=float)[:, None]
        valid = np.ones(20, bool)
        valid[5:12] = False                          # 7 frames > max_gap
        v[~valid] = np.nan
        filled, interp = interpolate_short_gaps(v, valid, max_gap=5)
        self.assertTrue(np.isnan(filled[5:12]).all())
        self.assertFalse(interp.any())

    def test_leading_and_trailing_gaps_not_filled(self):
        v = np.arange(10, dtype=float)[:, None]
        valid = np.ones(10, bool)
        valid[:2] = valid[-2:] = False
        v[~valid] = np.nan
        filled, interp = interpolate_short_gaps(v, valid, max_gap=5)
        self.assertTrue(np.isnan(filled[:2]).all() and np.isnan(filled[-2:]).all())
        self.assertFalse(interp.any())

    def test_runs(self):
        self.assertEqual(runs([0, 1, 1, 0, 1]), [(1, 3), (4, 5)])
        self.assertEqual(runs([0, 0]), [])


class TestSmoothing(unittest.TestCase):
    def test_nan_frames_untouched_and_noise_reduced(self):
        rng = np.random.default_rng(0)
        t = np.linspace(0, 1, 40)
        clean = np.sin(2 * np.pi * t)[:, None]
        noisy = clean + rng.normal(0, 0.05, clean.shape)
        valid = np.ones(40, bool)
        valid[20:23] = False
        noisy[~valid] = np.nan
        sm = smooth_valid_runs(noisy, valid, 5, 2)
        self.assertTrue(np.isnan(sm[20:23]).all())
        err_before = np.nanmean((noisy - clean) ** 2)
        err_after = np.nanmean((sm - clean) ** 2)
        self.assertLess(err_after, err_before)


class TestCleanSequence(unittest.TestCase):
    def test_missing_hand_never_becomes_zero(self):
        raw = drop_hand(synthetic_raw(T=30), "right", slice(10, 20))   # 10-frame gap
        c = clean_sequence(raw)
        self.assertTrue(np.isnan(c["right_body"][10:20]).all())
        self.assertFalse(c["right_valid"][10:20].any())
        self.assertFalse((c["right_body"][c["right_valid"]] == 0).all(axis=(1, 2)).any())

    def test_short_gap_interpolated_and_flagged(self):
        raw = drop_hand(synthetic_raw(T=30), "right", slice(10, 13))
        c = clean_sequence(raw)
        self.assertTrue(c["right_interpolated"][10:13].all())
        self.assertTrue(c["right_valid"].all())
        self.assertFalse(c["right_detected"][10:13].any())

    def test_body_normalisation(self):
        c = clean_sequence(synthetic_raw(T=20, shoulder_px=80.0))
        self.assertAlmostEqual(c["body_scale_px"], 80.0, places=3)
        np.testing.assert_allclose(c["pose_body"][:, 11], [[0.5, 0.0]] * 20, atol=1e-6)
        np.testing.assert_allclose(c["pose_body"][:, 12], [[-0.5, 0.0]] * 20, atol=1e-6)
        self.assertGreater(c["pose_body"][0, 0, 1], 0)       # nose is UP (+Y)

    def test_scale_and_translation_invariance(self):
        a = clean_sequence(synthetic_raw(T=20, shoulder_px=80.0, centre=(320, 150)))
        b = clean_sequence(synthetic_raw(T=20, shoulder_px=80.0 * 1.0, centre=(250, 170)))
        np.testing.assert_allclose(a["right_body"], b["right_body"], atol=1e-6)

    def test_implausible_hand_rejected(self):
        raw = synthetic_raw(T=20)
        raw["right_hand"][5, :, 0] += 300 / 640      # hand out of reach of its elbow
        c = clean_sequence(raw)
        self.assertTrue(c["right_rejected"][5])
        self.assertFalse(c["right_detected"][5])
        self.assertTrue(c["right_interpolated"][5])   # 1-frame gap is refilled
        self.assertEqual(int(c["right_rejected"].sum()), 1)
        self.assertFalse(c["left_rejected"].any())

    def test_hand_kept_when_pose_wrist_is_wrong(self):
        # pose wrist misplaced (as seen in Good Morning/MVI_0098), hand within elbow reach
        raw = synthetic_raw(T=20)
        raw["pose"][5:10, 16, 1] += 120 / 360
        c = clean_sequence(raw)
        self.assertFalse(c["right_rejected"].any())

    def test_duplicate_hand_removed(self):
        raw = synthetic_raw(T=20)
        # left slot holds a copy of the right hand (shifted 3 px) in frame 7
        raw["left_hand"][7] = raw["right_hand"][7] + np.array([3 / 640, 0, 0], np.float32)
        c = clean_sequence(raw)
        self.assertTrue(c["left_rejected"][7])
        self.assertFalse(c["right_rejected"][7])

    def test_mirror_twice_is_identity(self):
        c = clean_sequence(synthetic_raw(T=10))
        mm = mirror_clean(mirror_clean(c))
        np.testing.assert_allclose(mm["right_body"], c["right_body"])
        np.testing.assert_allclose(mm["pose_body"], c["pose_body"])
        m = mirror_clean(c)
        np.testing.assert_allclose(m["left_body"][..., 0], -c["right_body"][..., 0])


if __name__ == "__main__":
    unittest.main()

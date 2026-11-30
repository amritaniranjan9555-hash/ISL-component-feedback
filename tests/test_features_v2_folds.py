"""Features v2 and leave-one-session-out folds."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isl.cleaning import clean_sequence, mirror_clean  # noqa: E402
from isl.features import compute_features  # noqa: E402
from isl.features_v2 import (FEATURE_NAMES_V2, MASK_NAMES_V2, N_FEATURES, N_MASKS,  # noqa: E402
                             compute_features_v2, group_slices, role_hands)
from isl.folds import build_folds, clips_with_role, fit_scaler  # noqa: E402
from helpers import drop_hand, synthetic_raw  # noqa: E402

SESS = ROOT / "reports" / "recording_sessions.csv"


def with_pose_world(raw, depth_path=None):
    """Give the synthetic body a pose_world: shoulders 0.4 m apart, wrists in front."""
    T = raw["pose"].shape[0]
    pw = np.zeros((T, 33, 3))
    pw[:, 11] = (0.2, -0.4, 0.0)
    pw[:, 12] = (-0.2, -0.4, 0.0)
    pw[:, 15] = (0.25, -0.1, -0.2)
    pw[:, 16] = (-0.25, -0.1, -0.2)
    if depth_path is not None:
        pw[:, 16, 2] = depth_path
    raw = dict(raw)
    raw["pose_world"] = pw.astype(np.float32)
    return raw


def v2(raw, dominant="right"):
    clean = clean_sequence(raw)
    return compute_features_v2(raw, clean, compute_features(clean), dominant), clean


class TestFeaturesV2(unittest.TestCase):
    def test_dimensions_and_names(self):
        F2, _ = v2(with_pose_world(synthetic_raw(T=30)))
        self.assertEqual(F2["X"].shape, (30, N_FEATURES))
        self.assertEqual(F2["M"].shape, (30, N_MASKS))
        self.assertEqual(N_FEATURES, 93)
        self.assertEqual(len(FEATURE_NAMES_V2), 93)
        self.assertEqual(MASK_NAMES_V2[2], "dominant.movement")
        self.assertEqual([s.stop - s.start for _, s in group_slices()],
                         [29, 7, 4, 6, 29, 7, 4, 6, 1])

    def test_mask_false_iff_nan(self):
        raw = with_pose_world(drop_hand(synthetic_raw(T=30), "right", slice(8, 20)))
        F2, _ = v2(raw)
        for g, sl in group_slices():
            block = F2["X"][:, sl]
            m = F2["M"][:, g]
            self.assertTrue(np.isfinite(block[m]).all(), MASK_NAMES_V2[g])
            self.assertTrue(np.isnan(block[~m]).all(), MASK_NAMES_V2[g])
        self.assertFalse(F2["M"][8:20, 0].any())          # dominant handshape missing in the gap

    def test_movement_v2_values(self):
        T = 30
        path = np.zeros((T, 2))
        path[:, 1] = -np.arange(T) * 4.0                   # 4 px / frame upwards, shoulders 80 px
        depth = -0.2 - np.arange(T) * 0.01                 # wrist moves 1 cm / frame TOWARDS the camera
        raw = with_pose_world(synthetic_raw(T=T, hand_path=path, shoulder_px=80), depth)
        F2, _ = v2(raw)
        mv = F2["groups"]["dominant.movement"]
        self.assertAlmostEqual(mv[10, 0], 0.0, places=5)                  # vx
        self.assertAlmostEqual(mv[10, 1], 4 / 80 * 15, places=3)          # vy (sw/s, up +)
        self.assertAlmostEqual(mv[10, 2], 0.01 / 0.4 * 15, places=3)      # vz towards camera +
        self.assertAlmostEqual(mv[10, 3], abs(mv[10, 1]), places=5)       # speed = 2-D speed

    def test_roles_follow_dominant_hand(self):
        raw = with_pose_world(synthetic_raw(T=20))
        Fr, _ = v2(raw, "right")
        Fl, _ = v2(raw, "left")
        np.testing.assert_array_equal(Fr["groups"]["dominant.handshape"], Fl["groups"]["nondominant.handshape"])
        self.assertEqual(role_hands("left")["dominant"], "left")
        with self.assertRaises(ValueError):
            role_hands("both")

    def test_mirrored_clean_uses_swapped_wrist(self):
        raw = with_pose_world(synthetic_raw(T=20), depth_path=np.linspace(-0.2, -0.5, 20))
        clean = clean_sequence(raw)
        feats = compute_features(clean)
        straight = compute_features_v2(raw, clean, feats, "right")["groups"]["dominant.movement"][:, 2]
        m = mirror_clean(clean)
        mirrored = compute_features_v2(raw, m, compute_features(m), "left")["groups"]["dominant.movement"][:, 2]
        np.testing.assert_allclose(straight, mirrored, atol=1e-9)


@unittest.skipUnless(SESS.exists(), "sessions not recovered")
class TestFolds(unittest.TestCase):
    def test_loso6(self):
        d = build_folds("loso6")
        self.assertEqual(d["n_clips"], 190)
        test_count = {c["file_path"]: 0 for c in d["clips"]}
        for k, f in enumerate(d["folds"]):
            tr = {c["session"] for c in clips_with_role(d, k, "train")}
            va = {c["session"] for c in clips_with_role(d, k, "val")}
            te = {c["session"] for c in clips_with_role(d, k, "test")}
            self.assertFalse(tr & va or tr & te or va & te)
            self.assertEqual(len(te), 1)
            for c in clips_with_role(d, k, "test"):
                test_count[c["file_path"]] += 1
        self.assertTrue(all(v == 1 for v in test_count.values()))

    def test_merged5_keeps_s1_s2_together(self):
        d = build_folds("merged5")
        self.assertEqual(len(d["folds"]), 5)
        for k, f in enumerate(d["folds"]):
            roles = {c["session"]: f["role"][c["file_path"]] for c in d["clips"]}
            self.assertEqual(roles["S1"], roles["S2"])

    def test_fit_scaler_uses_only_given_clips(self):
        X1 = np.full((4, 93), 1.0, np.float32)
        X2 = np.full((4, 93), 3.0, np.float32)
        M = np.ones((4, 9), bool)
        s = fit_scaler([X1, X2], [M, M], group_slices())
        self.assertTrue(np.allclose(s["mean"], 2.0))
        s1 = fit_scaler([X1], [M], group_slices())
        self.assertTrue(np.allclose(s1["mean"], 1.0))
        self.assertTrue(np.allclose(s1["std"], 1.0))      # constant -> left unscaled
        M2 = M.copy()
        M2[:, 0] = False
        X3 = X1.copy()
        X3[:, :29] = np.nan
        s3 = fit_scaler([X3, X2], [M2, M], group_slices())
        self.assertTrue(np.allclose(s3["mean"][:29], 3.0))   # masked frames ignored


if __name__ == "__main__":
    unittest.main()

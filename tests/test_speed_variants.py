"""Experiment 0 temporal variants: identity reproduces the input exactly,
interpolation is correct, durations are as specified, and invalid frames never
become valid."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isl import speed_variants as sv  # noqa: E402
from isl.cleaning import clean_sequence  # noqa: E402
from isl.features import compute_features  # noqa: E402
from isl.features_v2 import compute_features_v2  # noqa: E402
from helpers import drop_hand, synthetic_raw  # noqa: E402
from test_features_v2_folds import with_pose_world  # noqa: E402

LM = ROOT / "landmarks/Greetings/55. Thank you/MVI_0006.npz"


def moving_raw(T=40):
    path = np.zeros((T, 2))
    path[:, 1] = -np.concatenate([np.zeros(8), np.linspace(0, 60, T - 16), np.full(8, 60.0)])
    # left hand missing for 10 frames (> 5: not gap-filled by cleaning, so it stays invalid)
    return with_pose_world(drop_hand(synthetic_raw(T=T, hand_path=path), "left", slice(10, 20)),
                           depth_path=np.linspace(-0.2, -0.4, T))


class TestTimeMaps(unittest.TestCase):
    def test_uniform_durations(self):
        for f in (0.5, 0.67, 0.8, 1.25, 1.5, 2.0):
            m = sv.uniform(41, f)
            self.assertEqual((m[0], m[-1]), (0.0, 40.0))
            self.assertEqual(len(m) - 1, round(40 * f))
            self.assertTrue(np.all(np.diff(m) > 0))

    def test_from_durations_and_holds(self):
        labels = np.array(["rest"] * 4 + ["hold"] * 6 + ["move"] * 6 + ["hold"] * 4)
        m = sv.holds(labels, 2.0, 0.5)
        self.assertEqual(m[0], 0.0)
        self.assertAlmostEqual(m[-1], 19.0)
        d = np.diff(m)
        self.assertTrue(np.all(d >= 0))
        self.assertAlmostEqual(len(m) - 1, 4 + 6 * 2 + 6 * 0.5 + 3 * 2, delta=1)   # last duration ignored

    def test_smooth_random_reproducible_and_bounded(self):
        a, b = sv.smooth_random(50, 11), sv.smooth_random(50, 11)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, sv.smooth_random(50, 22)))
        self.assertAlmostEqual(len(a), 50, delta=2)
        rate = 1 / np.diff(a)
        self.assertTrue(np.all(rate > 0.69) and np.all(rate < 1.31))

    def test_pause_and_rest(self):
        p = sv.pause_at(20, 7, 5)
        self.assertEqual(len(p), 25)
        self.assertEqual(list(p[7:13]), [7.0] * 6)
        r = sv.rest_extension(20, 3)
        self.assertEqual((len(r), r[0], r[3], r[-1]), (26, 0.0, 0.0, 19.0))

    def test_local_duration_factor(self):
        np.testing.assert_allclose(sv.local_duration_factor(sv.uniform(41, 2.0))[1:-1], 2.0)
        f = sv.local_duration_factor(sv.pause_at(20, 7, 5))
        self.assertEqual(f[9], 0.0)


class TestResample(unittest.TestCase):
    def setUp(self):
        self.raw = moving_raw()
        self.clean = clean_sequence(self.raw)

    def test_identity_exact(self):
        out = sv.resample_clean(self.clean, sv.identity(self.clean["T"]))
        for k, v in self.clean.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(out[k], v, err_msg=k)
        f0 = compute_features_v2(self.raw, self.clean, compute_features(self.clean))
        f1 = compute_features_v2(self.raw, out, compute_features(out))
        np.testing.assert_array_equal(f0["X"], f1["X"])
        np.testing.assert_array_equal(f0["M"], f1["M"])

    def test_linear_interpolation_values(self):
        out = sv.resample_clean(self.clean, np.array([0.0, 20.5, 39.0]))
        exp = 0.5 * self.clean["right_body"][20] + 0.5 * self.clean["right_body"][21]
        np.testing.assert_allclose(out["right_body"][1], exp)
        self.assertEqual(out["T"], 3)
        self.assertEqual(list(out["frame_indices"]), [0, 1, 2])

    def test_invalid_never_becomes_valid(self):
        c = self.clean
        bad = np.flatnonzero(~c["left_valid"])
        self.assertTrue(len(bad))
        for f in (0.5, 0.8, 1.5, 2.0):
            src = sv.uniform(c["T"], f)
            out = sv.resample_clean(c, src)
            i0 = np.floor(src + 1e-9).astype(int)
            i1 = np.minimum(i0 + 1, c["T"] - 1)
            exact = (src - i0) < 1e-9
            allowed = np.where(exact, c["left_valid"][i0], c["left_valid"][i0] & c["left_valid"][i1])
            np.testing.assert_array_equal(out["left_valid"], allowed)
            self.assertTrue(np.isnan(out["left_body"][~out["left_valid"]]).all())
            self.assertTrue(np.isfinite(out["left_body"][out["left_valid"]]).all())

    def test_rejects_bad_maps(self):
        with self.assertRaises(ValueError):
            sv.resample_clean(self.clean, np.array([0.0, 5.0, 3.0]))
        with self.assertRaises(ValueError):
            sv.resample_clean(self.clean, np.array([0.0, 100.0]))

    def test_slowing_down_does_not_create_zero_velocity_artefacts(self):
        """Interpolated x2 gives smoothly halved speeds (nearest-frame duplication would alternate)."""
        from isl.synthetic import remap_frames, time_warp_index
        c = self.clean
        sl = slice(12, 24)
        v_orig = compute_features(c)["movement_right"][:, 6][sl].mean()
        v_int = compute_features(sv.resample_clean(c, sv.uniform(c["T"], 2.0)))["movement_right"][:, 6]
        v_dup = compute_features(remap_frames(c, time_warp_index(c["T"], 2.0)))["movement_right"][:, 6]
        mid = slice(26, 46)
        self.assertAlmostEqual(np.nanmean(v_int[mid]) / v_orig, 0.5, delta=0.1)
        self.assertLess(np.nanstd(v_int[mid]), np.nanstd(v_dup[mid]))


@unittest.skipUnless(LM.exists(), "data missing")
class TestRealClip(unittest.TestCase):
    def test_identity_reproduces_cleaned_features_of_a_real_clip(self):
        from isl.landmarks_io import load_landmarks
        from isl.pipeline import process
        from isl.synthetic import recompute
        raw = load_landmarks(LM)
        clean, _, _ = process(raw)
        out = sv.resample_clean(clean, sv.identity(clean["T"]))
        f0 = compute_features_v2(raw, clean, recompute(raw, clean)[0])
        f1 = compute_features_v2(raw, out, recompute(raw, out)[0])
        np.testing.assert_array_equal(f0["X"], f1["X"])
        np.testing.assert_array_equal(f0["M"], f1["M"])

    def test_variant_maps_from_config(self):
        import json
        from isl.landmarks_io import load_landmarks
        from isl.pipeline import process
        cfg = json.loads((ROOT / "configs" / "speed_experiment.json").read_text())["variants"]
        clean, _, segs = process(load_landmarks(LM))
        maps = sv.variant_maps(clean["T"], segs["right"]["labels"], cfg)
        self.assertIn("x1.00", maps)
        np.testing.assert_array_equal(maps["x1.00"], np.arange(clean["T"]))
        for name, m in maps.items():
            sv.resample_clean(clean, m)            # every map is valid for this clip


if __name__ == "__main__":
    unittest.main()

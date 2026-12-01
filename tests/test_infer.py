"""Phase 0: the app's inference path computes exactly what training/evaluation computed.

Uses only clips from the bundle fold's TRAINING sessions (loso6 fold 5: S2-S5),
never its validation or test session.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch
    torch.set_num_threads(4)
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

MANIFEST = ROOT / "models" / "tcn_v3_bundle" / "manifest.json"
CLIP = "preprocessed/Greetings/55. Thank you/MVI_0006.mp4"                 # session S4 (training, fold 5)
LM = ROOT / "landmarks/Greetings/55. Thank you/MVI_0006.npz"
FV2 = ROOT / "features_v2/Greetings/55. Thank you/MVI_0006.npz"
SYN = ROOT / "dl2_data/synth_v2/55. Thank you/MVI_0006.npz"


@unittest.skipUnless(HAVE_TORCH and MANIFEST.exists() and LM.exists() and FV2.exists() and SYN.exists(),
                     "torch, model bundle or data missing")
class TestTrainServeConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.landmarks_io import load_landmarks, load_npz
        from isl.model.infer import Bundle
        cls.bundle = Bundle(MANIFEST)
        cls.raw = load_landmarks(LM)
        cls.stored = load_npz(FV2)
        folds = json.loads((ROOT / "configs" / "folds_loso6.json").read_text())
        cls.role = folds["folds"][cls.bundle.manifest["fold"]]["role"][CLIP]

    def test_clip_is_from_a_training_session(self):
        self.assertEqual(self.role, "train")

    def test_features_equal_stored_features_v2(self):
        from isl.model.infer import features_from_landmarks
        f = features_from_landmarks(self.raw)
        np.testing.assert_array_equal(f["M"], self.stored["M"])
        np.testing.assert_allclose(f["X"], self.stored["X"], equal_nan=True, rtol=0, atol=1e-6)

    def test_features_equal_training_input(self):
        """The 'none' sample the model was trained on is the same input the app builds."""
        from isl.model.infer import features_from_landmarks
        from isl.synthesis_v2 import load_bundle
        samples, _ = load_bundle(SYN)
        none = next(s for s in samples if s["meta"]["tag"] == "none")
        f = features_from_landmarks(self.raw)
        np.testing.assert_allclose(f["X"], none["X"], equal_nan=True, atol=1e-5)

    def test_model_outputs_equal_evaluation_path(self):
        """infer.model_outputs == evaluation forward pass (present/collate/predict) for the same clip."""
        from isl.model import data
        from isl.model.infer import features_from_landmarks, model_outputs
        from isl.model.train import predict
        f = features_from_landmarks(self.raw)
        sign = "Thank you"
        mine = model_outputs(self.bundle, f["X"], f["M"], sign)
        item = {"X": data.normalise(f["X"], self.bundle.scaler), "M": f["M"],
                "frame_y": np.zeros((len(f["X"]), 8), np.float32), "y": np.zeros(8, np.float32),
                "w": np.zeros(8, np.float32), "severity": np.zeros(8, np.int64),
                "severity_w": np.zeros(8, np.float32), "error_type": np.full(8, -1, np.int64),
                "sign": self.bundle.sign_index(sign), "kind": "positive", "real": True, "source": CLIP}
        ref = predict(self.bundle.model, [data.present(item, item["sign"], len(self.bundle.signs))])
        np.testing.assert_allclose(mine["clip"], ref["clip"][0], atol=1e-5)
        self.assertAlmostEqual(mine["match"], float(ref["match"][0]), places=5)
        np.testing.assert_allclose(mine["frame"], ref["frame"][0], atol=1e-5)

    def test_bundle_matches_training_runs(self):
        run = json.loads((ROOT / "checkpoints/tcn_v3/loso6/fold5/seed0/run.json").read_text())
        self.assertEqual(self.bundle.signs, run["signs"])
        np.testing.assert_array_equal(self.bundle.scaler["mean"], np.asarray(run["scaler"]["mean"], np.float32))
        self.assertEqual(self.bundle.manifest["calibration_check_vs_evaluation"], "identical")
        self.assertEqual(sorted(self.bundle.two_handed), ["Alright", "How are you", "Thank you"])

    def test_hash_mismatch_is_refused(self):
        from isl.model.infer import Bundle, BundleError
        m = json.loads(MANIFEST.read_text())
        m["members"][0]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            p.write_text(json.dumps(m))
            with self.assertRaises(BundleError):
                Bundle(p)
        with self.assertRaises(BundleError):
            Bundle(Path("/nonexistent/manifest.json"))

    def test_analysis_structure(self):
        from isl.model.infer import TARGETS, analyze_landmarks
        a = analyze_landmarks(self.bundle, self.raw, "Thank you")
        self.assertEqual(list(a["targets"]), TARGETS)
        self.assertTrue(a["signing_detected"])
        self.assertTrue(a["two_handed_sign"])
        lo, hi = a["active_range_frames"]
        for t in a["targets"].values():
            self.assertTrue(lo <= t["peak_frame"] <= hi)
            if t["calibrated"]:
                self.assertIn(t["decision"], ("error", "uncertain", "ok"))
        with self.assertRaises(ValueError):
            analyze_landmarks(self.bundle, self.raw, "Goodbye")


if __name__ == "__main__":
    unittest.main()

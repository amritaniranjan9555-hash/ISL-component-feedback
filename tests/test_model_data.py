"""M5 step 5.1: fold data, leakage checks, loss weights, augmentation."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.features_v2 import group_slices  # noqa: E402
from isl.folds import fit_scaler, load_folds  # noqa: E402
from isl.synthesis_v2 import TARGETS  # noqa: E402

BUNDLES = ROOT / "dl2_data" / "synth_v2" / "manifest.json"
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(BUNDLES.exists(), "synthetic bundles not generated")
class TestFoldData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.model import data
        cls.data = data
        cls.clips = data.load_clips()
        cls.F = load_folds(ROOT / "configs" / "folds_loso6.json")
        cls.fold = data.build_fold(cls.clips, "loso6", 0)

    def test_splits_follow_source_session(self):
        f = self.F["folds"][0]
        sessions = {"train": set(f["train_sessions"]), "val": set(f["val_sessions"]),
                    "test": set(f["test_sessions"])}
        sources = {}
        for split in ("train", "val", "test"):
            self.assertTrue(self.fold[split])
            self.assertTrue({it["session"] for it in self.fold[split]} <= sessions[split], split)
            sources[split] = {it["source"] for it in self.fold[split]}
        self.assertFalse(sources["train"] & sources["val"] or sources["train"] & sources["test"]
                         or sources["val"] & sources["test"])
        n = sum(len(c["samples"]) for c in self.clips)
        self.assertEqual(sum(len(self.fold[s]) for s in ("train", "val", "test")), n)

    def test_scaler_uses_training_clips_only(self):
        role = self.F["folds"][0]["role"]
        self.assertTrue(all(role[p] == "train" for p in self.fold["scaler"]["sources"]))
        train = [c for c in self.clips if role[c["path"]] == "train"]
        none = [next(s for s in c["samples"] if s["meta"]["tag"] == "none") for c in train]
        ref = fit_scaler([s["X"] for s in none], [s["M"] for s in none], group_slices())
        np.testing.assert_array_equal(ref["mean"], self.fold["scaler"]["mean"])

    def test_stored_spreads_are_training_only(self):
        """Recompute one sign's spreads from its fold-0 TRAINING clips and compare with the file."""
        spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts" / "generate_synthetic_v2.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        from isl.dl2_data import sign_sources
        items, info = sign_sources("Thank you")
        fresh = gen.fold_spreads(items, info["primary"], self.F)
        stored = json.loads((ROOT / "dl2_data" / "synth_v2" / "spreads_loso6.json").read_text())["Thank you"]
        self.assertEqual(json.loads(json.dumps(fresh["0"])), stored["0"])
        test_paths = {p for p, r in self.F["folds"][0]["role"].items() if r != "train"}
        changed = [dict(i, usable=False) if i["file_path"] in test_paths else i for i in items]
        self.assertEqual(json.loads(json.dumps(gen.fold_spreads(changed, "right", self.F)["0"])), stored["0"])

    def test_target_weights(self):
        mv = [i for i, t in enumerate(TARGETS) if t.endswith("movement")]
        for it in self.fold["train"] + self.fold["test"]:
            self.assertTrue((it["w"][mv] == 0).all())
            for i, st in enumerate(it["status"]):
                if st in ("ambiguous", "unmeasured", "excluded"):
                    self.assertEqual(it["w"][i], 0)
                elif st == "clear":
                    self.assertEqual((it["y"][i], it["w"][i]), (1, 1))
                    self.assertGreaterEqual(it["error_type"][i], 0)
                    self.assertIn(it["severity"][i], (0, 1, 2))
                else:
                    self.assertEqual((it["y"][i], it["w"][i]), (0, 1))
                    self.assertEqual(it["error_type"][i], -1)
                    self.assertFalse(it["frame_y"][:, i].any())
            if it["kind"] == "positive":
                self.assertFalse(it["y"].any())

    def test_some_labels_excluded_as_ambiguous(self):
        st = [s for it in self.fold["train"] for s in it["status"]]
        self.assertGreater(st.count("ambiguous"), 0)
        self.assertGreater(st.count("clear"), 0)

    def test_masked_inputs_are_zero(self):
        for it in self.fold["test"][:300]:
            for g, sl in group_slices():
                self.assertTrue((it["X"][~it["M"][:, g], sl] == 0).all())
            self.assertTrue(np.isfinite(it["X"]).all())

    def test_mismatch_presentation(self):
        it = next(i for i in self.fold["train"] if i["kind"] == "single" and i["y"].any())
        other = (it["sign"] + 1) % len(self.fold["signs"])
        p = self.data.present(it, other, len(self.fold["signs"]))
        self.assertEqual(p["match"], 0)
        self.assertFalse(p["w"].any() or p["severity_w"].any() or p["frame_y"].any())
        self.assertTrue((p["error_type"] == -1).all())
        self.assertEqual(self.data.present(it, it["sign"], 9)["match"], 1)
        multi = next(i for i in self.fold["train"] if i["kind"] == "multi")
        self.assertEqual(self.data.present(multi, multi["sign"], 9)["match_w"], 0)

    def test_sampling_share_of_correct(self):
        w = self.data.sampling_weights(self.fold["train"], 0.25)
        pos = np.array([it["kind"] == "positive" for it in self.fold["train"]])
        self.assertAlmostEqual(w[pos].sum(), 0.25, places=6)

    def test_augment_keeps_labels_masks_and_velocity_units(self):
        rng = np.random.default_rng(0)
        sc = self.fold["scaler"]
        it = next(i for i in self.fold["train"] if i["kind"] == "single" and i["y"].any())
        a = self.data.augment(it, rng, sc, noise=0.0, drop_frac=0.0, speed_range=(1.2, 1.2))
        np.testing.assert_array_equal(a["y"], it["y"])
        self.assertEqual(len(a["X"]), len(a["frame_y"]))
        T, n = len(it["X"]), len(a["X"])
        idx = np.round(np.linspace(0, T - 1, n)).astype(int)
        c = self.data.MOVEMENT_COLS[3]                                  # dominant speed
        g = 2                                                           # dominant.movement mask
        ok = a["M"][:, g]
        raw_before = it["X"][idx][ok, c] * sc["std"][c] + sc["mean"][c]
        raw_after = a["X"][ok, c] * sc["std"][c] + sc["mean"][c]
        np.testing.assert_allclose(raw_after, raw_before * (T - 1) / (n - 1), rtol=1e-4, atol=1e-5)
        b = self.data.augment(it, rng, sc, drop_frac=0.5)
        for gg, sl in group_slices():
            self.assertTrue((b["X"][~b["M"][:, gg], sl] == 0).all())

    @unittest.skipUnless(HAVE_TORCH, "torch not installed in this environment")
    def test_collate(self):
        items = [self.data.present(i, i["sign"], 9) for i in self.fold["val"][:5]]
        B = self.data.collate(items)
        T = max(len(i["X"]) for i in items)
        self.assertEqual(tuple(B["X"].shape), (5, T, 93))
        self.assertEqual(tuple(B["frame_y"].shape), (5, T, 8))
        self.assertEqual(int(B["pad"][0].sum()), len(items[0]["X"]))


@unittest.skipUnless(BUNDLES.exists(), "synthetic bundles not generated")
class TestSignerShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.model import data
        cls.data = data
        cls.clips = data.load_clips()
        cls.fold = data.build_fold(cls.clips, "loso6", 1, signer_shift=True)

    def test_scale_uses_training_clips_only(self):
        sigma = self.fold["signer_sigma"]
        self.assertEqual(sigma.shape, (93,))
        self.assertTrue((sigma[self.data.MOVEMENT_COLS] == 0).all())
        self.assertGreater(sigma.max(), 0)
        np.testing.assert_array_equal(sigma, self.data.signer_shift_scale(self.fold["train"]))
        with_heldout = self.data.signer_shift_scale(self.fold["train"] + self.fold["val"] + self.fold["test"])
        self.assertFalse(np.allclose(sigma, with_heldout))     # held-out sessions WOULD change it, so none are used

    def test_shift_is_constant_over_frames_and_respects_masks(self):
        it = next(i for i in self.fold["train"] if i["real"])
        base = self.data.augment(it, np.random.default_rng(5), self.fold["scaler"], (1.0, 1.0), 0.0, 0.0)
        shifted = self.data.augment(it, np.random.default_rng(5), self.fold["scaler"], (1.0, 1.0), 0.0, 0.0,
                                    (self.fold["signer_sigma"], 1.0, 1.0))
        d = shifted["X"] - base["X"]
        from isl.features_v2 import group_slices
        for g, sl in group_slices():
            m = base["M"][:, g]
            if m.sum() >= 2:
                np.testing.assert_allclose(d[m][:, sl], np.repeat(d[m][:1, sl], m.sum(), 0), atol=1e-5)
            self.assertTrue((shifted["X"][~shifted["M"][:, g], sl] == 0).all())
        np.testing.assert_array_equal(shifted["y"], it["y"])


NATURAL = ROOT / "dl2_data" / "synth_v2_natural" / "manifest.json"


@unittest.skipUnless(BUNDLES.exists() and NATURAL.exists(), "natural-variation bundles not generated")
class TestNaturalSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from isl.model import data
        cls.data = data
        cls.clips = data.load_clips()
        cls.nat = data.load_clips(data.NATURAL_ROOT)
        cls.F = load_folds(ROOT / "configs" / "folds_loso6.json")
        cls.base = data.build_fold(cls.clips, "loso6", 2)
        cls.fold = data.build_fold(cls.clips, "loso6", 2, natural_clips=cls.nat)

    def test_only_training_clips_and_only_train_split(self):
        role = self.F["folds"][2]["role"]
        nat = [it for it in self.fold["train"] if it["kind"] == "natural"]
        self.assertEqual(len(nat), self.fold["natural_counts"]["accepted"])
        self.assertGreater(len(nat), 0)
        self.assertTrue(all(role[it["source"]] == "train" for it in nat))
        for split in ("val", "test"):
            self.assertEqual(len(self.fold[split]), len(self.base[split]))
            self.assertFalse(any(it["kind"] == "natural" for it in self.fold[split]))
        np.testing.assert_array_equal(self.fold["scaler"]["mean"], self.base["scaler"]["mean"])

    def test_natural_samples_are_correct_and_screened(self):
        import json
        from isl.synthesis_v2 import label_status
        spreads = json.loads((ROOT / "dl2_data" / "synth_v2" / "spreads_loso6.json").read_text())
        nat = [it for it in self.fold["train"] if it["kind"] == "natural"]
        mv = [i for i, t in enumerate(TARGETS) if t.endswith("movement")]
        for it in nat:
            self.assertFalse(it["y"].any())
            self.assertTrue((it["w"][mv] == 0).all())
        # recompute the screen for one clip
        c = next(c for c in self.nat if c["path"] == nat[0]["source"])
        sp = spreads[c["sign"]]["2"]
        accepted = {it["tag"] for it in nat if it["source"] == c["path"]}
        for s in c["samples"]:
            if s["meta"]["kind"] != "natural":
                continue
            eff = [v["effect"] for t, v in label_status(s["meta"], sp).items()
                   if not t.endswith("movement") and v["effect"] is not None]
            self.assertEqual(s["meta"]["tag"] in accepted, bool(eff) and max(eff) < 1.0)

    def test_sampling_counts_natural_as_correct(self):
        w = self.data.sampling_weights(self.fold["train"], 0.25)
        corr = np.array([it["kind"] in ("positive", "natural") for it in self.fold["train"]])
        self.assertAlmostEqual(w[corr].sum(), 0.25, places=6)


if __name__ == "__main__":
    unittest.main()

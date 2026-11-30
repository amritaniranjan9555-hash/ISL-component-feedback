"""M5 step 5.2: TCN shapes, masking/padding invariance, component isolation, overfit."""

import sys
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

BUNDLES = ROOT / "dl2_data" / "synth_v2" / "manifest.json"


def random_batch(B=3, T=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(B, T, 93, generator=g)
    M = torch.rand(B, T, 9, generator=g) > 0.2
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[1, 15:] = False
    from isl.features_v2 import group_slices
    for gi, sl in group_slices():
        X[..., sl] = X[..., sl] * M[..., gi:gi + 1]
    X = X * pad[..., None]
    return X, M, pad, torch.tensor([0, 3, 8])


@unittest.skipUnless(HAVE_TORCH, "torch not installed in this environment")
class TestTCN(unittest.TestCase):
    def setUp(self):
        from isl.model.tcn import FeedbackTCN, n_parameters
        torch.manual_seed(0)
        self.model = FeedbackTCN(n_signs=9).eval()
        self.n_params = n_parameters(self.model)

    def test_shapes_and_size(self):
        X, M, pad, s = random_batch()
        out = self.model(X, M, pad, s)
        self.assertEqual(tuple(out["clip"].shape), (3, 8))
        self.assertEqual(tuple(out["frame"].shape), (3, 8, 20))
        self.assertEqual(tuple(out["severity"].shape), (3, 8, 2))
        self.assertEqual(tuple(out["match"].shape), (3,))
        self.assertEqual(out["error_type"]["dominant.handshape"].shape[-1], 5)
        self.assertLess(self.n_params, 300_000)

    def test_masked_values_are_ignored(self):
        X, M, pad, s = random_batch()
        out1 = self.model(X, M, pad, s)
        X2 = X.clone()
        from isl.features_v2 import group_slices
        for gi, sl in group_slices():
            noise = torch.randn_like(X2[..., sl]) * 100
            X2[..., sl] = torch.where(M[..., gi:gi + 1], X2[..., sl], noise)
        out2 = self.model(X2, M, pad, s)
        torch.testing.assert_close(out1["clip"], out2["clip"])
        torch.testing.assert_close(out1["match"], out2["match"])

    def test_padding_does_not_change_outputs(self):
        X, M, pad, s = random_batch()
        alone = self.model(X[1:2, :15], M[1:2, :15], pad[1:2, :15], s[1:2])
        batched = self.model(X, M, pad, s)
        torch.testing.assert_close(alone["clip"][0], batched["clip"][1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(alone["match"][0], batched["match"][1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(alone["frame"][0], batched["frame"][1, :, :15], atol=1e-5, rtol=1e-5)

    def test_component_heads_only_see_their_stream(self):
        from isl.model.tcn import STREAMS
        X, M, pad, s = random_batch()
        out1 = self.model(X, M, pad, s)
        X2 = X.clone()
        X2[..., 0:29] += 3.0 * M[..., 0:1]                    # dominant handshape inputs changed
        out2 = self.model(X2, M, pad, s)
        hs = STREAMS.index(("dominant", "handshape"))
        changed = (out1["clip"] - out2["clip"]).abs().amax(0) > 1e-6
        self.assertTrue(changed[hs])
        self.assertEqual(int(changed.sum()), 1)               # no other component/hand head moved

    def test_sign_conditioning_changes_outputs(self):
        from isl.model.tcn import FeedbackTCN
        torch.manual_seed(1)
        m = FeedbackTCN(n_signs=9).eval()
        for blk in m.enc["handshape"].blocks:
            torch.nn.init.normal_(blk.film.weight, std=0.5)
        X, M, pad, _ = random_batch()
        a = m(X, M, pad, torch.tensor([0, 0, 0]))["clip"]
        b = m(X, M, pad, torch.tensor([5, 5, 5]))["clip"]
        self.assertGreater(float((a - b).abs().max()), 1e-4)


@unittest.skipUnless(HAVE_TORCH and BUNDLES.exists(), "torch or bundles missing")
class TestOverfit(unittest.TestCase):
    def test_overfits_small_batch(self):
        """Sanity check: the model + losses can fit 24 real training items."""
        from isl.model import data
        from isl.model.losses import feedback_loss
        from isl.model.tcn import FeedbackTCN
        torch.manual_seed(0)
        clips = data.load_clips()
        fold = data.build_fold(clips, "loso6", 0)
        rng = np.random.default_rng(0)
        pool = [it for it in fold["train"] if it["kind"] != "multi"]
        items = [pool[i] for i in rng.choice(len(pool), 24, replace=False)]
        pres = [data.present(it, it["sign"] if k % 3 else data.mismatch_target(it, 9, rng), 9)
                for k, it in enumerate(items)]
        batch = data.collate(pres)
        model = FeedbackTCN(n_signs=len(fold["signs"]), dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        first = None
        for step in range(300):
            out = model(batch["X"], batch["M"], batch["pad"], batch["target_sign"])
            loss, terms = feedback_loss(out, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first if first is not None else float(loss.detach())
        model.eval()
        out = model(batch["X"], batch["M"], batch["pad"], batch["target_sign"])
        used = batch["w"] > 0
        acc = ((out["clip"] > 0).float() == batch["y"])[used].float().mean()
        macc = (((out["match"] > 0).float() == batch["match"])).float().mean()
        self.assertLess(float(loss.detach()), 0.2 * first)
        self.assertGreater(float(acc), 0.95)
        self.assertGreater(float(macc), 0.95)


if __name__ == "__main__":
    unittest.main()

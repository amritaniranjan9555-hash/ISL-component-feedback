"""The training loop and the calibration never read the test split."""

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


class Untouchable(list):
    """Test items whose COUNT may be recorded but whose content must never be read."""
    def __iter__(self):
        raise AssertionError("test items were iterated")

    def __getitem__(self, k):
        raise AssertionError("a test item was read")


@unittest.skipUnless(HAVE_TORCH and BUNDLES.exists(), "torch or bundles missing")
class TestNoTestAccess(unittest.TestCase):
    def test_train_and_calibrate_do_not_touch_test(self):
        import json
        from isl.model import data
        from isl.model.evaluate import calibrate
        from isl.model.train import predict, train_run, validation_presentations
        clips = data.load_clips()
        fd = data.build_fold(clips, "loso6", 0)
        rng = np.random.default_rng(0)
        small = dict(fd)
        small["test"] = Untouchable(fd["test"])
        small["train"] = [fd["train"][i] for i in rng.choice(len(fd["train"]), 300, replace=False)]
        small["val"] = [fd["val"][i] for i in rng.choice(len(fd["val"]), 300, replace=False)]
        config = json.loads((ROOT / "configs" / "tcn_v1.json").read_text())
        model, rec = train_run(config, small, seed=0, out_dir=None, log=lambda s: None, max_epochs=1)
        self.assertEqual(rec["fold"], 0)
        vp = validation_presentations(small["val"], len(fd["signs"]))
        calibrate(small["val"], vp, predict(model, vp))      # only validation goes in


if __name__ == "__main__":
    unittest.main()

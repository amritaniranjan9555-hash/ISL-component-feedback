#!/usr/bin/env python3
"""
Choose between two configs on VALIDATION data only (run on a compute node).
Used for tcn_v1 vs tcn_v2, and for tcn_v2 vs tcn_v3 (rule committed before any
tcn_v3 result existed, 2026-11-21); "tcn_v2" below = the SECOND config given.

Pre-declared rule (committed before any tcn_v2 result existed, 2026-11-21):
  For each of the 11 folds (loso6 0-5, merged5 0-4), each config is evaluated
  as the average of its 3 seed models on the fold's validation session:
    (a) "real-correct AUROC": per assessed target, AUROC of REAL correct
        validation clips (negatives) vs clear validation errors (positives),
        averaged over the 6 assessed targets -- how well an unseen signer's
        correct signing ranks below errors (the false-alarm problem);
    (b) "validation AUROC": the training selection score (assessed targets +
        sign match).
  tcn_v2 is adopted if its fold-mean (a) is HIGHER than tcn_v1's and its
  fold-mean (b) is not lower by more than 0.005. Otherwise tcn_v1 is kept.
  The chosen config is then evaluated ONCE on the test sessions (3-seed
  average, Platt calibration fitted on validation).

    python scripts/compare_val_tcn.py --configs tcn_v1 tcn_v2
Output: reports/tcn/val_comparison.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from isl.model import data  # noqa: E402
from isl.model.evaluate import ASSESSED, auroc  # noqa: E402
from isl.model.train import load_run, predict, run_dir, val_auroc, validation_presentations  # noqa: E402
from isl.synthesis_v2 import TARGETS  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_tcn import Ensemble  # noqa: E402

FOLDS = [("loso6", k) for k in range(6)] + [("merged5", k) for k in range(5)]
MAX_DROP_B = 0.005


def real_correct_auroc(items, pred):
    n = len(items)
    real = np.array([it["real"] for it in items])
    out = {}
    for i in ASSESSED:
        pos = np.array([it["w"][i] > 0 and it["y"][i] == 1 for it in items])
        sel = real | pos
        out[TARGETS[i]] = auroc(pred["clip"][:n][sel, i], pos[sel]) if pos.any() and real.any() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs=2, default=["tcn_v1", "tcn_v2"])
    args = ap.parse_args()
    torch.set_num_threads(4)
    clips = data.load_clips()
    res = {c: [] for c in args.configs}
    for scheme, k in FOLDS:
        base = data.build_fold(clips, scheme, k)
        base["test"] = []                                      # validation only
        for name in args.configs:
            config = json.loads((ROOT / "configs" / f"{name}.json").read_text())
            fd = base
            if config.get("dtw_retime"):                       # tcn_v4: same re-timing as in training
                from isl.model.retime import retime_fold
                fd = retime_fold(dict(base))
            pres = validation_presentations(fd["val"], len(fd["signs"]))
            model = Ensemble([load_run(run_dir(config, scheme, k, s))[0] for s in (0, 1, 2)]).eval()
            pred = predict(model, pres)
            b, _ = val_auroc(pred, fd["val"], pres, targets=list(ASSESSED))   # same 6 targets for every config
            a_per = real_correct_auroc(fd["val"], pred)
            a = float(np.mean([v for v in a_per.values() if v is not None]))
            res[name].append({"scheme": scheme, "fold": k, "a_real_correct_auroc": a, "b_val_auroc": b,
                              "a_per_target": a_per})
            print(f"{name:8s} {scheme} fold {k}: (a) {a:.4f}  (b) {b:.4f}", flush=True)
    v1, v2 = args.configs
    mean = {c: {"a": float(np.mean([r["a_real_correct_auroc"] for r in res[c]])),
                "b": float(np.mean([r["b_val_auroc"] for r in res[c]]))} for c in args.configs}
    adopt = mean[v2]["a"] > mean[v1]["a"] and mean[v2]["b"] >= mean[v1]["b"] - MAX_DROP_B
    out = {"rule": __doc__.split("Pre-declared rule")[1].split("python scripts")[0].strip(),
           "means": mean, "folds_where_v2_a_higher": int(sum(r2["a_real_correct_auroc"] > r1["a_real_correct_auroc"]
                                                             for r1, r2 in zip(res[v1], res[v2]))),
           "n_folds": len(FOLDS), "chosen": v2 if adopt else v1, "per_fold": res}
    name = "val_comparison.json" if args.configs == ["tcn_v1", "tcn_v2"] else f"val_comparison_{v1}_vs_{v2}.json"
    (ROOT / "reports" / "tcn" / name).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("means", "folds_where_v2_a_higher", "n_folds", "chosen")}, indent=1))


if __name__ == "__main__":
    main()

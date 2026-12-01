#!/usr/bin/env python3
"""
Verify that every expected TCN run exists and is complete and consistent
(NumPy/JSON only). Expected: loso6 folds 0-5 and merged5 folds 0-4, seeds 0-2.

Checks per run: model.pt and run.json exist; the stored config equals
configs/<config>.json; the scaler was fitted only on clips whose role in that
fold is "train"; best epoch and history are present; the recorded fold
sessions match configs/folds_<scheme>.json. Also lists the git commits used.

    python scripts/check_tcn_runs.py --config tcn_v1
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"loso6": range(6), "merged5": range(5)}
SEEDS = (0, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tcn_v1")
    args = ap.parse_args()
    config = json.loads((ROOT / "configs" / f"{args.config}.json").read_text())
    problems, rows, commits = [], [], set()
    for scheme, folds in EXPECTED.items():
        fdef = json.loads((ROOT / "configs" / f"folds_{scheme}.json").read_text())
        for k in folds:
            role = fdef["folds"][k]["role"]
            for s in SEEDS:
                d = ROOT / "checkpoints" / args.config / scheme / f"fold{k}" / f"seed{s}"
                tag = f"{scheme}/fold{k}/seed{s}"
                if not (d / "model.pt").exists() or not (d / "run.json").exists():
                    problems.append(f"{tag}: missing model.pt or run.json")
                    continue
                rec = json.loads((d / "run.json").read_text())
                if rec["config"] != config:
                    problems.append(f"{tag}: config differs from configs/{args.config}.json")
                bad = [p for p in rec["scaler"]["sources"] if role[p] != "train"]
                if bad:
                    problems.append(f"{tag}: scaler used {len(bad)} non-training clips")
                f = fdef["folds"][k]
                if rec["sessions"] != {"train": f["train_sessions"], "val": f["val_sessions"],
                                       "test": f["test_sessions"]}:
                    problems.append(f"{tag}: sessions differ from fold definition")
                if rec.get("best_epoch", -1) < 0 or not rec.get("history"):
                    problems.append(f"{tag}: no best epoch / history")
                commits.add(rec["git_commit"])
                rows.append({"run": tag, "epochs_run": len(rec["history"]), "best_epoch": rec["best_epoch"],
                             "best_val_auroc": -rec["best_val_score"], "test": rec["sessions"]["test"],
                             "val": rec["sessions"]["val"], "n_train": rec["n_items"]["train"],
                             "git_commit": rec["git_commit"][:7]})
    out = {"config": args.config, "expected_runs": sum(len(f) for f in EXPECTED.values()) * len(SEEDS),
           "found_runs": len(rows), "problems": problems, "git_commits": sorted(commits), "runs": rows}
    (ROOT / "reports" / "tcn" / f"{args.config}_run_check.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['run']:22s} test {r['test']} val {r['val']} epochs {r['epochs_run']:2d} best {r['best_epoch']:2d} "
              f"val AUROC {r['best_val_auroc']:.4f} commit {r['git_commit']}")
    print(f"found {len(rows)}/{out['expected_runs']} runs; commits {sorted(commits)}")
    print("PROBLEMS:" if problems else "no problems found", *problems, sep="\n  ")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

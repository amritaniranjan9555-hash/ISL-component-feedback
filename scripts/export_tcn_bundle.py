#!/usr/bin/env python3
"""
Export the deployable model bundle for the prototype (Phase 0).

Chosen model (team decision 2026-11-21): tcn_v3, loso6 fold 5, average of seeds
0-2. Selection rule (no test metrics): the largest training set among loso6
folds whose six assessed targets are all calibrated.

Steps
  1. load the 3 seed runs; check that they share one scaler and one sign list;
  2. recompute the Platt calibration and thresholds on the fold's VALIDATION
     session only (test items are discarded before anything is computed);
  3. cross-check against the calibration recorded by the evaluation run
     (only its "calibration" field is read; it was itself fitted on validation);
  4. write models/<name>/manifest.json (checkpoint paths + sha256, scaler,
     signs, calibration, provenance) and a git-tracked copy in configs/bundles/.

    python scripts/export_tcn_bundle.py            (compute node; NumPy + PyTorch, no MediaPipe)
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from isl.model import data  # noqa: E402
from isl.model.evaluate import calibrate  # noqa: E402
from isl.model.infer import Ensemble, sha256  # noqa: E402
from isl.model.train import load_run, predict, run_dir, validation_presentations  # noqa: E402


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def close(a, b, tol=1e-6):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tcn_v3")
    ap.add_argument("--scheme", default="loso6")
    ap.add_argument("--fold", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--name", default="tcn_v3_bundle")
    args = ap.parse_args()
    torch.set_num_threads(4)
    config = json.loads((ROOT / "configs" / f"{args.config}.json").read_text())
    from isl.model.evaluate import assess_movement
    assess_movement(config["movement_mode"] == "v3")          # tcn_v4: movement is calibrated too
    runs = [(s, *load_run(run_dir(config, args.scheme, args.fold, s))) for s in args.seeds]
    recs = [r for _, _, r in runs]
    for r in recs[1:]:
        if r["scaler"]["mean"] != recs[0]["scaler"]["mean"] or r["scaler"]["std"] != recs[0]["scaler"]["std"]:
            raise SystemExit("seed runs do not share one scaler")
        if r["signs"] != recs[0]["signs"] or r["sessions"] != recs[0]["sessions"]:
            raise SystemExit("seed runs disagree on signs or sessions")

    # calibration from the VALIDATION session only
    clips = data.load_clips()
    fd = data.build_fold(clips, args.scheme, args.fold, config["movement_mode"],
                         dtw_retime=bool(config.get("dtw_retime")))
    fd["test"] = []                                             # never used
    if not np.allclose(fd["scaler"]["mean"], recs[0]["scaler"]["mean"]):
        raise SystemExit("fold data differ from the training data of the runs")
    model = Ensemble([m for _, m, _ in runs]).eval()
    vp = validation_presentations(fd["val"], len(fd["signs"]))
    cal = calibrate(fd["val"], vp, predict(model, vp), method="platt")
    if not all(c.get("calibrated") for c in cal["targets"].values()):
        raise SystemExit("not all assessed targets are calibrated in this fold")

    # cross-check with the evaluation run (calibration field only)
    ev = ROOT / "reports" / "tcn" / f"{args.config}_ensplatt_{args.scheme}_fold{args.fold}_seedens_test.json"
    check = "evaluation file not found"
    if ev.exists():
        stored = json.loads(ev.read_text())["calibration"]
        check = "identical" if close(stored, cal) else "DIFFERENT"
        if check == "DIFFERENT":
            raise SystemExit("recomputed calibration differs from the evaluated one")

    two_handed = sorted(s for s, v in json.loads((ROOT / "dl2_data" / "synth_v2" / "manifest.json")
                                                 .read_text())["signs"].items() if v["two_handed"])
    manifest = {
        "name": args.name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "export_git_commit": git_commit(),
        "model": args.config, "scheme": args.scheme, "fold": args.fold, "sessions": recs[0]["sessions"],
        "selection_rule": "largest training set among loso6 folds with all six assessed targets calibrated "
                          "(no test metrics used); team decision 2026-11-21",
        "members": [{"seed": s, "checkpoint": str((run_dir(config, args.scheme, args.fold, s) / "model.pt")
                                                  .relative_to(ROOT)),
                     "sha256": sha256(run_dir(config, args.scheme, args.fold, s) / "model.pt"),
                     "best_epoch": r["best_epoch"], "train_git_commit": r["git_commit"]}
                    for s, _, r in runs],
        "model_config": recs[0]["config"]["model"], "signs": recs[0]["signs"], "dominant_hand": "right",
        "two_handed_signs": two_handed, "feature_version": 2, "fps": 15.0,
        "scaler": recs[0]["scaler"] | {"sources": None},
        "calibration": cal, "calibration_source": f"validation session {recs[0]['sessions']['val']} (Platt)",
        "calibration_check_vs_evaluation": check,
        "status": "experimental",
        "evaluation": ("docs/HYBRID_DTW_TCN.md sections 5-6 (DTW re-timed tcn_v4; exploratory; synthetic errors "
                       "only; not validated on real learner errors)" if config.get("dtw_retime") else
                       "docs/TCN_EVALUATION_REPORT.md section 10 (exploratory; synthetic errors only; "
                       "not validated on real learner errors)"),
    }
    manifest["scaler"]["n_training_clips"] = len(recs[0]["scaler"]["sources"])
    out = ROOT / "models" / args.name / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if fd.get("templates"):                                   # tcn_v4: DTW re-timing templates
        tsrc = {str(k): t["source"] for k, t in fd["templates"].items()}
        if any(r.get("templates") != tsrc for r in recs):
            raise SystemExit("DTW templates differ from the ones the runs were trained with")
        tp = out.parent / "templates.npz"
        np.savez_compressed(tp, **{f"X_{k}": t["X"] for k, t in fd["templates"].items()},
                            **{f"M_{k}": t["M"] for k, t in fd["templates"].items()})
        from isl.movement_measure import active_range_from_labels
        labels = {c["path"]: next(s for s in c["samples"] if s["meta"]["tag"] == "none")["segment_labels_dominant"]
                  for c in clips}
        active = {k: active_range_from_labels(labels[src]) for k, src in tsrc.items()}
        manifest["templates"] = {"path": str(tp.relative_to(ROOT)), "sha256": sha256(tp), "sources": tsrc,
                                 "active_frames": {k: (None if v is None else [int(v[0]), int(v[1])])
                                                   for k, v in active.items()}}
        manifest["movement_mode"] = config["movement_mode"]
    out.write_text(json.dumps(manifest, indent=1))
    copy = ROOT / "configs" / "bundles" / f"{args.name}.json"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ("name", "model", "scheme", "fold", "sessions",
                                               "calibration_check_vs_evaluation")}, indent=1))
    print("members:", [(m["seed"], m["sha256"][:12]) for m in manifest["members"]])
    print("written:", out, "and", copy)


if __name__ == "__main__":
    main()

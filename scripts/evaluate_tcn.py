#!/usr/bin/env python3
"""
Evaluate trained TCN runs (CPU; run on a compute node).

  --split val   sanity check (step 5.3): threshold-free metrics on the
                validation session only. The test session is not loaded.
  --split test  final evaluation (step 5.5): calibrate on validation, then
                metrics on the test session; per-item outputs are saved for
                pooling across folds (scripts/report_tcn.py).

    python scripts/evaluate_tcn.py --config configs/tcn_v1.json --scheme loso6 --folds 0 --seeds 0 --split val

Outputs: reports/tcn/<config>_<scheme>_fold<k>_seed<s>_<split>.json (+ _items.npz for test)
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
from isl.model.evaluate import (ASSESSED, _apply, _score, auroc, calibrate, calibrated_p, calibrated_score,  # noqa: E402
                                clip_descriptor,
                                component_metrics, sigmoid, sign_difference_labels, sign_match_metrics)
from isl.model.train import load_run, predict, run_dir, validation_presentations  # noqa: E402
from isl.synthesis_v2 import TARGETS  # noqa: E402

OUT = ROOT / "reports" / "tcn"


from isl.model.infer import Ensemble  # noqa: E402  (shared with the app's inference code)


def check_scaler(fd, rec):
    same = (np.allclose(fd["scaler"]["mean"], rec["scaler"]["mean"])
            and fd["scaler"]["sources"] == rec["scaler"]["sources"])
    if not same:
        raise RuntimeError("fold data differ from the data the model was trained on")
    if rec.get("templates") is not None:              # tcn_v4: same DTW templates as in training
        tpl = {str(k): t["source"] for k, t in (fd.get("templates") or {}).items()}
        if tpl != rec["templates"]:
            raise RuntimeError("DTW templates differ from the ones the model was trained with")


def val_sanity(model, fd):
    n_signs = len(fd["signs"])
    pres = validation_presentations(fd["val"], n_signs)
    pred = predict(model, pres)
    n = len(fd["val"])
    W = np.stack([it["w"] for it in fd["val"]])
    Y = np.stack([it["y"] for it in fd["val"]])
    real = np.array([it["real"] for it in fd["val"]])
    out = {"val_sessions": fd["sessions"]["val"], "auroc": {}, "n_clear": {}}
    for i in ASSESSED:
        used = W[:, i] > 0
        out["auroc"][TARGETS[i]] = auroc(pred["clip"][:n][used, i], Y[used, i])
        out["n_clear"][TARGETS[i]] = int((used & (Y[:, i] == 1)).sum())
    my = np.array([p["match"] for p in pres]).astype(bool)
    mw = np.array([p["match_w"] for p in pres]) > 0
    out["sign_match_auroc"] = auroc(pred["match"][mw], my[mw])
    preal = np.array([p["real"] for p in pres])
    out["sign_match_auroc_real_only"] = auroc(pred["match"][mw & preal], my[mw & preal])
    # median raw probability of each assessed head on real correct validation clips
    out["median_p_real_correct"] = {TARGETS[i]: float(np.median(sigmoid(pred["clip"][:n][real, i])))
                                    for i in ASSESSED}
    return out


def test_eval(model, fd, seg_of, method="temperature"):
    n_signs = len(fd["signs"])
    vpres = validation_presentations(fd["val"], n_signs)
    cal = calibrate(fd["val"], vpres, predict(model, vpres), method)
    tpres = validation_presentations(fd["test"], n_signs)
    tpred = predict(model, tpres)
    res = {"test_sessions": fd["sessions"]["test"], "calibration": cal,
           "components": component_metrics(fd["test"], tpred, cal),
           "sign_match": sign_match_metrics(fd["test"], tpres, tpred, cal, n_signs)}
    # 9x9 confusion: each real test clip presented as every sign
    real = [it for it in fd["test"] if it["real"]]
    allp = [data.present(it, s, n_signs) for it in real for s in range(n_signs)]
    allpred = predict(model, allp)
    mp = allpred["match"].reshape(len(real), n_signs)
    C = np.zeros((n_signs, n_signs), int)
    for it, row in zip(real, mp):
        C[it["sign"], int(np.argmax(row))] += 1
    res["sign_confusion"] = {"signs": fd["signs"], "matrix": C.tolist(),
                             "accuracy": float(np.trace(C) / max(C.sum(), 1))}
    # T1b: real test clips presented as every sign -> component p vs "really differs" (training statistics)
    # descriptors on the ORIGINAL timeline (segmentation labels refer to it; tcn_v4 items are re-timed)
    train_desc = [(it["sign"], clip_descriptor(it.get("_orig", it)["X"], it.get("_orig", it)["M"],
                                               seg_of[it["source"]]))
                  for it in fd["train"] if it["real"]]
    differs, dval = sign_difference_labels(train_desc, n_signs)
    t1b_p = calibrated_score(allpred["clip"], cal).reshape(len(real), n_signs, -1)   # scores (rank-based use)
    t1b_sign = np.array([it["sign"] for it in real])
    sc, lab = [], []
    for k, a in enumerate(t1b_sign):
        for b in range(n_signs):
            for i in ASSESSED:
                if b != a and np.isfinite(dval[a, b, i]) and np.isfinite(t1b_p[k, b, i]):
                    sc.append(t1b_p[k, b, i])
                    lab.append(differs[a, b, i])
    res["t1b_component_control"] = {"auroc_differs_vs_same": auroc(sc, lab), "n_pairs": len(lab),
                                    "n_differs": int(np.sum(lab)), "rule": "mean |Cohen d| >= 1.0"}
    # per-item outputs for pooling across folds
    n = len(fd["test"])
    items = {"p": calibrated_p(tpred["clip"][:n], cal), "s": calibrated_score(tpred["clip"][:n], cal),
             "tau_hi_score": np.array([cal["targets"].get(t, {}).get("tau_hi_score", np.nan) for t in TARGETS]),
             "y": np.stack([it["y"] for it in fd["test"]]), "w": np.stack([it["w"] for it in fd["test"]]),
             "severity": np.stack([it["severity"] for it in fd["test"]]),
             "status": np.array([it["status"] for it in fd["test"]]),
             "source": np.array([it["source"] for it in fd["test"]]),
             "sign": np.array([it["sign"] for it in fd["test"]]),
             "kind": np.array([it["kind"] for it in fd["test"]]), "real": np.array([it["real"] for it in fd["test"]]),
             "tau_hi": np.array([cal["targets"].get(t, {}).get("tau_hi", np.nan) for t in TARGETS]),
             "tau_lo": np.array([cal["targets"].get(t, {}).get("tau_lo", np.nan) for t in TARGETS]),
             "match_p": _apply(tpred["match"], cal["match"]),
             "match_y": np.array([p["match"] for p in tpres]), "match_w": np.array([p["match_w"] for p in tpres]),
             "match_real": np.array([p["real"] for p in tpres]),
             "match_kind": np.array([p["kind"] for p in tpres]),
             "match_source": np.array([p["source"] for p in tpres]),
             "match_tau": np.array(cal["match"]["tau"]),
             "match_s": _score(tpred["match"], cal["match"]), "match_tau_score": np.array(cal["match"]["tau_score"]),
             "t1b_p": t1b_p, "t1b_sign": t1b_sign, "t1b_differs": differs, "t1b_d": dval,
             "t1b_source": np.array([it["source"] for it in real])}
    return res, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "tcn_v1.json"))
    ap.add_argument("--scheme", default="loso6")
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--ensemble", action="store_true", help="average the given seeds' logits into one model")
    ap.add_argument("--calibration", choices=["temperature", "platt"], default="temperature")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. _ensplatt")
    ap.add_argument("--smoke-val-as-test", action="store_true",
                    help="pipeline check only: the VALIDATION set stands in for the test set")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    from isl.model.evaluate import assess_movement
    assess_movement(config["movement_mode"] == "v3")
    torch.set_num_threads(config.get("threads", 4))
    clips = data.load_clips()
    n_folds = len(json.loads((ROOT / "configs" / f"folds_{args.scheme}.json").read_text())["folds"])
    folds = range(n_folds) if args.folds == ["all"] else [int(f) for f in args.folds]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in folds:
        fd = data.build_fold(clips, args.scheme, k, config["movement_mode"],
                             dtw_retime=bool(config.get("dtw_retime")))
        if args.split == "val":
            fd["test"] = []                                       # not even loaded into the evaluation
        if args.smoke_val_as_test:
            fd["test"] = fd["val"]
        jobs = [("ens", args.seeds)] if args.ensemble else [(s, [s]) for s in args.seeds]
        for seed, members in jobs:
            loaded = [load_run(run_dir(config, args.scheme, k, m)) for m in members]
            for _, rec in loaded:
                check_scaler(fd, rec)
            model = Ensemble([m for m, _ in loaded]).eval() if args.ensemble else loaded[0][0]
            rec = loaded[0][1]
            stem = f"{config['name']}{args.tag}_{args.scheme}_fold{k}_seed{seed}_{args.split}"
            if args.split == "val":
                res = val_sanity(model, fd)
            else:
                seg_of = {c["path"]: next(s["segment_labels_dominant"] for s in c["samples"]
                                          if s["meta"]["tag"] == "none") for c in clips}
                res, items = test_eval(model, fd, seg_of, args.calibration)
                np.savez_compressed(out_dir / f"{stem}_items.npz", **items)
            res.update({"members": list(members), "calibration_method": args.calibration,
                        "best_epoch": rec["best_epoch"], "best_val_score": rec.get("best_val_score", rec.get("best_val_loss")),
                        "git_commit": rec["git_commit"]})
            (out_dir / f"{stem}.json").write_text(json.dumps(res, indent=1))
            print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()

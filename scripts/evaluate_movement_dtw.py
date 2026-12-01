#!/usr/bin/env python3
"""
Evaluate the DTW movement scorer (isl.movement_dtw.MovementScorer) per fold.
Protocol fixed in docs/HYBRID_DTW_TCN.md section 3 BEFORE this was run:

  references, alignment scale, spreads : the fold's TRAINING clips
  threshold tau                         : <= 5% false alarms on the fold's
                                          VALIDATION real correct clips (one
                                          global tau; scores are already in
                                          units of each sign's natural spread)
  test                                  : the fold's TEST session, touched once

Test items per test clip (all from dl2_data/synth_v2):
  real correct (tag none)                         -> must NOT be flagged (G1 <= 10%)
  time-warped correct x0.75 / x1.33               -> must NOT be flagged (speed, <= 10%)
  dominant movement errors, CLEAR by the v3 label  -> should be flagged (recall sev>=2 >= 0.60)
      (clear = v3 effect vs its own source >= 2, same rule as the acceptance check)
  dominant movement errors, ambiguous             -> reported only
  dominant handshape / location / orientation     -> movement should NOT fire (counted in precision)
Precision (>= 0.80) = flagged clear movement errors / all flagged measurable items.
Not-measurable items are never flagged and are reported as a share.
CIs: bootstrap over source clips. Writes reports/movement_dtw/eval_<scheme>.json.

    python scripts/evaluate_movement_dtw.py --scheme loso6
"""

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl import movement_dtw as mv  # noqa: E402
from isl.folds import load_folds  # noqa: E402
from isl.landmarks_io import DATA_VARIANT, DL2_ROOT  # noqa: E402
from isl.synthesis_v2 import load_bundle  # noqa: E402

GATES = {"false_alarm_real": 0.10, "false_alarm_timewarp": 0.10, "recall_sev2": 0.60, "precision": 0.80}


def boot(groups, n_boot=2000, seed=0):
    """groups: list of (hits, n) per source clip -> (rate, lo, hi) or Nones."""
    g = np.array([x for x in groups if x[1] > 0], float)
    if not len(g):
        return [None, None, None]
    rng = np.random.default_rng(seed)
    b = [g[i][:, 0].sum() / g[i][:, 1].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(n_boot))]
    return [float(g[:, 0].sum() / g[:, 1].sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def auroc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    if not len(neg) or not len(pos):
        return None
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def item_class(m):
    if m["kind"] == "positive":
        return "real" if m["tag"] == "none" else "timewarp"
    if m["kind"] == "single" and m["specs"][0]["role"] == "dominant":
        return "movement" if m["specs"][0]["component"] == "movement" else "other_component"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="loso6")
    ap.add_argument("--folds", type=int, nargs="*")
    args = ap.parse_args()
    folds = load_folds(ROOT / "configs" / f"folds_{args.scheme}.json")
    clips = []
    for p in sorted(glob.glob(str(DL2_ROOT / "synth_v2" / "*" / "*.npz"))):
        S, info = load_bundle(p)
        src = next(s for s in S if s["meta"]["tag"] == "none")
        clips.append({"path": str(info["source_path"]), "sign": str(info["sign_name"]),
                      "session": str(info["session"]), "samples": S, "X": src["X"],
                      "labels": src["segment_labels_dominant"],
                      "desc": mv.reference_descriptors(src["X"], src["segment_labels_dominant"])})
    signs = sorted({c["sign"] for c in clips})
    out_dir = ROOT / "reports" / ("movement_dtw" + (f"_{DATA_VARIANT}" if DATA_VARIANT else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []            # one row per scored test item
    fold_info = []
    for f in folds["folds"]:
        if args.folds and f["fold"] not in args.folds:
            continue
        role = f["role"]
        train = [c for c in clips if role[c["path"]] == "train"]
        scale = mv.fit_align_scale([c["X"] for c in train])
        scorers, spreads = {}, {}
        for s in signs:
            tr = [c for c in train if c["sign"] == s]
            spreads[s] = mv.fit_spread([c["desc"] for c in tr])
            scorers[s] = mv.MovementScorer([(c["X"], c["labels"]) for c in tr], scale, spreads[s])
        val_scores = [scorers[c["sign"]].score(c["X"]) for c in clips if role[c["path"]] == "val"]
        tau = mv.fit_threshold(val_scores)
        fold_info.append({"fold": f["fold"], "tau": tau, "val_n": len(val_scores),
                          "val_measurable": int(sum(v is not None for v in val_scores)),
                          "refs_per_sign": {s: len(scorers[s].refs) for s in signs}})
        print(f"fold {f['fold']}: tau={tau:.3f}  val measurable {fold_info[-1]['val_measurable']}/{len(val_scores)}",
              flush=True)
        for c in clips:
            if role[c["path"]] != "test":
                continue
            sc = scorers[c["sign"]]
            for smp in c["samples"]:
                m = smp["meta"]
                cls = item_class(m)
                if cls is None:
                    continue
                label, sev = None, 0
                if cls == "movement":
                    e, _ = mv.attempt_vs_reference(smp["X"], c["X"], c["labels"], spreads[c["sign"]], scale,
                                                   ref_desc=c["desc"])
                    label = "unmeasured" if e is None else ("clear" if e >= 2.0 else "ambiguous")
                    sev = m["specs"][0]["severity"]
                score = sc.score(smp["X"])
                rows.append({"fold": f["fold"], "source": c["path"], "session": c["session"], "sign": c["sign"],
                             "tag": m["tag"], "cls": cls, "label": label, "severity": sev, "score": score,
                             "flag": bool(score is not None and score > tau)})

    def groups(pred, hit):
        g = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if pred(r):
                g[r["source"]][1] += 1
                g[r["source"]][0] += hit(r)
        return list(g.values())

    measurable = lambda r: r["score"] is not None  # noqa: E731
    res = {
        "scheme": args.scheme, "folds": fold_info, "gates": GATES,
        "n_items": len(rows),
        "false_alarm_real": boot(groups(lambda r: r["cls"] == "real" and measurable(r), lambda r: r["flag"])),
        "false_alarm_timewarp": boot(groups(lambda r: r["cls"] == "timewarp" and measurable(r), lambda r: r["flag"])),
        "recall_sev2": boot(groups(lambda r: r["cls"] == "movement" and r["label"] == "clear" and r["severity"] >= 2,
                                   lambda r: r["flag"])),
        "recall_all_clear": boot(groups(lambda r: r["cls"] == "movement" and r["label"] == "clear",
                                        lambda r: r["flag"])),
        "ambiguous_flagged": boot(groups(lambda r: r["cls"] == "movement" and r["label"] == "ambiguous",
                                         lambda r: r["flag"])),
        "other_component_flagged": boot(groups(lambda r: r["cls"] == "other_component" and measurable(r),
                                               lambda r: r["flag"])),
        "precision": boot(groups(lambda r: r["flag"] and r["label"] != "ambiguous",
                                 lambda r: r["cls"] == "movement" and r["label"] == "clear")),
        "not_measurable_share": {k: float(np.mean([r["score"] is None for r in rows if r["cls"] == k]))
                                 for k in ("real", "timewarp", "movement", "other_component")},
        "auroc_real_vs_clear": auroc([r["score"] for r in rows if r["cls"] == "real" and measurable(r)],
                                     [r["score"] for r in rows if r["cls"] == "movement" and r["label"] == "clear"
                                      and measurable(r)]),
        "per_session_false_alarm_real": {
            s: boot(groups(lambda r, s=s: r["cls"] == "real" and r["session"] == s and measurable(r),
                           lambda r: r["flag"]))[0] for s in sorted({r["session"] for r in rows})},
        "per_type_recall": {},
    }
    for t in sorted({r["tag"] for r in rows if r["cls"] == "movement"}):
        sel = [r for r in rows if r["tag"] == t and r["label"] == "clear"]
        if sel:
            res["per_type_recall"][t] = f"{sum(r['flag'] for r in sel)}/{len(sel)}"
    res["gate_pass"] = {
        "false_alarm_real": res["false_alarm_real"][0] is not None and res["false_alarm_real"][0] <= GATES["false_alarm_real"],
        "false_alarm_timewarp": res["false_alarm_timewarp"][0] is not None and res["false_alarm_timewarp"][0] <= GATES["false_alarm_timewarp"],
        "recall_sev2": res["recall_sev2"][0] is not None and res["recall_sev2"][0] >= GATES["recall_sev2"],
        "precision": res["precision"][0] is not None and res["precision"][0] >= GATES["precision"],
    }
    tag = "" if not args.folds else "_folds" + "-".join(map(str, args.folds))
    (out_dir / f"eval_{args.scheme}{tag}.json").write_text(json.dumps(res, indent=1))
    (out_dir / f"items_{args.scheme}{tag}.json").write_text(json.dumps(rows))
    print(json.dumps({k: v for k, v in res.items() if k not in ("folds",)}, indent=1))


if __name__ == "__main__":
    main()

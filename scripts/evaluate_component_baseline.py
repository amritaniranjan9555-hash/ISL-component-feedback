#!/usr/bin/env python3
"""
Evaluate the RULE-BASED baseline (isl.scoring bands; a component is flagged
as an error when its band is "outside" and its status is "assessed") on
synthetic attempts, with leave-one-session-out folds. NumPy only.

    python scripts/evaluate_component_baseline.py --synthetic dl2_data/synthetic/55_thank_you

For each held-out session s:
  * references   = usable recordings of the sign from sessions != s
  * null         = recomputed from those references only (no leakage)
  * test attempts = synthetic attempts whose SOURCE video is from session s
Scorers: "baseline" (existing isl.scoring, unchanged) and
"session_min" (EXPERIMENTAL, isl/experimental/session_scoring.py).

Outputs reports/dl2_baseline/<name>/{results.json, report.md, predictions.csv}.
Synthetic results are NOT learner accuracy.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.compare import DEFAULT_COMPARE_PARAMS, compare_hand  # noqa: E402
from isl.synthetic import COMPONENTS  # noqa: E402  (canonical order: handshape, location, movement, orientation)
from isl.dl2_data import handshape_std, sign_sources  # noqa: E402
from isl.experimental.session_scoring import median_null, session_min_null, session_min_statistic  # noqa: E402
from isl.landmarks_io import PROJECT_DIR, load_npz  # noqa: E402
from isl.metrics import component_report, error_category, flag_matrix, grouped, severity_report  # noqa: E402
from isl.pipeline import seg_from_arrays  # noqa: E402
from isl.reference_bank import DEFAULT_CRITERIA, hand_quality  # noqa: E402
from isl.scoring import band_for, score_component  # noqa: E402

SCORERS = ("baseline", "session_min")


def distances(A, segA, refs, hand, std):
    out = {c: [] for c in COMPONENTS}
    for r in refs:
        res = compare_hand(A, segA[hand], r["F"], r["seg"][hand], hand, std, DEFAULT_COMPARE_PARAMS)
        for c in COMPONENTS:
            out[c].append(res[c].distance)
    return out


def session_diagnostics(Y, P, folds):
    """Per held-out session: how often correct examples are flagged, how often
    untargeted components of single-error examples are flagged (off-target),
    and recall on the targeted component. A session whose signing style is not
    represented in the other sessions shows high flag rates everywhere."""
    Y, P, folds = np.asarray(Y, bool), np.asarray(P, bool), np.asarray(folds)
    out = {}
    for f in sorted(set(folds.tolist())):
        m = folds == f
        y, p = Y[m], P[m]
        cor = y.sum(1) == 0
        single = y.sum(1) == 1
        off = [p[i, k] for i in np.where(single)[0] for k in range(4) if not y[i, k]]
        on = [p[i, k] for i in np.where(single)[0] for k in range(4) if y[i, k]]
        out[f] = {"n": int(m.sum()),
                  "correct_any_flag_rate": float(p[cor].any(1).mean()) if cor.any() else None,
                  "off_target_flag_rate": float(np.mean(off)) if off else None,
                  "single_error_recall": float(np.mean(on)) if on else None}
    return out


def summarise(Y, P, S, score, keys, mask=None):
    Y, P, S = np.asarray(Y), np.asarray(P), np.asarray(S)
    if mask is not None:
        Y, P, S, score = Y[mask], P[mask], S[mask], np.asarray(score)[mask]
        keys = {k: np.asarray(v)[mask] for k, v in keys.items()}
    correct = Y.sum(1) == 0
    single = Y.sum(1) == 1
    multi = Y.sum(1) > 1
    return {
        "n": int(len(Y)),
        "components": component_report(Y, P),
        "flag_matrix": flag_matrix(Y, P),
        "severity": severity_report(Y, P, S, score),
        "correct_examples": {"n": int(correct.sum()),
                             "any_flag_rate": float(P[correct].any(1).mean()) if correct.any() else None,
                             "per_component_flag_rate": {c: float(P[correct, k].mean()) if correct.any() else None
                                                         for k, c in enumerate(COMPONENTS)}},
        "single_error": component_report(Y[single], P[single]) if single.any() else None,
        "multiple_errors": component_report(Y[multi], P[multi]) if multi.any() else None,
        "by_session_f1": grouped(keys["fold"], Y, P),
        "by_session_diagnostics": session_diagnostics(Y, P, keys["fold"]),
        "by_sign_f1": grouped(keys["sign"], Y, P),
    }


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    std = handshape_std()
    preds = []
    for sdir in args.synthetic:
        sdir = PROJECT_DIR / sdir if not Path(sdir).is_absolute() else Path(sdir)
        rows = [r for r in csv.DictReader(open(sdir / "manifest.csv")) if r["status"] == "ok"]
        items, roles = sign_sources(rows[0]["sign_name"])
        hand = roles["primary"]
        usable = [i for i in items if i["usable"]]
        for fold in sorted({r["source_session"] for r in rows}):
            refs = [r for r in usable if r["session"] != fold]
            sess = [r["session"] for r in refs]
            n = len(refs)
            D = {c: np.full((n, n), np.nan) for c in COMPONENTS}
            for i in range(n):
                for j in range(n):
                    if i != j:
                        res = compare_hand(refs[i]["F"], refs[i]["seg"][hand], refs[j]["F"],
                                           refs[j]["seg"][hand], hand, std, DEFAULT_COMPARE_PARAMS)
                        for c in COMPONENTS:
                            D[c][i, j] = np.nan if res[c].distance is None else res[c].distance
            nulls = {c: {"baseline": median_null(D[c]), "session_min": session_min_null(D[c], sess)}
                     for c in COMPONENTS}
            print(f"{sdir.name} fold {fold}: {n} references, "
                  f"{sum(1 for r in rows if r['source_session'] == fold)} test attempts")
            for r in rows:
                if r["source_session"] != fold:
                    continue
                A = load_npz(Path(r["file"]) if Path(r["file"]).is_absolute() else PROJECT_DIR / r["file"])
                segA = {h: seg_from_arrays(A, h) for h in ("left", "right")}
                q = hand_quality(A, hand, DEFAULT_CRITERIA)
                dist = distances(A, segA, refs, hand, std)
                rec = {"attempt_id": r["attempt_id"], "sign": r["sign_name"], "fold": fold, "kind": r["kind"],
                       "types": r["types"], "ambiguous": r["ambiguous"] == "True",
                       "label": [int(r[f"label_{c}"]) for c in COMPONENTS],
                       "severity": [int(r[f"severity_{c}"]) for c in COMPONENTS]}
                for scorer in SCORERS:
                    pred, score, status = [], [], []
                    for c in COMPONENTS:
                        null = [x for x in nulls[c][scorer] if x is not None]
                        sc = score_component(dist[c], null, quality_ok=q["usable"])
                        if scorer == "session_min" and sc["status"] != "unavailable":
                            stat = session_min_statistic(dist[c], sess)
                            band = band_for(stat, null)
                            sc.update(distance=stat, band=band,
                                      reference_percentile=float(100 * np.mean(np.asarray(null) <= stat)))
                        status.append(sc["status"])
                        pred.append(int(sc["status"] == "assessed" and sc["band"] == "outside"))
                        score.append(np.nan if sc["reference_percentile"] is None else sc["reference_percentile"])
                    rec[f"{scorer}_pred"], rec[f"{scorer}_score"], rec[f"{scorer}_status"] = pred, score, status
                preds.append(rec)

    name = Path(args.synthetic[0]).name if len(args.synthetic) == 1 else "combined"
    out = Path(args.out) if args.out else PROJECT_DIR / "reports" / "dl2_baseline" / name
    out.mkdir(parents=True, exist_ok=True)
    Y = np.array([p["label"] for p in preds])
    S = np.array([p["severity"] for p in preds])
    keys = {"fold": [p["fold"] for p in preds], "sign": [p["sign"] for p in preds]}
    unamb = np.array([not p["ambiguous"] for p in preds])
    results = {"n_attempts": len(preds), "n_unambiguous": int(unamb.sum()),
               "note": "synthetic attempts from INCLUDE references; NOT learner accuracy", "scorers": {}}
    for scorer in SCORERS:
        P = np.array([p[f"{scorer}_pred"] for p in preds])
        sc = np.array([p[f"{scorer}_score"] for p in preds], float)
        abst = np.array([[s != "assessed" for s in p[f"{scorer}_status"]] for p in preds])
        results["scorers"][scorer] = {
            "all": summarise(Y, P, S, sc, keys),
            "unambiguous_only": summarise(Y, P, S, sc, keys, unamb),
            "abstention_rate_per_component": {c: float(abst[:, k].mean()) for k, c in enumerate(COMPONENTS)}}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attempt_id", "sign", "fold", "kind", "ambiguous", "category"]
                   + [f"label_{c}" for c in COMPONENTS] + [f"severity_{c}" for c in COMPONENTS]
                   + [f"{s}_pred_{c}" for s in SCORERS for c in COMPONENTS]
                   + [f"{s}_pct_{c}" for s in SCORERS for c in COMPONENTS])
        for p in preds:
            w.writerow([p["attempt_id"], p["sign"], p["fold"], p["kind"], p["ambiguous"],
                        error_category(p["label"])] + p["label"] + p["severity"]
                       + p["baseline_pred"] + p["session_min_pred"]
                       + [round(x, 1) if np.isfinite(x) else "" for x in p["baseline_score"] + p["session_min_score"]])

    L = [f"# Rule-based component baseline on synthetic errors ({name})", "",
         f"{len(preds)} synthetic attempts ({int(unamb.sum())} unambiguous), leave-one-session-out. "
         "**Synthetic data; not learner accuracy.** A component is predicted as an error when its band is "
         "`outside` and its status is `assessed`.", ""]
    for scorer in SCORERS:
        for subset in ("unambiguous_only", "all"):
            R = results["scorers"][scorer][subset]
            L += [f"## {scorer} — {subset.replace('_', ' ')} (n={R['n']})", "",
                  "| component | precision | recall | F1 | FPR | support |", "|---|---|---|---|---|---|"]
            for c in COMPONENTS:
                m = R["components"][c]
                L.append(f"| {c} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | "
                         f"{fmt(m['false_positive_rate'])} | {m['support']} |")
            L.append(f"| macro F1 | | | {fmt(R['components']['macro_f1'])} | | |")
            ce = R["correct_examples"]
            L += ["", f"Correct examples flagged on ≥1 component: {fmt(ce['any_flag_rate'])} (n={ce['n']})", "",
                  "Flag matrix (rows: true error; cells: fraction flagged per component):", "",
                  "| true \\ flagged | n | " + " | ".join(COMPONENTS) + " | none |",
                  "|---|---|" + "---|" * (len(COMPONENTS) + 1)]
            for cat, row in R["flag_matrix"].items():
                if row["n"]:
                    L.append(f"| {cat} | {row['n']} | " + " | ".join(fmt(row[c]) for c in COMPONENTS)
                             + f" | {fmt(row['none_flagged'])} |")
            L.append("")
            L += ["Per held-out session (correct flagged on ≥1 component / off-target flag rate / "
                  "single-error recall):", ""]
            for f, d in R["by_session_diagnostics"].items():
                L.append(f"- {f} (n={d['n']}): {fmt(d['correct_any_flag_rate'])} / "
                         f"{fmt(d['off_target_flag_rate'])} / {fmt(d['single_error_recall'])}")
            L.append("")
            if subset == "unambiguous_only":
                L += ["Detection rate by severity (1 mild, 2 moderate, 3 severe):", ""]
                for c, e in R["severity"].items():
                    L.append(f"- {c}: " + ", ".join(f"{k}: {fmt(v['detection_rate'])} (n={v['n']})"
                                                    for k, v in e.items() if k.startswith("severity"))
                             + (f"; Spearman(severity, percentile) = {fmt(e.get('spearman_severity_vs_score'))}"
                                if "spearman_severity_vs_score" in e else ""))
                L.append("")
        L.append(f"Abstention rate ({scorer}): " + ", ".join(
            f"{c} {fmt(v)}" for c, v in results["scorers"][scorer]["abstention_rate_per_component"].items()))
        L.append("")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()

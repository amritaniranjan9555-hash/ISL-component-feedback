#!/usr/bin/env python3
"""
Sanity check (not an evaluation study): are DTW distances to a sign's
references smaller for other recordings of the SAME sign than for recordings
of DIFFERENT signs?

For every included reference (leave-one-out: compared with the OTHER
references) and every video of every other sign (compared with all
references), on the bank's primary hand, per component:
    median distance to the references  and  min distance to the references.
Separation is summarised as AUC = P(same-sign value < other-sign value)
(0.5 = no separation, 1.0 = perfect).

    python scripts/cross_sign_check.py --bank reference_bank/55_thank_you

Writes <bank>/dtw/cross_sign_check.csv, cross_sign_summary.json,
cross_sign_boxplot.png.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.compare import COMPONENTS, DEFAULT_COMPARE_PARAMS, UNITS, compare_hand  # noqa: E402
from isl.landmarks_io import feature_path, load_npz, project_path, read_inventory  # noqa: E402
from isl.pipeline import seg_from_arrays  # noqa: E402
from isl.reference_bank import load_bank  # noqa: E402


def auc(same, other):
    same, other = np.asarray(same), np.asarray(other)
    same, other = same[np.isfinite(same)], other[np.isfinite(other)]
    if not len(same) or not len(other):
        return None
    less = (same[:, None] < other[None, :]).mean()
    ties = (same[:, None] == other[None, :]).mean()
    return float(less + 0.5 * ties)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    args = ap.parse_args()
    bank = project_path(args.bank)
    manifest, hs_std, refs = load_bank(bank)
    hand = manifest["primary_hand"]
    params = DEFAULT_COMPARE_PARAMS
    usable = [r for r in refs if r["entry"]["primary_hand"]["usable"]]

    def score(F, seg, exclude=None):
        per = {c: [] for c in COMPONENTS}
        for r in usable:
            if r["entry"]["source_path"] == exclude:
                continue
            res = compare_hand(F, seg, r["F"], r["seg"][hand], hand, hs_std, params)
            for c in COMPONENTS:
                per[c].append(np.nan if res[c].distance is None else res[c].distance)
        out = {}
        for c in COMPONENTS:
            v = np.array(per[c])
            ok = np.isfinite(v)
            out[f"{c}_median"] = float(np.median(v[ok])) if ok.any() else np.nan
            out[f"{c}_min"] = float(v[ok].min()) if ok.any() else np.nan
            out[f"{c}_n_available"] = int(ok.sum())
        return out

    rows = []
    for r in usable:
        rows.append({"source_path": r["entry"]["source_path"], "group": "same sign (leave-one-out)",
                     "sign_folder": manifest["sign_folder"],
                     **score(r["F"], r["seg"][hand], exclude=r["entry"]["source_path"])})
    for inv in read_inventory():
        if inv["sign_folder"] == manifest["sign_folder"]:
            continue
        F = load_npz(feature_path(inv["file_path"]))
        rows.append({"source_path": inv["file_path"], "group": "other sign",
                     "sign_folder": inv["sign_folder"], **score(F, seg_from_arrays(F, hand))})

    out = bank / "dtw"
    with open(out / "cross_sign_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {"hand": hand, "n_same": sum(r["group"] != "other sign" for r in rows),
               "n_other": sum(r["group"] == "other sign" for r in rows), "components": {}}
    same = [r for r in rows if r["group"] != "other sign"]
    other = [r for r in rows if r["group"] == "other sign"]
    for c in COMPONENTS:
        e = {"unit": UNITS[c]}
        for stat in ("median", "min"):
            s = [r[f"{c}_{stat}"] for r in same]
            o = [r[f"{c}_{stat}"] for r in other]
            e[stat] = {"same_sign_median": float(np.nanmedian(s)),
                       "other_sign_median": float(np.nanmedian(o)),
                       "auc": auc(s, o),
                       "other_unavailable": int(np.sum(~np.isfinite(o)))}
        e["by_other_sign_median_of_medians"] = {
            sf: float(np.nanmedian([r[f"{c}_median"] for r in other if r["sign_folder"] == sf]))
            for sf in sorted({r["sign_folder"] for r in other}, key=lambda s: int(s.split(".")[0]))}
        summary["components"][c] = e
    (out / "cross_sign_summary.json").write_text(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    signs = [manifest["sign_folder"]] + sorted({r["sign_folder"] for r in other},
                                               key=lambda s: int(s.split(".")[0]))
    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    for ax, c in zip(axes, COMPONENTS):
        data = [[r[f"{c}_median"] for r in rows if r["sign_folder"] == s and np.isfinite(r[f"{c}_median"])]
                for s in signs]
        ax.boxplot(data, labels=[s.split(". ")[1] for s in signs])
        ax.set_title(f"{c}: median DTW distance to\n{manifest['sign_name']} references "
                     f"(AUC {summary['components'][c]['median']['auc']:.2f})", fontsize=9)
        ax.set_ylabel(UNITS[c])
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "cross_sign_boxplot.png", dpi=110)

    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

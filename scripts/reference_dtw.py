#!/usr/bin/env python3
"""
DTW distance matrices between all included references of a bank (each
reference used as query against every other), per hand and per component.

    python scripts/reference_dtw.py --bank reference_bank/55_thank_you

Writes into <bank>/dtw/:
    <hand>_<component>.csv           own-DTW distance matrix (rows = query)
    <hand>_<component>_aligned.csv   distance along the movement alignment path
    <hand>_<component>.png           heatmaps
    variability.json                 reference-to-reference distance statistics
    paths_<hand>.json                optimal alignment path of every pair/component
    alignment_<query>_vs_<ref>.png   alignment visualisations
Empty cells = distance unavailable (insufficient valid frames).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.compare import COMPONENTS, DEFAULT_COMPARE_PARAMS, UNITS, compare_hand  # noqa: E402
from isl.landmarks_io import project_path  # noqa: E402
from isl.plots import alignment_figure, heatmap, segmentation_figure  # noqa: E402
from isl.reference_bank import load_bank  # noqa: E402


def write_matrix(path, M, names):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query \\ reference"] + names)
        for n, row in zip(names, M):
            w.writerow([n] + ["" if not np.isfinite(x) else f"{x:.4f}" for x in row])


def stats(values):
    v = np.asarray([x for x in values if np.isfinite(x)])
    if not len(v):
        return None
    return {"n": int(len(v)), "min": float(v.min()), "p10": float(np.percentile(v, 10)),
            "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--window", type=float, default=DEFAULT_COMPARE_PARAMS["window"])
    args = ap.parse_args()
    bank = project_path(args.bank)
    manifest, hs_std, refs = load_bank(bank)
    out = bank / "dtw"
    out.mkdir(exist_ok=True)
    names = [Path(r["entry"]["source_path"]).stem for r in refs]
    n = len(refs)
    params = dict(DEFAULT_COMPARE_PARAMS, window=args.window)
    variability = {"params": params, "references": names, "hands": {}}

    for hand_role in ("primary", "secondary"):
        hand = manifest[f"{hand_role}_hand"]
        usable = [r["entry"]["primary_hand" if hand_role == "primary" else "secondary_hand"]["usable"]
                  for r in refs]
        own = {c: np.full((n, n), np.nan) for c in COMPONENTS}
        aligned = {c: np.full((n, n), np.nan) for c in COMPONENTS if c != "movement"}
        paths = {}
        for i in range(n):
            for j in range(n):
                if not (usable[i] and usable[j]):
                    continue
                if i == j:
                    for c in COMPONENTS:
                        own[c][i, j] = 0.0
                    continue
                res = compare_hand(refs[i]["F"], refs[i]["seg"][hand], refs[j]["F"],
                                   refs[j]["seg"][hand], hand, hs_std, params)
                paths[f"{names[i]}|{names[j]}"] = {c: (res[c].path.tolist() if res[c].path is not None
                                                       else None) for c in COMPONENTS}
                for c in COMPONENTS:
                    if res[c].distance is not None:
                        own[c][i, j] = res[c].distance
                    if c != "movement" and res[c].extra.get("aligned_to_movement") is not None:
                        aligned[c][i, j] = res[c].extra["aligned_to_movement"]

        hand_stats = {"hand": hand, "n_usable": int(sum(usable)), "components": {}}
        for c in COMPONENTS:
            write_matrix(out / f"{hand}_{c}.csv", own[c], names)
            heatmap(own[c], names, f"{manifest['sign_name']}: {c} DTW distance ({hand} hand)",
                    UNITS[c], out / f"{hand}_{c}.png")
            off = own[c][~np.eye(n, dtype=bool)]
            per_ref_median = [float(np.nanmedian(np.r_[own[c][k, np.arange(n) != k],
                                                       own[c][np.arange(n) != k, k]]))
                              if np.isfinite(own[c][k, np.arange(n) != k]).any() else None
                              for k in range(n)]
            sym = np.abs(own[c] - own[c].T)
            entry = {"unit": UNITS[c], "pairwise": stats(off),
                     "median_distance_to_other_refs": dict(zip(names, per_ref_median)),
                     "max_asymmetry": float(np.nanmax(sym)) if np.isfinite(sym).any() else None}
            if c != "movement":
                write_matrix(out / f"{hand}_{c}_aligned.csv", aligned[c], names)
                entry["aligned_to_movement_pairwise"] = stats(aligned[c][~np.eye(n, dtype=bool)])
            hand_stats["components"][c] = entry
        variability["hands"][hand_role] = hand_stats
        (out / f"paths_{hand}.json").write_text(json.dumps(paths))

        if hand_role == "primary":
            M = own["movement"]
            off = np.where(np.eye(n, dtype=bool), np.nan, M)
            examples = [np.unravel_index(np.nanargmin(off), M.shape)]
            med = np.nanmedian(off)
            examples.append(np.unravel_index(np.nanargmin(np.abs(off - med)), M.shape))
            # pair with the largest duration difference among usable refs
            lens = np.array([r["F"]["frame_count"] for r in refs], float)
            diff = np.abs(lens[:, None] - lens[None, :])
            diff[~np.isfinite(off)] = -1
            examples.append(np.unravel_index(np.argmax(diff), M.shape))
            figs = []
            for i, j in examples:
                res = compare_hand(refs[i]["F"], refs[i]["seg"][hand], refs[j]["F"],
                                   refs[j]["seg"][hand], hand, hs_std, params)
                p = out / f"alignment_{names[i]}_vs_{names[j]}.png"
                alignment_figure(refs[i]["F"], refs[i]["seg"][hand], refs[j]["F"],
                                 refs[j]["seg"][hand], hand, res["movement"], (names[i], names[j]),
                                 p, params["window"])
                figs.append(str(p.relative_to(bank)))
            variability["alignment_figures"] = figs
            segmentation_figure([(names[k], refs[k]["F"]) for k in range(min(6, n))], hand,
                                out / f"segmentation_{hand}_examples.png")

    (out / "variability.json").write_text(json.dumps(variability, indent=1))
    for role, hs in variability["hands"].items():
        print(f"\n{role} hand = {hs['hand']} ({hs['n_usable']} usable refs)")
        for c, e in hs["components"].items():
            s = e["pairwise"]
            if s:
                extra = ""
                if "aligned_to_movement_pairwise" in e and e["aligned_to_movement_pairwise"]:
                    extra = f" | along movement path median {e['aligned_to_movement_pairwise']['median']:.3f}"
                print(f"  {c:12s} n={s['n']:3d} median {s['median']:.3f}  p10 {s['p10']:.3f}  "
                      f"p90 {s['p90']:.3f} {e['unit']}  (max asym {e['max_asymmetry']:.2e}){extra}")
    print("\nFigures:", variability.get("alignment_figures"))


if __name__ == "__main__":
    main()

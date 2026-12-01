#!/usr/bin/env python3
"""
EXPERIMENT (Task 5): investigate the three baseline weaknesses and compare
candidate corrections with the UNCHANGED baseline. Nothing here changes
scoring in the feedback prototype. NumPy only (~1-2 min).

    python scripts/experiment_baseline_variants.py --sign "Thank you"

1. Valid variants flagged "outside": baseline (median over all references)
   vs session-aware scoring (isl/experimental/session_scoring.py), on
   (a) references, leave-one-out, and (b) videos of the other 8 signs.
2. Movement separates signs poorly: AUC(same sign < other sign) for the
   current movement DTW (whole active range) vs movement DTW restricted to
   the lexical core (first hold .. last hold; isl.dl2_data.core_movement_distance),
   plus the amount of wrist DEPTH motion that 2-D features cannot see.
3. close/within instability: agreement of 3-level vs 2-level bands
   (close+within merged) between the converted-original and ffmpeg paths
   (reports/feedback_validation.json), and how close the flipped values are
   to the band boundary.
Writes reports/baseline_variants.json and reports/baseline_variants.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.compare import DEFAULT_COMPARE_PARAMS, compare_hand  # noqa: E402
from isl.dl2_data import core_movement_distance, handshape_std, sign_sources  # noqa: E402
from isl.experimental.session_scoring import median_null, session_min_null, session_min_statistic  # noqa: E402
from isl.landmarks_io import PROJECT_DIR, feature_path, landmark_path, load_landmarks, load_npz, read_inventory  # noqa: E402
from isl.pipeline import seg_from_arrays  # noqa: E402
from isl.scoring import band_for, tukey_fences  # noqa: E402
from isl.synthetic import COMPONENTS  # noqa: E402


def auc(same, other):
    s = np.array([x for x in same if x is not None and np.isfinite(x)])
    o = np.array([x for x in other if x is not None and np.isfinite(x)])
    if not len(s) or not len(o):
        return None
    return float((s[:, None] < o[None, :]).mean() + 0.5 * (s[:, None] == o[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", default="Thank you")
    args = ap.parse_args()
    items, roles = sign_sources(args.sign)
    hand = roles["primary"]
    refs = [i for i in items if i["usable"]]
    sess = [r["session"] for r in refs]
    names = [r["stem"] for r in refs]
    std = handshape_std()
    n = len(refs)
    out = {"sign": args.sign, "hand": hand, "references": dict(zip(names, sess))}

    # pairwise reference distances (all components + core movement)
    D = {c: np.full((n, n), np.nan) for c in COMPONENTS + ("movement_core",)}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            res = compare_hand(refs[i]["F"], refs[i]["seg"][hand], refs[j]["F"], refs[j]["seg"][hand],
                               hand, std, DEFAULT_COMPARE_PARAMS)
            for c in COMPONENTS:
                D[c][i, j] = np.nan if res[c].distance is None else res[c].distance
            d = core_movement_distance(refs[i]["F"], refs[j]["F"], hand)
            D["movement_core"][i, j] = np.nan if d is None else d

    # other-sign videos: distances to every reference
    others = []
    for r in read_inventory():
        if r["sign_name"].lower() == args.sign.lower():
            continue
        F = load_npz(feature_path(r["file_path"]))
        seg = seg_from_arrays(F, hand)
        dist = {c: [] for c in COMPONENTS + ("movement_core",)}
        for ref in refs:
            res = compare_hand(F, seg, ref["F"], ref["seg"][hand], hand, std, DEFAULT_COMPARE_PARAMS)
            for c in COMPONENTS:
                dist[c].append(res[c].distance)
            dist["movement_core"].append(core_movement_distance(F, ref["F"], hand))
        others.append({"file_path": r["file_path"], "dist": dist})

    # ---- 1. variants: reference LOO flags and other-sign outside rates ----
    variants = {}
    for c in COMPONENTS + ("movement_core",):
        base_null = median_null(D[c])
        sess_null = session_min_null(D[c], sess)
        flagged = {"baseline": [], "session_min": []}
        for i in range(n):
            keep = [k for k in range(n) if k != i]
            sub = D[c][np.ix_(keep, keep)]
            bn = [x for x in median_null(sub) if x is not None]
            sn = [x for x in session_min_null(sub, [sess[k] for k in keep]) if x is not None]
            if base_null[i] is not None and band_for(base_null[i], bn) == "outside":
                flagged["baseline"].append(names[i])
            if sess_null[i] is not None and band_for(sess_null[i], sn) == "outside":
                flagged["session_min"].append(names[i])
        bn_all = [x for x in base_null if x is not None]
        sn_all = [x for x in sess_null if x is not None]
        o_base, o_sess = [], []
        for o in others:
            d = o["dist"][c]
            v = [x for x in d if x is not None]
            if len(v) >= 5:
                o_base.append(band_for(float(np.median(v)), bn_all) == "outside")
                st = session_min_statistic(d, sess)
                o_sess.append(st is not None and band_for(st, sn_all) == "outside")
        variants[c] = {"references_flagged": flagged,
                       "other_sign_outside_rate": {"baseline": float(np.mean(o_base)) if o_base else None,
                                                   "session_min": float(np.mean(o_sess)) if o_sess else None},
                       "n_other": len(o_base)}
    out["variants"] = variants

    # ---- 2. movement separation (AUC) ----
    sep = {}
    for c in ("movement", "movement_core") + tuple(x for x in COMPONENTS if x != "movement"):
        same_med, same_min = [], []
        for i in range(n):
            v = [D[c][i, j] for j in range(n) if j != i and sess[j] != sess[i] and np.isfinite(D[c][i, j])]
            if v:
                same_med.append(float(np.median(v)))
                same_min.append(session_min_statistic([D[c][i, j] if j != i else None for j in range(n)],
                                                      sess, exclude_session=sess[i]))
        oth_med = [float(np.median([x for x in o["dist"][c] if x is not None]))
                   for o in others if sum(x is not None for x in o["dist"][c]) >= 5]
        oth_min = [session_min_statistic(o["dist"][c], sess) for o in others]
        sep[c] = {"auc_median": auc(same_med, oth_med), "auc_session_min": auc(same_min, oth_min)}
    # depth motion of the primary wrist (pose world z; metres -> shoulder widths)
    depth = []
    for r in refs:
        raw = load_landmarks(landmark_path(r["file_path"]))
        pw = raw["pose_world"]
        wr = 16 if hand == "right" else 15
        sw = np.nanmedian(np.linalg.norm(pw[:, 11] - pw[:, 12], axis=1))
        z = -(pw[:, wr, 2] - (pw[:, 11, 2] + pw[:, 12, 2]) / 2) / sw
        xy = r["F"][f"movement_{hand}"][:, :2]
        from isl.dl2_data import core_mask
        m = core_mask(r["F"], hand) & np.isfinite(xy).all(1) & np.isfinite(z)
        if m.sum() >= 3:
            depth.append({"ref": r["stem"], "core_depth_range_sw": float(np.ptp(z[m])),
                          "core_xy_extent_sw": float(np.linalg.norm(np.ptp(xy[m], axis=0)))})
    out["movement"] = {"separation": sep, "depth_vs_image_plane": depth,
                       "median_core_depth_range_sw": float(np.median([d["core_depth_range_sw"] for d in depth])),
                       "median_core_xy_extent_sw": float(np.median([d["core_xy_extent_sw"] for d in depth]))}

    # ---- 3. close/within stability ----
    val = json.loads((PROJECT_DIR / "reports" / "feedback_validation.json").read_text())
    agree3 = agree2 = total = 0
    flips = []
    for stem, rows in val["converted_vs_preprocessed"].items():
        for k, r in rows.items():
            (s1, b1, d1), (s2, b2, d2) = r["converted"], r["preprocessed"]
            if s1 != "assessed" or s2 != "assessed":
                continue
            total += 1
            agree3 += b1 == b2
            agree2 += (b1 == "outside") == (b2 == "outside")
            if b1 != b2:
                flips.append({"case": f"{stem} {k}", "converted": d1, "preprocessed": d2})
    # distance of flipped values from the 'typical' boundary, in IQR units (primary hand nulls)
    var = json.loads((PROJECT_DIR / "reference_bank" / "55_thank_you" / "dtw" / "variability.json").read_text())
    for f in flips:
        hand_k, comp = f["case"].split()[1].split("/")
        role = "primary" if hand_k == roles["primary"] else "secondary"
        null = [x for x in var["hands"][role]["components"][comp]["median_distance_to_other_refs"].values()
                if x is not None]
        q1, q3 = np.percentile(null, [25, 75])
        f["distance_from_typical_iqr"] = [round(abs(x - np.median(null)) / (q3 - q1), 2)
                                          for x in (f["converted"], f["preprocessed"])]
    out["close_within"] = {"assessed_hand_components": total, "agreement_3_bands": agree3,
                           "agreement_2_bands": agree2, "flips": flips}

    (PROJECT_DIR / "reports" / "baseline_variants.json").write_text(json.dumps(out, indent=1))
    L = [f"# Baseline weaknesses — experiments ({args.sign}, {hand} hand)", "",
         "EXPERIMENTAL. The feedback prototype's scoring is unchanged.", "",
         "## 1. Valid variants (reference leave-one-out flags; other-sign outside rate)", "",
         "| component | refs flagged: baseline | refs flagged: session_min | other signs outside: baseline | session_min |",
         "|---|---|---|---|---|"]
    for c, v in variants.items():
        L.append(f"| {c} | {len(v['references_flagged']['baseline'])} ({', '.join(v['references_flagged']['baseline'])}) | "
                 f"{len(v['references_flagged']['session_min'])} ({', '.join(v['references_flagged']['session_min'])}) | "
                 f"{v['other_sign_outside_rate']['baseline']:.2f} | {v['other_sign_outside_rate']['session_min']:.2f} |")
    L += ["", "## 2. Same-sign vs other-sign separation (AUC; cross-session references only)", "",
          "| measure | AUC (median to refs) | AUC (session-min) |", "|---|---|---|"]
    for c, v in sep.items():
        L.append(f"| {c} | {v['auc_median']:.3f} | {v['auc_session_min']:.3f} |")
    L += ["", f"Wrist depth range inside the lexical core: median {out['movement']['median_core_depth_range_sw']:.2f} "
          f"shoulder widths vs image-plane extent {out['movement']['median_core_xy_extent_sw']:.2f} sw "
          "(depth is not part of the current movement features).", "",
          "## 3. close/within stability (converted original vs ffmpeg path, assessed hand-components)", "",
          f"- 3 bands agree: {agree3}/{total}; 2 bands (close+within merged vs outside) agree: {agree2}/{total}"]
    for f in flips:
        L.append(f"- flip {f['case']}: {f['converted']:.3f} vs {f['preprocessed']:.3f}; distance from the "
                 f"'typical' boundary = {f['distance_from_typical_iqr']} IQR")
    (PROJECT_DIR / "reports" / "baseline_variants.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

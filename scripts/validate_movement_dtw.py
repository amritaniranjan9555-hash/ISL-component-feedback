#!/usr/bin/env python3
"""
Acceptance check for movement measure v3 (isl/movement_dtw.py), same
pre-declared criteria as v2 (docs/TCN_DESIGN.md section 5):
  C1  >= 95% of correct TIME-WARPED samples have effect < 2
  C2  >= 80% of amplitude x0.2 and x2.2 samples (s3) have effect >= 2
Each sample is judged ONCE, against its own source clip, with the alignment
scale and spreads fitted on the training clips of the fold in which the source
is a TEST clip. Not-measurable samples: excluded from C1, counted as NOT clear
in C2 (conservative), and only clips whose source is measurable enter either.
The share of measurable clips is reported. Writes
reports/movement_dtw_v3_<scheme>.json.

    python scripts/validate_movement_dtw.py [--scheme loso6]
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
sys.path.insert(0, str(ROOT / "scripts"))
from isl import movement_dtw as mv  # noqa: E402
from isl.folds import load_folds  # noqa: E402
from isl.landmarks_io import DATA_VARIANT, DL2_ROOT  # noqa: E402
from isl.synthesis_v2 import load_bundle  # noqa: E402
from validate_movement_measure import C1_MIN, C2_MIN, RATIO, cluster_ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="loso6")
    args = ap.parse_args()
    folds = load_folds(ROOT / "configs" / f"folds_{args.scheme}.json")
    clips = []
    for p in sorted(glob.glob(str(DL2_ROOT / "synth_v2" / "*" / "*.npz"))):
        S, info = load_bundle(p)
        src = next(s for s in S if s["meta"]["tag"] == "none")
        clips.append({"path": str(info["source_path"]), "sign": str(info["sign_name"]), "samples": S,
                      "X": src["X"], "labels": src["segment_labels_dominant"],
                      "desc": mv.reference_descriptors(src["X"], src["segment_labels_dominant"])})
    fit = {}
    for f in folds["folds"]:
        train = [c for c in clips if f["role"][c["path"]] == "train"]
        scale = mv.fit_align_scale([c["X"] for c in train])
        for sign in {c["sign"] for c in clips}:
            fit[(f["fold"], sign)] = (scale, mv.fit_spread([c["desc"] for c in train if c["sign"] == sign]))
    test_fold = {c["path"]: next(f["fold"] for f in folds["folds"] if f["role"][c["path"]] == "test")
                 for c in clips}

    per_type = collections.defaultdict(lambda: {"clear": 0, "n": 0, "unmeasured": 0})
    c1_groups, c2_groups, parts_c1 = [], [], collections.defaultdict(list)
    per_sign = collections.defaultdict(lambda: {"c1": [], "c2": [], "measurable": 0, "clips": 0})
    for c in clips:
        scale, spread = fit[(test_fold[c["path"]], c["sign"])]
        per_sign[c["sign"]]["clips"] += 1
        if c["desc"] is None or spread is None:
            continue
        per_sign[c["sign"]]["measurable"] += 1
        g1, g2 = [0, 0], [0, 0]
        for s in c["samples"]:
            m = s["meta"]
            if m["tag"] == "none":
                continue
            if m["kind"] == "positive":
                key = ("positive", m["tag"])
            elif m["kind"] == "single" and m["specs"][0]["component"] == "movement":
                sp0 = m["specs"][0]
                key = ("dominant.movement", f"{sp0['type']}.s{sp0['severity']}")
            else:
                continue
            eff, parts = mv.attempt_vs_reference(s["X"], c["X"], c["labels"], spread, scale, ref_desc=c["desc"])
            per_type[key]["n"] += 1
            if eff is None:
                per_type[key]["unmeasured"] += 1
            elif eff >= RATIO:
                per_type[key]["clear"] += 1
            if key[0] == "positive" and eff is not None:
                g1[0] += eff < RATIO
                g1[1] += 1
                for k, v in parts.items():
                    parts_c1[k].append(v)
            if key[0] == "dominant.movement" and key[1] in ("amplitude_small.s3", "amplitude_large.s3"):
                g2[0] += eff is not None and eff >= RATIO
                g2[1] += 1
        c1_groups.append(tuple(g1))
        c2_groups.append(tuple(g2))
        per_sign[c["sign"]]["c1"].append(tuple(g1))
        per_sign[c["sign"]]["c2"].append(tuple(g2))

    c1, c2 = cluster_ci(c1_groups), cluster_ci(c2_groups)
    n_meas = sum(v["measurable"] for v in per_sign.values())
    result = {
        "measure": "movement_dtw_v3", "scheme": args.scheme, "ratio": RATIO, "source_clips": len(clips),
        "measurable_source_clips": n_meas,
        "min_ref_frames": mv.MIN_REF_FRAMES, "min_att_frames": mv.MIN_ATT_FRAMES,
        "C1_timewarp_below_2": {"rate": c1[0], "ci95": [c1[1], c1[2]], "n": int(sum(g[1] for g in c1_groups)),
                                "required": C1_MIN, "pass": c1[0] is not None and c1[0] >= C1_MIN},
        "C2_amplitude_s3_clear": {"rate": c2[0], "ci95": [c2[1], c2[2]], "n": int(sum(g[1] for g in c2_groups)),
                                  "required": C2_MIN, "pass": c2[0] is not None and c2[0] >= C2_MIN},
        "C1_per_descriptor_share_below_2": {k: float(np.mean(np.array(v) < RATIO)) for k, v in parts_c1.items()},
        "per_sign": {s: {"measurable": f"{v['measurable']}/{v['clips']}", "C1": cluster_ci(v["c1"])[0],
                         "C2": cluster_ci(v["c2"])[0]} for s, v in sorted(per_sign.items())},
        "per_type": {f"{k[0]} | {k[1]}": v for k, v in sorted(per_type.items())},
    }
    result["accepted"] = result["C1_timewarp_below_2"]["pass"] and result["C2_amplitude_s3_clear"]["pass"]
    out = ROOT / "reports" / f"movement_dtw_v3_{args.scheme}{'_' + DATA_VARIANT if DATA_VARIANT else ''}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("measurable_source_clips", "C1_timewarp_below_2",
                                             "C2_amplitude_s3_clear", "C1_per_descriptor_share_below_2",
                                             "accepted")}, indent=1))
    print(json.dumps(result["per_sign"], indent=1))
    for k, v in result["per_type"].items():
        print(f"{k:45s} clear {v['clear']:4d}/{v['n']:4d}  unmeasured {v['unmeasured']}")


if __name__ == "__main__":
    main()

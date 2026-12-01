#!/usr/bin/env python3
"""
Acceptance check for the movement effect measure v2 (isl/movement_measure.py).
NumPy only; reads dl2_data/synth_v2 bundles.

Pre-declared criteria (docs/TCN_DESIGN.md section 5, approved 2026-11-20):
  C1  >= 95% of correct TIME-WARPED samples have effect < 2
  C2  >= 80% of amplitude x0.2 and x2.2 samples (amplitude_small s3,
      amplitude_large s3) have effect >= 2
Each sample is judged ONCE, with spreads fitted on the training clips of the
fold in which its source clip is a TEST clip. Unmeasurable samples are
excluded from C1 (they cannot raise an alarm) and counted as NOT clear in C2
(conservative). Both rates are reported with 95% bootstrap CIs over source
clips. Writes reports/movement_measure_v2.json and .md.

    python scripts/validate_movement_measure.py [--scheme loso6]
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
from isl.folds import load_folds  # noqa: E402
from isl.movement_measure import DESCRIPTORS, movement_descriptors, movement_effect, movement_spread  # noqa: E402
from isl.synthesis_v2 import load_bundle  # noqa: E402

C1_MIN, C2_MIN, RATIO = 0.95, 0.80, 2.0


def cluster_ci(groups, n_boot=2000, seed=0):
    """groups: list of (successes, n) per source clip -> (rate, lo, hi)."""
    g = np.array([x for x in groups if x[1] > 0], float)
    if not len(g):
        return None, None, None
    rate = g[:, 0].sum() / g[:, 1].sum()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        b = g[rng.integers(0, len(g), len(g))]
        boots.append(b[:, 0].sum() / b[:, 1].sum())
    return float(rate), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="loso6")
    args = ap.parse_args()
    folds = load_folds(ROOT / "configs" / f"folds_{args.scheme}.json")
    clips = []
    for p in sorted(glob.glob(str(ROOT / "dl2_data" / "synth_v2" / "*" / "*.npz"))):
        S, info = load_bundle(p)
        src = next(s for s in S if s["meta"]["tag"] == "none")
        clips.append({"path": str(info["source_path"]), "sign": str(info["sign_name"]),
                      "session": str(info["session"]), "samples": S,
                      "src_desc": movement_descriptors(src["X"], src["segment_labels_dominant"])})
    # spreads per fold and sign: training clips only
    spreads = {}
    for f in folds["folds"]:
        for sign in {c["sign"] for c in clips}:
            train = [c["src_desc"] for c in clips if c["sign"] == sign and f["role"][c["path"]] == "train"]
            spreads[(f["fold"], sign)] = movement_spread(train)
    test_fold = {c["path"]: next(f["fold"] for f in folds["folds"] if f["role"][c["path"]] == "test")
                 for c in clips}

    per_type = collections.defaultdict(lambda: {"clear": 0, "n": 0, "unmeasured": 0})
    c1_groups, c2_groups, parts_c1 = [], [], collections.defaultdict(list)
    per_sign_c1 = collections.defaultdict(list)
    per_sign_c2 = collections.defaultdict(list)
    for c in clips:
        sp = spreads[(test_fold[c["path"]], c["sign"])]
        g1, g2 = [0, 0], [0, 0]
        for s in c["samples"]:
            m = s["meta"]
            if m["kind"] == "positive" and m["tag"] == "none":
                continue
            eff, parts = movement_effect(c["src_desc"], movement_descriptors(s["X"], s["segment_labels_dominant"]), sp)
            if m["kind"] == "positive":
                key = ("positive", m["tag"])
                if eff is not None:
                    g1[0] += eff < RATIO
                    g1[1] += 1
                    for k, v in parts.items():
                        parts_c1[k].append(v)
            elif m["kind"] == "single":
                sp0 = m["specs"][0]
                key = (f"{sp0['role']}.{sp0['component']}", f"{sp0['type']}.s{sp0['severity']}")
                if sp0["role"] == "dominant" and sp0["type"].startswith("amplitude") and sp0["severity"] == 3:
                    g2[0] += eff is not None and eff >= RATIO
                    g2[1] += 1
            else:
                continue
            per_type[key]["n"] += 1
            if eff is None:
                per_type[key]["unmeasured"] += 1
            elif eff >= RATIO:
                per_type[key]["clear"] += 1
        c1_groups.append(tuple(g1))
        c2_groups.append(tuple(g2))
        per_sign_c1[c["sign"]].append(tuple(g1))
        per_sign_c2[c["sign"]].append(tuple(g2))

    c1 = cluster_ci(c1_groups)
    c2 = cluster_ci(c2_groups)
    result = {
        "scheme": args.scheme, "ratio": RATIO, "source_clips": len(clips),
        "C1_timewarp_below_2": {"rate": c1[0], "ci95": [c1[1], c1[2]], "n": int(sum(g[1] for g in c1_groups)),
                                "required": C1_MIN, "pass": c1[0] is not None and c1[0] >= C1_MIN},
        "C2_amplitude_s3_clear": {"rate": c2[0], "ci95": [c2[1], c2[2]], "n": int(sum(g[1] for g in c2_groups)),
                                  "required": C2_MIN, "pass": c2[0] is not None and c2[0] >= C2_MIN},
        "C1_per_descriptor_share_below_2": {k: float(np.mean(np.array(v) < RATIO)) for k, v in parts_c1.items()},
        "per_sign": {s: {"C1": cluster_ci(per_sign_c1[s])[0], "C2": cluster_ci(per_sign_c2[s])[0]}
                     for s in sorted(per_sign_c1)},
        "per_type": {f"{k[0]} | {k[1]}": v for k, v in sorted(per_type.items())},
    }
    result["accepted"] = result["C1_timewarp_below_2"]["pass"] and result["C2_amplitude_s3_clear"]["pass"]
    out = ROOT / "reports" / f"movement_measure_v2_{args.scheme}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("C1_timewarp_below_2", "C2_amplitude_s3_clear",
                                             "C1_per_descriptor_share_below_2", "accepted")}, indent=1))
    print(json.dumps(result["per_sign"], indent=1))
    for k, v in result["per_type"].items():
        print(f"{k:55s} clear {v['clear']:4d}/{v['n']:4d}  unmeasured {v['unmeasured']}")


if __name__ == "__main__":
    main()

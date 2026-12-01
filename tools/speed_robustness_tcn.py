#!/usr/bin/env python3
"""
Speed robustness of the TCN from EXISTING evaluation outputs (no model is run):
false-alarm rates on real correct clips vs their x0.75 / x1.33 time-warped
copies, per config. Tags are recovered by rebuilding each fold's item list
(same order as in evaluate_tcn.py; sources are checked item by item).

    python tools/speed_robustness_tcn.py --configs tcn_v3 tcn_v4 --scheme loso6
Writes reports/tcn/speed_robustness_<scheme>.json
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.model import data  # noqa: E402
from isl.synthesis_v2 import TARGETS  # noqa: E402

TAGS = ("none", "timewarp0.75", "timewarp1.33")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["tcn_v3", "tcn_v4"])
    ap.add_argument("--scheme", default="loso6")
    ap.add_argument("--tag", default="_ensplatt")
    args = ap.parse_args()
    clips = data.load_clips()
    tags_by_fold = {}
    out = {"scheme": args.scheme, "configs": {}}
    for cfg in args.configs:
        files = sorted(glob.glob(str(ROOT / "reports" / "tcn" / f"{cfg}{args.tag}_{args.scheme}_fold*_seedens_test_items.npz")))
        if not files:
            print(f"no evaluation files for {cfg}")
            continue
        counts = {t: {"any": [0, 0], **{TARGETS[i]: [0, 0] for i in range(len(TARGETS))}} for t in TAGS}
        for f in files:
            k = int(re.search(r"fold(\d+)_", f).group(1))
            if k not in tags_by_fold:
                fd = data.build_fold(clips, args.scheme, k)
                tags_by_fold[k] = ([it["tag"] for it in fd["test"]], [it["source"] for it in fd["test"]])
            tags, sources = tags_by_fold[k]
            z = np.load(f)
            if list(z["source"]) != sources:
                raise SystemExit(f"item order differs for {f}")
            s, tau, W = z["s"], z["tau_hi_score"], z["w"]
            assessed = [i for i in range(len(TARGETS)) if np.isfinite(tau[i]) and (W[:, i] > 0).any()]
            for n, t in enumerate(tags):
                if t not in counts:
                    continue
                flags = []
                for i in assessed:
                    if W[n, i] > 0:
                        fl = bool(s[n, i] >= tau[i])
                        counts[t][TARGETS[i]][0] += fl
                        counts[t][TARGETS[i]][1] += 1
                        flags.append(fl)
                counts[t]["any"][0] += any(flags)
                counts[t]["any"][1] += 1
        out["configs"][cfg] = {t: {k: (round(v[0] / v[1], 4) if v[1] else None, v[1]) for k, v in c.items()}
                               for t, c in counts.items()}
        print(cfg)
        for t in TAGS:
            print(f"  {t:13s} " + "  ".join(f"{k}={v[0]}" for k, v in out["configs"][cfg][t].items()
                                             if v[0] is not None))
    (ROOT / "reports" / "tcn" / f"speed_robustness_{args.scheme}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Reference values + validation for the hand-height check (isl/hand_height.py).

  * reference: per sign and hand, the HIGHEST peak over all dataset recordings
    of that sign (all six sessions = all reference signers we have);
  * validation: leave-one-session-out false-flag rate on correct dataset
    signing for several margins (each clip against the other sessions only).
    The margin is chosen by this rate (<= ~2.5%), not on learner tests.

    python scripts/build_hand_height_reference.py     (isl_dl env, login node is fine)
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.hand_height import hand_peaks  # noqa: E402

MARGIN = 0.10
OUT = ROOT / "configs" / "hand_height_reference.json"


def main():
    sessions = {r["file_path"]: r["session_id"] for r in csv.DictReader(open(ROOT / "reports" / "recording_sessions.csv"))}
    rows = []
    for fp, s in sessions.items():
        lm = ROOT / Path(fp.replace("preprocessed/", "landmarks/", 1)).with_suffix(".npz")
        if not lm.exists():
            continue
        z = dict(np.load(lm, allow_pickle=False))
        sign = str(z["sign_name"]) if "sign_name" in z else lm.parent.name.split(". ", 1)[-1]
        rows.append({"sign": sign, "session": s, "file": str(lm.relative_to(ROOT)), "peaks": hand_peaks(z)})
    signs = {}
    for r in rows:
        for hand, p in r["peaks"].items():
            if p is None:
                continue
            e = signs.setdefault(r["sign"], {}).setdefault(hand, {"highest": p, "n": 0})
            e["highest"] = min(e["highest"], p)
            e["n"] += 1
    validation = {}
    for margin in (0.05, 0.10, 0.15):
        flags = n = 0
        for r in rows:
            for hand, p in r["peaks"].items():
                others = [q["peaks"][hand] for q in rows if q["sign"] == r["sign"] and q["session"] != r["session"]
                          and q["peaks"][hand] is not None]
                if p is None or not others:
                    continue
                n += 1
                flags += p < min(others) - margin
        validation[f"{margin:.2f}"] = {"false_flags": int(flags), "n_hand_clips": n, "rate": round(flags / n, 4)}
    out = {"margin": MARGIN,
           "measure": "5th percentile of middle-knuckle height, shoulder widths from the shoulder midpoint (negative = above)",
           "validation": {"method": "leave-one-session-out on correct dataset signing (each clip vs other sessions)",
                          "by_margin": validation,
                          "learner_tests": "one real learner test with raised hands (Thank you, 2026-11-29) is the only "
                                           "known positive; detection rate on real errors is not measured"},
           "signs": {s: {h: {"highest": round(e["highest"], 3), "n": e["n"]} for h, e in d.items()}
                     for s, d in sorted(signs.items())}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["validation"], indent=1))
    print("signs:", list(out["signs"]))


if __name__ == "__main__":
    main()

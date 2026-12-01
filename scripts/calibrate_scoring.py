#!/usr/bin/env python3
"""
PROVISIONAL, dataset-internal check of the scoring bands (isl/scoring.py).
No DTW is recomputed: it reuses
    <bank>/dtw/variability.json      reference leave-one-out medians {D_r}
    <bank>/dtw/cross_sign_check.csv  other-sign videos' median distance to the refs
and reports, per component (primary hand):
  * references: band of each D_r when the cut-offs are computed from the
    OTHER references only (leave-one-out) -> how often a correct recording
    would be called "outside"
  * other signs: band distribution of the 169 videos of different signs
    -> how often a clearly different sign is called "outside"
These are NOT learner accuracy figures (no learner data; references and
other-sign videos come from the same signers/sessions).

    python scripts/calibrate_scoring.py --bank reference_bank/55_thank_you
Writes <bank>/scoring_calibration.json.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.compare import COMPONENTS  # noqa: E402
from isl.landmarks_io import project_path  # noqa: E402
from isl.scoring import BANDS, band_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    args = ap.parse_args()
    bank = project_path(args.bank)
    var = json.loads((bank / "dtw" / "variability.json").read_text())
    rows = list(csv.DictReader(open(bank / "dtw" / "cross_sign_check.csv")))
    other = [r for r in rows if r["group"] == "other sign"]
    out = {"note": __doc__.split("\n")[1].strip(), "components": {}}
    for c in COMPONENTS:
        null = var["hands"]["primary"]["components"][c]["median_distance_to_other_refs"]
        names = [k for k, v in null.items() if v is not None]
        vals = np.array([null[k] for k in names])
        loo = Counter()
        for i in range(len(vals)):
            loo[band_for(vals[i], np.delete(vals, i))] += 1
        oth = Counter()
        n_na = 0
        for r in other:
            v = float(r[f"{c}_median"]) if r[f"{c}_median"] not in ("", "nan") else np.nan
            if not np.isfinite(v):
                n_na += 1
                continue
            oth[band_for(v, vals)] += 1
        n_o = sum(oth.values())
        out["components"][c] = {
            "references_loo": {b: loo[b] for b in BANDS}, "n_references": len(vals),
            "other_signs": {b: oth[b] for b in BANDS}, "n_other_signs": n_o,
            "other_signs_unavailable": n_na,
            "reference_outside_rate": loo["outside"] / len(vals),
            "other_sign_outside_rate": oth["outside"] / n_o if n_o else None,
            "other_sign_close_rate": oth["close"] / n_o if n_o else None}
    (bank / "scoring_calibration.json").write_text(json.dumps(out, indent=1))
    print(f"{'component':12s} refs(LOO) close/within/outside   other signs close/within/outside  (n)")
    for c, e in out["components"].items():
        r, o = e["references_loo"], e["other_signs"]
        print(f"{c:12s} {r['close']:3d}/{r['within']:3d}/{r['outside']:3d} of {e['n_references']:2d}"
              f"            {o['close']:3d}/{o['within']:3d}/{o['outside']:3d}  ({e['n_other_signs']})")


if __name__ == "__main__":
    main()

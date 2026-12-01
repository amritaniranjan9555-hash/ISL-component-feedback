#!/usr/bin/env python3
"""
Build DTW-aligned (attempt, reference) feature pairs for DL-2 from a
synthetic-attempt folder (scripts/generate_synthetic_errors.py). NumPy only.

    python scripts/prepare_dtw_pairs.py --synthetic dl2_data/synthetic/55_thank_you_diagnostic
    python scripts/prepare_dtw_pairs.py --synthetic dl2_data/synthetic/55_thank_you --refs-per-attempt 5

Pairing rule (leakage control): an attempt is paired only with usable
references of the SAME sign from a DIFFERENT recording session than the
attempt's source video. fold = attempt's source session; for a held-out fold
s, train on pairs whose attempt session != s AND reference session != s
(isl.dl2_data docs / dl2_data/SCHEMA.md). The alignment is the existing
movement DTW of isl.compare.compare_hand (primary hand, active range).

Output: dl2_data/pairs/<name>/pairs.npz + pairs_manifest.csv + summary.json
(refuses to overwrite without --overwrite). Format: dl2_data/SCHEMA.md.
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.dl2_data import FEATURE_NAMES, MASK_NAMES, align_pair, handshape_std, sign_sources  # noqa: E402
from isl.landmarks_io import PROJECT_DIR, load_npz  # noqa: E402
from isl.pipeline import seg_from_arrays  # noqa: E402
from isl.synthetic import COMPONENTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", required=True, help="folder with manifest.csv")
    ap.add_argument("--refs-per-attempt", default="all", help="'all' or an integer (seeded sample)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    syn = (PROJECT_DIR / args.synthetic) if not Path(args.synthetic).is_absolute() else Path(args.synthetic)
    rows = [r for r in csv.DictReader(open(syn / "manifest.csv")) if r["status"] == "ok"]
    out = Path(args.out) if args.out else PROJECT_DIR / "dl2_data" / "pairs" / syn.name
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists; use --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    items, roles = sign_sources(rows[0]["sign_name"])
    refs = [i for i in items if i["usable"]]
    std = handshape_std()
    rng = random.Random(args.seed)
    k = None if args.refs_per_attempt == "all" else int(args.refs_per_attempt)

    keys = ["attempt_x", "reference_x", "attempt_mask", "reference_mask", "step_cost", "path", "step_labels"]
    buf = {kk: [] for kk in keys}
    meta, offsets, skipped = [], [0], []
    for r in rows:
        A = load_npz(Path(r["file"]) if Path(r["file"]).is_absolute() else PROJECT_DIR / r["file"])
        segA = {h: seg_from_arrays(A, h) for h in ("left", "right")}
        cands = [x for x in refs if x["session"] != r["source_session"]]
        if k is not None and len(cands) > k:
            cands = rng.sample(cands, k)
        modified = np.stack([A[f"modified_{c}"] for c in COMPONENTS], axis=1)
        for ref in cands:
            pair, res = align_pair(A, segA, ref["F"], ref["seg"], roles, std)
            pid = f"{r['attempt_id']}|{ref['stem']}"
            if pair is None:
                skipped.append((pid, res["movement"].status))
                continue
            buf["attempt_x"].append(pair["attempt_x"])
            buf["reference_x"].append(pair["reference_x"])
            buf["attempt_mask"].append(pair["attempt_mask"])
            buf["reference_mask"].append(pair["reference_mask"])
            buf["step_cost"].append(pair["step_cost"])
            buf["path"].append(pair["path"])
            buf["step_labels"].append(modified[pair["path"][:, 0]])
            offsets.append(offsets[-1] + len(pair["path"]))
            meta.append({"pair_id": pid, "attempt_id": r["attempt_id"], "attempt_file": r["file"],
                         "source_path": r["source_path"], "attempt_session": r["source_session"],
                         "reference_path": ref["file_path"], "reference_session": ref["session"],
                         "fold": r["source_session"], "sign_id": r["sign_id"], "kind": r["kind"],
                         "types": r["types"], "ambiguous": r["ambiguous"],
                         **{f"label_{c}": r[f"label_{c}"] for c in COMPONENTS},
                         **{f"severity_{c}": r[f"severity_{c}"] for c in COMPONENTS},
                         "steps": len(pair["path"]), "movement_distance": round(pair["movement_distance"], 5)})

    P = len(meta)
    arrays = {kk: np.concatenate(v) for kk, v in buf.items()}
    arrays.update({
        "pair_offsets": np.array(offsets, np.int64),
        "labels": np.array([[int(m[f"label_{c}"]) for c in COMPONENTS] for m in meta], np.int8),
        "severity": np.array([[int(m[f"severity_{c}"]) for c in COMPONENTS] for m in meta], np.int8),
        "ambiguous": np.array([m["ambiguous"] == "True" for m in meta]),
        "fold": np.array([m["fold"] for m in meta]),
        "attempt_session": np.array([m["attempt_session"] for m in meta]),
        "reference_session": np.array([m["reference_session"] for m in meta]),
        "pair_id": np.array([m["pair_id"] for m in meta]),
        "feature_names": np.array(FEATURE_NAMES), "mask_names": np.array(MASK_NAMES),
        "component_names": np.array(COMPONENTS),
        "roles_json": np.array(json.dumps(roles)),
    })
    np.savez_compressed(out / "pairs.npz", **arrays)
    with open(out / "pairs_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    steps = np.diff(arrays["pair_offsets"])
    summary = {"pairs": P, "attempts": len(rows), "skipped_pairs": len(skipped),
               "skipped_examples": skipped[:10], "steps_total": int(steps.sum()),
               "steps_per_pair": {"min": int(steps.min()), "median": float(np.median(steps)), "max": int(steps.max())},
               "feature_dim": len(FEATURE_NAMES), "mask_dim": len(MASK_NAMES), "roles": roles,
               "pairs_per_fold": {f: int((arrays["fold"] == f).sum()) for f in sorted(set(arrays["fold"].tolist()))},
               "label_counts": {c: int(arrays["labels"][:, i].sum()) for i, c in enumerate(COMPONENTS)},
               "correct_pairs": int((arrays["labels"].sum(1) == 0).sum()),
               "ambiguous_pairs": int(arrays["ambiguous"].sum()),
               "same_session_pairs": int((arrays["attempt_session"] == arrays["reference_session"]).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()

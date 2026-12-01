#!/usr/bin/env python3
"""
Build the reference bank for one sign from its feature files (NumPy only).

    python scripts/build_reference_bank.py --sign "Thank you"

Only videos whose inventory sign_folder matches are considered (full paths,
never filenames). Every candidate is listed in the manifest with
included/excluded and the reasons. Signer IDs are not known and are not
guessed. Refuses to replace an existing bank unless --overwrite.
"""

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.landmarks_io import (FEATURE_ROOT, PROJECT_DIR, feature_path, landmark_path,  # noqa: E402
                              load_npz, read_inventory, rows_for_sign)
from isl.reference_bank import (DEFAULT_CRITERIA, bank_dir, choose_primary_hand,  # noqa: E402
                                hand_quality)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rows = rows_for_sign(read_inventory(), args.sign)
    if not rows:
        sys.exit(f"no inventory rows for sign {args.sign!r}")
    folders = {r["sign_folder"] for r in rows}
    if len(folders) != 1:
        sys.exit(f"sign {args.sign!r} matches several folders {folders}; be more specific")
    sign_folder, sign_id, sign_name = rows[0]["sign_folder"], rows[0]["sign_id"], rows[0]["sign_name"]
    out = bank_dir(sign_id, sign_name)
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} exists; use --overwrite to rebuild it")
    criteria = dict(DEFAULT_CRITERIA)

    candidates = []
    for r in rows:
        fp = feature_path(r["file_path"])
        F = load_npz(fp)
        assert F["source_path"] == r["file_path"] and F["sign_folder"] == sign_folder
        q = {h: hand_quality(F, h, criteria) for h in ("left", "right")}
        candidates.append({"row": r, "F": F, "fp": fp, "q": q})

    primary, secondary, two_handed, counts = choose_primary_hand([c["q"] for c in candidates])

    if out.exists():
        shutil.rmtree(out / "references", ignore_errors=True)
    (out / "references").mkdir(parents=True, exist_ok=True)
    shutil.copy2(FEATURE_ROOT / "handshape_scaler.json", out / "handshape_scaler.json")

    videos = []
    for c in candidates:
        r, F, q = c["row"], c["F"], c["q"]
        reasons = []
        pose_valid = float(F["pose_valid"].mean())
        if pose_valid < criteria["min_pose_valid"]:
            reasons.append(f"pose valid {pose_valid:.2f} < {criteria['min_pose_valid']}")
        reasons += [f"{primary} hand: {x}" for x in q[primary]["reasons"]]
        included = not reasons
        stem = Path(r["file_path"]).stem
        entry = {
            "reference_id": f"{sign_id}/{stem}",
            "source_path": r["file_path"],
            "original_path": r.get("original_path", ""),
            "landmark_path": str(landmark_path(r["file_path"]).relative_to(PROJECT_DIR)),
            "feature_path": str(c["fp"].relative_to(PROJECT_DIR)),
            "bank_file": f"references/{stem}.npz" if included else None,
            "included": included, "exclusion_reasons": reasons,
            "signer_id": r.get("signer_id", "") or None,
            "frames": int(F["frame_count"]), "fps": float(F["fps"]),
            "duration_s": round(int(F["frame_count"]) / float(F["fps"]), 3),
            "pose_valid": round(pose_valid, 3),
            "body_scale_px": round(float(F["body_scale_px"]), 1),
            "primary_hand": q[primary], "secondary_hand": q[secondary],
            "secondary_usable": q[secondary]["usable"],
        }
        if included:
            shutil.copy2(c["fp"], out / entry["bank_file"])
        videos.append(entry)

    manifest = {
        "sign_id": sign_id, "sign_name": sign_name, "sign_folder": sign_folder,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "primary_hand": primary, "secondary_hand": secondary, "two_handed": two_handed,
        "hand_usable_counts": counts, "criteria": criteria,
        "n_candidates": len(videos), "n_included": sum(v["included"] for v in videos),
        "notes": [
            "Each reference is an individual sequence; nothing is averaged.",
            "signer_id is taken from inventory.csv only (blank there -> null); never inferred.",
            "Primary hand = hand usable in more candidate videos; left/right are the signer's "
            "anatomical hands.",
        ],
        "videos": videos,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference_id", "source_path", "included", "exclusion_reasons", "frames",
                    "duration_s", f"{primary}_active_range", f"{primary}_active_coverage",
                    f"{primary}_holds", f"{primary}_moves", f"{secondary}_usable",
                    f"{secondary}_active_coverage", "signer_id"])
        for v in videos:
            p, s = v["primary_hand"], v["secondary_hand"]
            w.writerow([v["reference_id"], v["source_path"], v["included"],
                        "; ".join(v["exclusion_reasons"]), v["frames"], v["duration_s"],
                        p["active_range"], p["active_coverage"], p["n_holds"], p["n_moves"],
                        v["secondary_usable"], s["active_coverage"], v["signer_id"] or ""])

    print(f"Bank: {out.relative_to(PROJECT_DIR)}")
    print(f"Primary hand: {primary} (usable counts {counts}); two-handed: {two_handed}")
    print(f"Included {manifest['n_included']} / {len(videos)}")
    for v in videos:
        if not v["included"]:
            print(f"  EXCLUDED {v['source_path']}: {'; '.join(v['exclusion_reasons'])}")


if __name__ == "__main__":
    main()

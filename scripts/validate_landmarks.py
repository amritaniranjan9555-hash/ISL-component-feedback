#!/usr/bin/env python3
"""
Validate every raw landmark file against inventory.csv (read-only).

Writes:
    reports/landmark_validation.csv          one row per video
    reports/landmark_validation_summary.md   totals, detection rates, failures

Run (NumPy only, a few seconds):
    python scripts/validate_landmarks.py [--job-start-utc 2026-11-12T19:03:24]
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.landmarks_io import (ARRAY_KEYS, META_KEYS, PROJECT_DIR, landmark_path,  # noqa: E402
                              load_npz, read_inventory)

REPORT_DIR = PROJECT_DIR / "reports"


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def check_file(row, path):
    problems, warnings = [], []
    d = load_npz(path)
    missing_keys = [k for k in ARRAY_KEYS + META_KEYS if k not in d]
    if missing_keys:
        problems.append(f"missing keys {missing_keys}")
        return d, problems, warnings, {}
    T = d["pose"].shape[0]
    W, H = int(d["width"]), int(d["height"])

    expected = {"pose": (T, 33, 4), "pose_world": (T, 33, 3), "left_hand": (T, 21, 3),
                "right_hand": (T, 21, 3), "left_hand_world": (T, 21, 3),
                "right_hand_world": (T, 21, 3)}
    for k in ARRAY_KEYS:
        if k not in expected and d[k].shape != (T,):
            problems.append(f"{k} shape {d[k].shape}")
    for k, shp in expected.items():
        if d[k].shape != shp:
            problems.append(f"{k} shape {d[k].shape} != {shp}")
    if problems:
        return d, problems, warnings, {}

    if int(d["frame_count"]) != T or T != int(row["frame_count"]):
        problems.append(f"frame count npz={T} meta={d['frame_count']} inventory={row['frame_count']}")
    if W != int(row["width"]) or H != int(row["height"]):
        problems.append("width/height differ from inventory")
    if abs(float(d["fps"]) - float(row["fps"])) > 1e-3:
        problems.append("fps differs from inventory")
    if not np.array_equal(d["frame_indices"], np.arange(T)):
        problems.append("frame_indices are not 0..T-1")
    ts = d["timestamps_ms"]
    if ts[0] != 0 or not (np.diff(ts) > 0).all():
        problems.append("timestamps not starting at 0 / not strictly increasing")
    elif np.abs(np.diff(ts) - 1000.0 / float(d["fps"])).max() > 1.0:
        problems.append("timestamp spacing inconsistent with fps")

    if d["source_path"] != row["file_path"]:
        problems.append(f"source_path {d['source_path']} != inventory")
    if d["sign_folder"] != row["sign_folder"] or d["sign_name"] != row["sign_name"] \
            or str(d["sign_id"]) != row["sign_id"]:
        problems.append("sign label mismatch")
    if Path(row["file_path"]).parent.name != d["sign_folder"]:
        problems.append("sign folder does not match source path")

    for name, arrays in (("pose", ["pose", "pose_world"]),
                         ("left", ["left_hand", "left_hand_world"]),
                         ("right", ["right_hand", "right_hand_world"])):
        mask = d[f"{name}_present"].astype(bool)
        for k in arrays:
            a = d[k]
            if np.isinf(a).any():
                problems.append(f"{k} contains inf")
            if not np.isnan(a[~mask]).all():
                problems.append(f"{k}: values present where mask says missing")
            if np.isnan(a[mask]).any():
                problems.append(f"{k}: NaN where mask says present")
        if name != "pose":
            lab = d[f"{name}_mp_label"]
            if (lab[~mask] != "").any() or not np.isnan(d[f"{name}_mp_score"][~mask]).all():
                problems.append(f"{name} label/score present for missing hand")

    pm = d["pose_present"].astype(bool)
    pose = d["pose"][pm]
    if pose.size and (np.abs(pose[..., :2] - 0.5).max() > 1.5 or
                      pose[..., 3].min() < 0 or pose[..., 3].max() > 1):
        problems.append("pose coordinates/visibility out of range")
    for hand in ("left", "right"):
        m = d[f"{hand}_present"].astype(bool)
        if m.any():
            h = d[f"{hand}_hand"][m]
            if h[..., :2].min() < -0.25 or h[..., :2].max() > 1.25:
                warnings.append(f"{hand} hand image coords outside [-0.25, 1.25]")
            if np.abs(d[f"{hand}_hand_world"][m]).max() > 0.3:
                warnings.append(f"{hand} hand world coords > 0.3 m")
    if pose.size and np.abs(d["pose_world"][pm]).max() > 2.5:
        warnings.append("pose world coords > 2.5 m")

    # left/right consistency and duplicates
    scale = np.array([W, H])
    P = d["pose"][:, :, :2] * scale
    wrong_side = 0
    for hand, own, other in (("left", 15, 16), ("right", 16, 15)):
        m = d[f"{hand}_present"].astype(bool) & pm
        w = d[f"{hand}_hand"][:, 0, :2] * scale
        with np.errstate(invalid="ignore"):
            wrong_side += int((np.linalg.norm(w - P[:, other], axis=1)
                               < np.linalg.norm(w - P[:, own], axis=1))[m].sum())
    lp, rp = d["left_present"].astype(bool), d["right_present"].astype(bool)
    both = lp & rp
    a = d["left_hand"][:, :, :2] * scale
    b = d["right_hand"][:, :, :2] * scale
    with np.errstate(invalid="ignore"):
        palm = (np.linalg.norm(a[:, 9] - a[:, 0], axis=1) + np.linalg.norm(b[:, 9] - b[:, 0], axis=1)) / 2
        ratio = np.linalg.norm(a - b, axis=2).mean(axis=1) / palm
    duplicates = int((ratio[both] < 0.6).sum())
    near_duplicates = int(((ratio[both] >= 0.6) & (ratio[both] < 1.0)).sum())
    if duplicates:
        problems.append(f"{duplicates} duplicate hand frames (should be removed at extraction)")
    disagreements = int(sum(((d[f"{h}_mp_label"] != "") & (np.char.lower(d[f"{h}_mp_label"]) != h)).sum()
                            for h in ("left", "right")))

    stats = {
        "frames": T, "pose_rate": pm.mean(), "left_rate": lp.mean(), "right_rate": rp.mean(),
        "both_rate": both.mean(), "any_rate": (lp | rp).mean(),
        "left_longest_gap": longest_run(~lp), "right_longest_gap": longest_run(~rp),
        "wrong_side_frames": wrong_side, "near_duplicate_frames": near_duplicates,
        "mp_label_disagreements": disagreements, "created_utc": d["created_utc"],
    }
    return d, problems, warnings, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--inventory", default=str(PROJECT_DIR / "inventory.csv"))
    ap.add_argument("--job-start-utc", default="2026-11-12T19:03:24",
                    help="start of the full extraction job (job 12859), used to confirm the "
                         "5 pre-tested files were skipped, not overwritten")
    ap.add_argument("--pretested", nargs="*", default=[
        "preprocessed/Greetings/55. Thank you/MVI_0006.mp4",
        "preprocessed/Greetings/55. Thank you/MVI_0007.mp4",
        "preprocessed/Greetings/55. Thank you/MVI_0008.mp4",
        "preprocessed/Greetings/55. Thank you/MVI_0058.mp4",
        "preprocessed/Greetings/55. Thank you/MVI_0059.mp4"])
    args = ap.parse_args()

    rows = read_inventory(args.inventory)
    REPORT_DIR.mkdir(exist_ok=True)
    out_rows, all_problems = [], []
    paths = [landmark_path(r["file_path"]) for r in rows]
    collisions = len(paths) - len(set(paths))

    for row, path in zip(rows, paths):
        rec = {"file_path": row["file_path"], "sign_folder": row["sign_folder"],
               "landmark_path": str(path.relative_to(PROJECT_DIR))}
        if not path.exists():
            rec["status"] = "MISSING"
            all_problems.append((row["file_path"], "landmark file missing"))
            out_rows.append(rec)
            continue
        try:
            _, problems, warnings, stats = check_file(row, path)
        except Exception as exc:
            problems, warnings, stats = [f"{type(exc).__name__}: {exc}"], [], {}
        rec.update(stats)
        rec["status"] = "FAIL" if problems else "PASS"
        rec["problems"] = "; ".join(problems)
        rec["warnings"] = "; ".join(warnings)
        all_problems += [(row["file_path"], p) for p in problems]
        out_rows.append(rec)

    cols = ["file_path", "sign_folder", "landmark_path", "status", "frames", "pose_rate",
            "left_rate", "right_rate", "both_rate", "any_rate", "left_longest_gap",
            "right_longest_gap", "wrong_side_frames", "near_duplicate_frames",
            "mp_label_disagreements", "created_utc", "problems", "warnings"]
    with open(REPORT_DIR / "landmark_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    ok = [r for r in out_rows if r.get("status") == "PASS"]
    job_start = datetime.fromisoformat(args.job_start_utc)
    pretest = []
    for p in args.pretested:
        r = next((x for x in out_rows if x["file_path"] == p), None)
        created = datetime.fromisoformat(r["created_utc"]).replace(tzinfo=None) if r and r.get("created_utc") else None
        pretest.append((p, r and r.get("created_utc"), created is not None and created < job_start))

    by_sign = defaultdict(list)
    for r in ok:
        by_sign[r["sign_folder"]].append(r)
    lines = ["# Landmark validation summary", "",
             f"- Inventory entries: {len(rows)}",
             f"- Landmark files found: {sum(1 for r in out_rows if r['status'] != 'MISSING')}",
             f"- PASS: {len(ok)}   FAIL: {sum(1 for r in out_rows if r['status'] == 'FAIL')}   "
             f"MISSING: {sum(1 for r in out_rows if r['status'] == 'MISSING')}",
             f"- Output path collisions: {collisions}",
             f"- Videos with warnings: {sum(1 for r in out_rows if r.get('warnings'))}",
             "", "## Checks per file",
             "keys present; array shapes; frame count = metadata = inventory; width/height/fps = "
             "inventory; frame_indices = 0..T-1; timestamps start at 0, strictly increasing, spacing "
             "1000/fps; source_path and sign labels = inventory; sign folder = parent of source path; "
             "NaN exactly where masks say missing (image + world); no inf; pose/hand coordinates in "
             "plausible ranges; no duplicate-hand frames (gap < 0.6 palm lengths).",
             "", "## Pre-tested files (must be skipped, not overwritten, by job 12859)"]
    for p, created, before in pretest:
        lines.append(f"- {p}: created_utc={created} -> {'created BEFORE job start (skipped, OK)' if before else 'CHECK'}")
    lines += ["", "## Detection rates (mean per video)", "",
              "| Sign | n | pose | left | right | both | any |", "|---|---|---|---|---|---|---|"]

    def m(rs, k):
        return np.mean([float(r[k]) for r in rs])
    for sign in sorted(by_sign, key=lambda s: int(s.split(".")[0])):
        rs = by_sign[sign]
        lines.append(f"| {sign} | {len(rs)} | {m(rs, 'pose_rate'):.2f} | {m(rs, 'left_rate'):.2f} | "
                     f"{m(rs, 'right_rate'):.2f} | {m(rs, 'both_rate'):.2f} | {m(rs, 'any_rate'):.2f} |")
    lines.append(f"| **All** | {len(ok)} | {m(ok, 'pose_rate'):.2f} | {m(ok, 'left_rate'):.2f} | "
                 f"{m(ok, 'right_rate'):.2f} | {m(ok, 'both_rate'):.2f} | {m(ok, 'any_rate'):.2f} |")
    lines += ["",
              f"- Videos where the left hand is never detected: {sum(1 for r in ok if float(r['left_rate']) == 0)}",
              f"- Videos where the right hand is never detected: {sum(1 for r in ok if float(r['right_rate']) == 0)}",
              f"- Frames with a hand nearer the other pose wrist (fixed later by cleaning): "
              f"{sum(int(r['wrong_side_frames']) for r in ok)}",
              f"- Frames with two hands 0.6-1.0 palm lengths apart (possible duplicates): "
              f"{sum(int(r['near_duplicate_frames']) for r in ok)}",
              f"- MediaPipe handedness label disagreed with pose-wrist assignment: "
              f"{sum(int(r['mp_label_disagreements']) for r in ok)} frames",
              "", "## Problems", ""]
    lines += [f"- {p}: {msg}" for p, msg in all_problems] or ["None."]
    warn = Counter(w for r in out_rows for w in (r.get("warnings") or "").split("; ") if w)
    lines += ["", "## Warnings (count of videos)", ""]
    lines += [f"- {k}: {v}" for k, v in warn.items()] or ["None."]
    (REPORT_DIR / "landmark_validation_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if all_problems else 0)


if __name__ == "__main__":
    main()

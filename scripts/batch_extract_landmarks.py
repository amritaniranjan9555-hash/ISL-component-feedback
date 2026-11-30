#!/usr/bin/env python3
"""
Stage 1: batch MediaPipe landmark extraction driven by inventory.csv.

Based on scripts/extract_landmarks.py (same models, same VIDEO running mode),
with these changes:

* Videos come from inventory.csv and are identified by their full file_path.
* One output per video, mirroring the input folder structure, e.g.
      preprocessed/Greetings/55. Thank you/MVI_0062.mp4
   -> landmarks/Greetings/55. Thank you/MVI_0062.npz
  so videos with the same filename in different sign folders never collide.
* Missing detections are stored as NaN (not 0) plus presence masks.
* Left/right hands are assigned to the nearest pose wrist (see assign_hands).
* World landmarks (3D, metres, centred on the hips / hand) are saved as well.
* Existing outputs are skipped unless --overwrite is given.
* A failing video is logged and the run continues.

Must run on a compute node (OpenCV/MediaPipe cannot load libGL on the login
node). Examples, from the project folder:

    # 5-video test subset
    srun -p rtx --cpus-per-task=4 --mem=8G --time=00:20:00 \
        python scripts/batch_extract_landmarks.py --sign "Thank you" --limit 5

    # all videos (after the test has been checked)
    sbatch scripts/run_extract_all.sbatch

Output .npz contents (T = number of frames)
-------------------------------------------
pose               (T,33,4) float32  x, y (0-1 of image width/height), z, visibility
pose_world         (T,33,3) float32  metres, origin between the hips
left_hand          (T,21,3) float32  x, y (0-1 of image), z (relative depth)
left_hand_world    (T,21,3) float32  metres, origin at the hand's centre
right_hand, right_hand_world         same as above
pose_present, left_present, right_present   (T,) bool
left_mp_label, right_mp_label   (T,) str   MediaPipe's own handedness label
                                           for the hand stored in that slot
left_mp_score, right_mp_score   (T,) float32 handedness confidence (NaN if none)
frame_indices (T,) int32, timestamps_ms (T,) int64
Scalars: source_path, sign_id, sign_name, sign_folder, fps, frame_count,
width, height, hand_assignment, mediapipe_version, pose_model, hand_model,
created_utc, format_version.
Every coordinate of a missing detection is NaN.
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
POSE_MODEL = PROJECT_DIR / "models" / "pose_landmarker_full.task"
HAND_MODEL = PROJECT_DIR / "models" / "hand_landmarker.task"
FORMAT_VERSION = 1

# MediaPipe pose landmark indices of the wrists (from the signer's point of view)
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

# Two detected hands closer than this many palm lengths are the same hand.
DUPLICATE_RATIO = 0.6

LOG_COLUMNS = [
    "file_path", "output_path", "status", "error",
    "frames", "inventory_frames", "pose_rate", "left_rate", "right_rate",
    "both_hands_rate", "any_hand_rate", "label_disagreements", "seconds",
]


# ---------------------------------------------------------------------------
# Selecting videos
# ---------------------------------------------------------------------------

def load_inventory(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "file_path" not in rows[0]:
        sys.exit(f"ERROR: {path} is empty or has no file_path column")
    return rows


def select_videos(rows, sign=None, limit=None):
    selected = [r for r in rows if r.get("readable") == "True"]
    if sign:
        wanted = sign.strip().lower()
        selected = [r for r in selected
                    if wanted in (r["sign_name"].lower(), r["sign_folder"].lower(),
                                  r["sign_id"])]
        if not selected:
            sys.exit(f"ERROR: no readable videos found for sign '{sign}'")
    if limit:
        selected = selected[:limit]
    return selected


def output_path_for(file_path, out_root):
    """preprocessed/Greetings/55. Thank you/MVI_0062.mp4
       -> <out_root>/Greetings/55. Thank you/MVI_0062.npz"""
    rel = Path(file_path)
    rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
    return out_root / rel.with_suffix(".npz")


# ---------------------------------------------------------------------------
# Hand assignment
# ---------------------------------------------------------------------------

def assign_hands(hands, pose_xy, width, height, method):
    """Decide which detected hand is the signer's left and which the right.

    hands   : list of dicts with 'wrist' (x, y in 0-1), 'label', 'score'
    pose_xy : (33, 2) pose landmarks in 0-1, or None if no body was detected

    Returns (left_index, right_index); either can be None.

    'wrist' method: compare each hand's wrist with the two pose wrists (in
    pixels) and choose the pairing with the smallest total distance. This is
    more reliable than MediaPipe's handedness label, which was seen to flip
    between frames. Falls back to the label when no body was detected.
    """
    if not hands:
        return None, None

    # MediaPipe occasionally detects the SAME hand twice. If the two hands'
    # 21 points are on average closer than DUPLICATE_RATIO x palm length
    # (wrist -> middle-finger knuckle), keep only the more confident one.
    # (Measured on 5 test videos: real hand pairs >= 1.27, duplicate 0.38.)
    if len(hands) == 2:
        scale = np.array([width, height], dtype=np.float64)
        a = hands[0]["image"][:, :2] * scale
        b = hands[1]["image"][:, :2] * scale
        palm = (np.linalg.norm(a[9] - a[0]) + np.linalg.norm(b[9] - b[0])) / 2
        if palm > 0 and np.linalg.norm(a - b, axis=1).mean() < DUPLICATE_RATIO * palm:
            keep = 0 if not hands[1]["score"] > hands[0]["score"] else 1
            left, right = assign_hands([hands[keep]], pose_xy, width, height, method)
            return (keep if left is not None else None,
                    keep if right is not None else None)

    if method == "wrist" and pose_xy is not None:
        scale = np.array([width, height], dtype=np.float64)
        pose_left = pose_xy[POSE_LEFT_WRIST] * scale
        pose_right = pose_xy[POSE_RIGHT_WRIST] * scale

        def dist(i, target):
            return float(np.linalg.norm(np.asarray(hands[i]["wrist"]) * scale - target))

        if len(hands) == 1:
            return (0, None) if dist(0, pose_left) <= dist(0, pose_right) else (None, 0)
        straight = dist(0, pose_left) + dist(1, pose_right)
        swapped = dist(1, pose_left) + dist(0, pose_right)
        return (0, 1) if straight <= swapped else (1, 0)

    # Label method (or no pose): trust MediaPipe's label; if both hands have
    # the same label keep the more confident one.
    left = right = None
    for i, hand in enumerate(hands):
        if hand["label"] == "Left" and (left is None or hand["score"] > hands[left]["score"]):
            left = i
        elif hand["label"] == "Right" and (right is None or hand["score"] > hands[right]["score"]):
            right = i
    return left, right


# ---------------------------------------------------------------------------
# Extraction of one video
# ---------------------------------------------------------------------------

def create_detectors(vision, python_tasks):
    """Pose (1 person) and hand (up to 2 hands) landmarkers in VIDEO mode.
    VIDEO mode tracks landmarks from frame to frame, which is steadier than
    detecting every frame independently, but it needs increasing timestamps."""
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=python_tasks.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
    ))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python_tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    ))
    return pose, hand


PER_FRAME_KEYS = [
    "pose", "pose_world", "left_hand", "left_hand_world", "right_hand",
    "right_hand_world", "pose_present", "left_present", "right_present",
    "left_mp_label", "right_mp_label", "left_mp_score", "right_mp_score",
    "frame_indices", "timestamps_ms"]


def _open_video(cv2, video_path):
    """Open a video and return (capture, fps, width, height); fail early on
    unreadable files or nonsensical properties."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"invalid video properties fps={fps} size={width}x{height}")
    return cap, fps, width, height


def _pose_arrays(pose_result):
    """One frame's pose result -> (pose (33,4), pose_world (33,3), found).
    Not found -> all-NaN arrays, never zeros."""
    pose = np.full((33, 4), np.nan, dtype=np.float32)
    pose_world = np.full((33, 3), np.nan, dtype=np.float32)
    found = bool(pose_result.pose_landmarks)
    if found:
        pose[:] = [[lm.x, lm.y, lm.z, lm.visibility] for lm in pose_result.pose_landmarks[0]]
        if pose_result.pose_world_landmarks:
            pose_world[:] = [[lm.x, lm.y, lm.z] for lm in pose_result.pose_world_landmarks[0]]
    return pose, pose_world, found


def _detected_hands(hand_result):
    """One frame's hand result -> list of dicts (0, 1 or 2 hands) with image
    landmarks, world landmarks, wrist position and MediaPipe's handedness
    label/score. The label is kept only for auditing; assign_hands decides
    left/right from the pose wrists."""
    hands = []
    for i, lms in enumerate(hand_result.hand_landmarks):
        category = hand_result.handedness[i][0] if i < len(hand_result.handedness) else None
        world = (hand_result.hand_world_landmarks[i]
                 if i < len(hand_result.hand_world_landmarks) else None)
        hands.append({
            "image": np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32),
            "world": (np.array([[lm.x, lm.y, lm.z] for lm in world], dtype=np.float32)
                      if world is not None else np.full((21, 3), np.nan, np.float32)),
            "wrist": (lms[0].x, lms[0].y),
            "label": category.category_name if category else "",
            "score": float(category.score) if category else np.nan,
        })
    return hands


def _store_hand(out, side, hand):
    """Append one frame's hand slot. Missing hand -> NaN landmarks, present
    False, empty label. Returns 1 if MediaPipe's label disagrees with the
    pose-based side (counted for the extraction log), else 0."""
    if hand is None:
        out[f"{side}_hand"].append(np.full((21, 3), np.nan, np.float32))
        out[f"{side}_hand_world"].append(np.full((21, 3), np.nan, np.float32))
        out[f"{side}_present"].append(False)
        out[f"{side}_mp_label"].append("")
        out[f"{side}_mp_score"].append(np.nan)
        return 0
    out[f"{side}_hand"].append(hand["image"])
    out[f"{side}_hand_world"].append(hand["world"])
    out[f"{side}_present"].append(True)
    out[f"{side}_mp_label"].append(hand["label"])
    out[f"{side}_mp_score"].append(hand["score"])
    return int(bool(hand["label"]) and hand["label"].lower() != side)


def _stack_frames(out):
    """Per-frame lists -> fixed-dtype arrays (the stored .npz format)."""
    return {
        "pose": np.stack(out["pose"]).astype(np.float32),
        "pose_world": np.stack(out["pose_world"]).astype(np.float32),
        "left_hand": np.stack(out["left_hand"]).astype(np.float32),
        "left_hand_world": np.stack(out["left_hand_world"]).astype(np.float32),
        "right_hand": np.stack(out["right_hand"]).astype(np.float32),
        "right_hand_world": np.stack(out["right_hand_world"]).astype(np.float32),
        "pose_present": np.array(out["pose_present"], dtype=bool),
        "left_present": np.array(out["left_present"], dtype=bool),
        "right_present": np.array(out["right_present"], dtype=bool),
        "left_mp_label": np.array(out["left_mp_label"], dtype="U5"),
        "right_mp_label": np.array(out["right_mp_label"], dtype="U5"),
        "left_mp_score": np.array(out["left_mp_score"], dtype=np.float32),
        "right_mp_score": np.array(out["right_mp_score"], dtype=np.float32),
        "frame_indices": np.array(out["frame_indices"], dtype=np.int32),
        "timestamps_ms": np.array(out["timestamps_ms"], dtype=np.int64),
    }


def extract_video(video_path, hand_assignment):
    """Run MediaPipe Pose + Hand landmarkers on every frame of one video.

    Args:
        video_path: video file (already in the reference format for the
            dataset; learner videos are converted by isl.video_io first).
        hand_assignment: "wrist" (pose-wrist based, used everywhere) or
            "label" (MediaPipe handedness label).
    Returns:
        arrays: dict of per-frame arrays (see PER_FRAME_KEYS / module doc);
            missing detections are NaN with a False presence flag.
        video_info: fps, width, height, frame_count, mediapipe_version.
        label_disagreements: frames where MediaPipe's own left/right label
            disagreed with the pose-based assignment (diagnostic only).
    Also used for learner attempts via isl/extraction.py, so references and
    attempts go through identical extraction.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as python_tasks
    from mediapipe.tasks.python import vision

    cap, fps, width, height = _open_video(cv2, video_path)
    out = {k: [] for k in PER_FRAME_KEYS}
    label_disagreements = 0

    # New detectors for every video: VIDEO mode tracks hands between frames,
    # so state from the previous video must not leak into the next one.
    pose_det, hand_det = create_detectors(vision, python_tasks)
    try:
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = int(round(frame_no * 1000.0 / fps))
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))   # MediaPipe wants RGB
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose, pose_world, pose_found = _pose_arrays(pose_det.detect_for_video(image, timestamp_ms))
            hands = _detected_hands(hand_det.detect_for_video(image, timestamp_ms))
            left_i, right_i = assign_hands(
                hands, pose[:, :2] if pose_found else None, width, height, hand_assignment)
            for side, idx in (("left", left_i), ("right", right_i)):
                label_disagreements += _store_hand(out, side, None if idx is None else hands[idx])

            out["pose"].append(pose)
            out["pose_world"].append(pose_world)
            out["pose_present"].append(pose_found)
            out["frame_indices"].append(frame_no)
            out["timestamps_ms"].append(timestamp_ms)
            frame_no += 1
    finally:
        cap.release()
        pose_det.close()
        hand_det.close()

    if frame_no == 0:
        raise RuntimeError("no frames could be decoded")
    video_info = {"fps": fps, "width": width, "height": height,
                  "frame_count": frame_no, "mediapipe_version": mp.__version__}
    return _stack_frames(out), video_info, label_disagreements


def save_npz(path, arrays, metadata):
    """Write to a temporary file first, then rename, so an interrupted job
    never leaves a half-written .npz that looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    scalars = {k: np.array(v) for k, v in metadata.items()}
    np.savez_compressed(tmp, **arrays, **scalars)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Batch MediaPipe landmark extraction.")
    parser.add_argument("--inventory", default="inventory.csv")
    parser.add_argument("--out-root", default="landmarks",
                        help="output root folder (default: landmarks)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sign", help="only this sign (name, folder name or ID, "
                                      "e.g. 'Thank you' or 55)")
    group.add_argument("--all", action="store_true", help="process every readable video")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N of the selected videos")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-extract videos whose output already exists")
    parser.add_argument("--hand-assignment", choices=["wrist", "label"], default="wrist",
                        help="how to decide left/right hand (default: wrist)")
    args = parser.parse_args()

    def resolve(p):
        p = Path(p)
        return p if p.is_absolute() else PROJECT_DIR / p

    out_root = resolve(args.out_root)
    for model in (POSE_MODEL, HAND_MODEL):
        if not model.exists():
            sys.exit(f"ERROR: model not found: {model}")

    rows = select_videos(load_inventory(resolve(args.inventory)),
                         sign=None if args.all else args.sign, limit=args.limit)

    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job = os.environ.get("SLURM_JOB_ID")
    log_path = log_dir / f"extract_{stamp}{'_job' + job if job else ''}.csv"

    print(f"Videos selected : {len(rows)}")
    print(f"Output root     : {out_root}")
    print(f"Hand assignment : {args.hand_assignment}")
    print(f"Log file        : {log_path}\n")

    counts = {"ok": 0, "skipped_exists": 0, "failed": 0}
    with open(log_path, "w", newline="") as log_file:
        log = csv.DictWriter(log_file, fieldnames=LOG_COLUMNS)
        log.writeheader()

        for n, row in enumerate(rows, 1):
            src = resolve(row["file_path"])
            dst = output_path_for(row["file_path"], out_root)
            entry = {c: "" for c in LOG_COLUMNS}
            entry.update(file_path=row["file_path"],
                         output_path=os.path.relpath(dst, PROJECT_DIR),
                         inventory_frames=row.get("frame_count", ""))
            start = time.time()

            if dst.exists() and not args.overwrite:
                entry["status"] = "skipped_exists"
                print(f"[{n}/{len(rows)}] SKIP (exists) {row['file_path']}")
            else:
                try:
                    if not src.is_file():
                        raise FileNotFoundError(f"video not found: {src}")
                    arrays, info, disagreements = extract_video(src, args.hand_assignment)
                    metadata = {
                        "source_path": row["file_path"],
                        "sign_id": row["sign_id"],
                        "sign_name": row["sign_name"],
                        "sign_folder": row["sign_folder"],
                        "fps": float(info["fps"]),
                        "frame_count": int(info["frame_count"]),
                        "width": int(info["width"]),
                        "height": int(info["height"]),
                        "hand_assignment": args.hand_assignment,
                        "mediapipe_version": info["mediapipe_version"],
                        "pose_model": POSE_MODEL.name,
                        "hand_model": HAND_MODEL.name,
                        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "format_version": FORMAT_VERSION,
                    }
                    save_npz(dst, arrays, metadata)

                    T = info["frame_count"]
                    lp, rp = arrays["left_present"], arrays["right_present"]
                    entry.update(
                        status="ok", frames=T,
                        pose_rate=f"{arrays['pose_present'].mean():.3f}",
                        left_rate=f"{lp.mean():.3f}", right_rate=f"{rp.mean():.3f}",
                        both_hands_rate=f"{(lp & rp).mean():.3f}",
                        any_hand_rate=f"{(lp | rp).mean():.3f}",
                        label_disagreements=disagreements)
                    if row.get("frame_count") and int(row["frame_count"]) != T:
                        entry["error"] = (f"warning: decoded {T} frames, inventory "
                                          f"says {row['frame_count']}")
                    print(f"[{n}/{len(rows)}] OK   {row['file_path']}  frames={T} "
                          f"pose={entry['pose_rate']} L={entry['left_rate']} "
                          f"R={entry['right_rate']} label_disagree={disagreements}")
                except Exception as exc:  # log and continue with the next video
                    entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    print(f"[{n}/{len(rows)}] FAIL {row['file_path']}: {entry['error']}")

            entry["seconds"] = f"{time.time() - start:.1f}"
            counts[entry["status"]] += 1
            log.writerow(entry)
            log_file.flush()

    print(f"\nDone. ok={counts['ok']} skipped={counts['skipped_exists']} "
          f"failed={counts['failed']}")
    print(f"Log: {log_path}")
    if counts["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

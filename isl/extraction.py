"""Thin wrapper so learner attempts use EXACTLY the reference extraction code
(scripts/batch_extract_landmarks.py: same models, VIDEO mode, wrist-based
hand assignment, duplicate removal, NaN for missing). Needs MediaPipe."""

import sys
from datetime import datetime, timezone
from pathlib import Path

from .landmarks_io import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "scripts"))


def extract_to_npz(video, out_path, source_label=""):
    import batch_extract_landmarks as bel
    arrays, info, _ = bel.extract_video(Path(video), "wrist")
    meta = {"source_path": source_label or str(video), "sign_id": "", "sign_name": "", "sign_folder": "",
            "fps": float(info["fps"]), "frame_count": int(info["frame_count"]),
            "width": int(info["width"]), "height": int(info["height"]),
            "hand_assignment": "wrist", "mediapipe_version": info["mediapipe_version"],
            "pose_model": bel.POSE_MODEL.name, "hand_model": bel.HAND_MODEL.name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "format_version": bel.FORMAT_VERSION}
    bel.save_npz(Path(out_path), arrays, meta)
    return Path(out_path)

"""Loading raw landmark files and locating project files."""

import csv
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
# Data variant (25 fps re-run, docs/FPS25_RERUN.md): ISL_DATA_VARIANT=25fps switches the
# DERIVED data roots (landmarks, dl2_data); clip keys (inventory file_path), folds and sessions
# stay the same. Unset = the original 15 fps data.
import os as _os
DATA_VARIANT = _os.environ.get("ISL_DATA_VARIANT", "").strip()
_SUFFIX = f"_{DATA_VARIANT}" if DATA_VARIANT else ""
LANDMARK_ROOT = PROJECT_DIR / f"landmarks{_SUFFIX}"
DL2_ROOT = PROJECT_DIR / f"dl2_data{_SUFFIX}"
FEATURE_ROOT = PROJECT_DIR / f"features{_SUFFIX}"
INVENTORY = PROJECT_DIR / "inventory.csv"

ARRAY_KEYS = [
    "pose", "pose_world", "left_hand", "left_hand_world", "right_hand",
    "right_hand_world", "pose_present", "left_present", "right_present",
    "left_mp_label", "right_mp_label", "left_mp_score", "right_mp_score",
    "frame_indices", "timestamps_ms",
]
META_KEYS = [
    "source_path", "sign_id", "sign_name", "sign_folder", "fps", "frame_count",
    "width", "height", "hand_assignment", "mediapipe_version", "pose_model",
    "hand_model", "created_utc", "format_version",
]


def load_npz(path):
    """Load an .npz (no pickle). 0-d arrays become plain Python scalars."""
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    for key, value in out.items():
        if isinstance(value, np.ndarray) and value.ndim == 0:
            out[key] = value.item()
    return out


def load_landmarks(path):
    data = load_npz(path)
    missing = [k for k in ARRAY_KEYS + ["fps", "width", "height"] if k not in data]
    if missing:
        raise KeyError(f"{path}: missing keys {missing}")
    return data


def relative_output_path(file_path, root, suffix=".npz"):
    """preprocessed/Greetings/55. Thank you/MVI_0062.mp4
       -> <root>/Greetings/55. Thank you/MVI_0062<suffix>
    (same rule as scripts/batch_extract_landmarks.py, so paths never collide)."""
    rel = Path(file_path)
    rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
    return Path(root) / rel.with_suffix(suffix)


def landmark_path(file_path):
    return relative_output_path(file_path, LANDMARK_ROOT)


def feature_path(file_path):
    return relative_output_path(file_path, FEATURE_ROOT)


def read_inventory(path=INVENTORY):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def rows_for_sign(rows, sign):
    """Exact match on sign folder, sign name or sign id (never on filename)."""
    s = str(sign).strip().lower()
    return [r for r in rows if s in (r["sign_folder"].lower(), r["sign_name"].lower(), r["sign_id"])]


def project_path(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_DIR / p

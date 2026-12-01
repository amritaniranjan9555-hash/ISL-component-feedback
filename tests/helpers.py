"""Synthetic landmark sequences for unit tests (test inputs only - never
reported as measurements)."""

import numpy as np


def synthetic_raw(T=30, width=640, height=360, fps=15.0, shoulder_px=80.0,
                  centre=(320.0, 150.0), hand_path=None):
    """A still body with both hands. Right hand (signer's right = image left)
    follows `hand_path` (T, 2) pixel offsets if given."""
    cx, cy = centre
    pose = np.zeros((T, 33, 4), np.float32)
    pose[:, :, 3] = 1.0
    px = np.zeros((33, 2))
    px[:] = (cx, cy)
    px[11] = (cx + shoulder_px / 2, cy)          # left shoulder (image right)
    px[12] = (cx - shoulder_px / 2, cy)          # right shoulder
    px[0] = (cx, cy - 0.6 * shoulder_px)         # nose
    px[2] = (cx + 10, cy - 0.7 * shoulder_px)    # left eye
    px[5] = (cx - 10, cy - 0.7 * shoulder_px)    # right eye
    px[9] = (cx + 8, cy - 0.45 * shoulder_px)    # mouth left
    px[10] = (cx - 8, cy - 0.45 * shoulder_px)   # mouth right
    px[13] = (cx + 55, cy + 35)                  # left elbow
    px[14] = (cx - 55, cy + 35)                  # right elbow
    px[15] = (cx + 60, cy + 40)                  # left wrist
    px[16] = (cx - 60, cy + 40)                  # right wrist
    pose[:, :, 0] = px[:, 0] / width
    pose[:, :, 1] = px[:, 1] / height

    def hand_image(wrist):
        # flat open hand pointing up, palm length 20 px
        pts = np.zeros((21, 2))
        pts[0] = wrist
        for f, dx in enumerate((-8, -3, 1, 5, 9)):
            for k in range(4):
                pts[1 + 4 * f + k] = wrist + np.array([dx, -(20 + 6 * k) if f else -(8 + 5 * k)])
        return pts

    world = np.zeros((21, 3), np.float32)
    for f, dx in enumerate((-0.03, -0.012, 0.0, 0.012, 0.024)):
        for k in range(4):
            world[1 + 4 * f + k] = (dx, -(0.09 + 0.025 * k) if f else -(0.03 + 0.02 * k), 0.0)
    world[1:5, 0] -= 0.01
    world[:, 2] = np.linspace(0, 0.002, 21)     # avoid exact planarity
    left = np.zeros((T, 21, 3), np.float32)
    right = np.zeros((T, 21, 3), np.float32)
    offsets = np.zeros((T, 2)) if hand_path is None else np.asarray(hand_path, float)
    for t in range(T):
        left[t, :, :2] = hand_image(px[15]) / (width, height)
        right[t, :, :2] = hand_image(px[16] + offsets[t]) / (width, height)
        # keep the pose wrist and elbow with the hand (arm moves with it)
        for k in (14, 16):
            pose[t, k, 0] = (px[k, 0] + offsets[t, 0]) / width
            pose[t, k, 1] = (px[k, 1] + offsets[t, 1]) / height
    return {
        "pose": pose, "pose_world": np.zeros((T, 33, 3), np.float32),
        "left_hand": left, "right_hand": right,
        "left_hand_world": np.repeat(world[None], T, 0),
        "right_hand_world": np.repeat(world[None], T, 0),
        "pose_present": np.ones(T, bool), "left_present": np.ones(T, bool),
        "right_present": np.ones(T, bool),
        "left_mp_label": np.array(["Left"] * T), "right_mp_label": np.array(["Right"] * T),
        "left_mp_score": np.ones(T, np.float32), "right_mp_score": np.ones(T, np.float32),
        "frame_indices": np.arange(T), "timestamps_ms": np.round(np.arange(T) * 1000 / fps).astype(int),
        "fps": fps, "width": width, "height": height, "source_path": "synthetic",
    }


def drop_hand(raw, hand, frames):
    raw = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    raw[f"{hand}_present"][frames] = False
    raw[f"{hand}_hand"][frames] = np.nan
    raw[f"{hand}_hand_world"][frames] = np.nan
    return raw

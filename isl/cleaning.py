"""
Landmark cleaning and body-relative normalisation.

The same function, clean_sequence(), is used for reference videos and for
future webcam attempts, so both go through identical processing.

Steps (all parameters in DEFAULT_PARAMS):
1. Convert normalised image coordinates (0-1) to pixels, so x and y have the
   same unit (the videos are 640x360, not square).
2. Reject implausible hand detections (only when the pose is available):
   a) unreachable: hand wrist further than `max_elbow_reach` x (median
      upper-arm length) from its own pose ELBOW. On all 190 videos this ratio
      has median 0.93 and 99.9th percentile 1.25.
   b) duplicate: both hand slots hold (almost) the same hand - mean landmark
      gap < `duplicate_gap_palms` palm lengths; the copy whose wrist is
      further from its own pose wrist is dropped.
   The pose WRIST is deliberately not used as the reference: in some videos
   (e.g. Good Morning/MVI_0098) MediaPipe Pose loses the fast-moving forearm
   and puts the wrist below the elbow while the hand detection is correct.
3. Fill SHORT internal gaps (<= max_gap_frames) by linear interpolation.
   Longer gaps and missing frames at the start/end stay NaN.
4. Smooth each contiguous run of valid frames with a Savitzky-Golay filter
   (fits a small polynomial in a sliding window; reduces jitter while keeping
   peaks better than a moving average). Runs shorter than the window are left
   unsmoothed. NaN frames are never touched.
5. Body coordinate system (2D):
      origin = shoulder midpoint (per frame)
      unit   = shoulder width (median over the sequence, in pixels)
      +X     = from the signer's right shoulder towards their left shoulder
      +Y     = up (perpendicular to the shoulder line)
   Hand world landmarks (metres, hand-centred, camera axes) are rotated into
   the same axes, with +Z pointing from the body towards the camera. They are
   used only for handshape and orientation, never for location.

Masks kept for each hand: detected (raw, after rejection), rejected,
interpolated, valid (= detected or interpolated). Missing values are NaN,
never 0.
"""

import numpy as np
from scipy.signal import savgol_filter

L_SHOULDER, R_SHOULDER = 11, 12
OWN_WRIST = {"left": 15, "right": 16}
OWN_ELBOW = {"left": 13, "right": 14}
OWN_SHOULDER = {"left": 11, "right": 12}
HANDS = ("left", "right")

DEFAULT_PARAMS = {
    # Hand wrist may be at most this many upper-arm lengths from its own elbow.
    # Measured on all 190 videos: median 0.93, 99.9th percentile 1.25.
    "max_elbow_reach": 1.6,
    # Two hand slots closer than this many palm lengths hold the same hand.
    # Real hand pairs were >= 1.27 apart; the missed duplicates 0.63-0.87.
    "duplicate_gap_palms": 1.0,
    # Gaps up to 5 frames (0.33 s at 15 fps) are interpolated; 623 of the
    # observed gaps were 1-4 frames, only 23 were 10+ frames.
    "max_gap_frames": 5,
    # Savitzky-Golay window (frames, odd) and polynomial order.
    "smooth_window": 5,
    "smooth_polyorder": 2,
}

# Pose landmark index permutation for left/right mirroring.
_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
          (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
POSE_MIRROR = np.arange(33)
for _a, _b in _PAIRS:
    POSE_MIRROR[_a], POSE_MIRROR[_b] = _b, _a


def runs(mask):
    """Start/end (end exclusive) of each run of True values."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def interpolate_short_gaps(values, valid, max_gap):
    """Linearly fill internal gaps of at most `max_gap` frames.

    values: (T, ...) array, valid: (T,) bool. Gaps touching the start or end
    of the sequence are never filled (nothing to interpolate towards).
    Returns (filled copy, interpolated mask)."""
    values = np.array(values, dtype=np.float64, copy=True)
    valid = np.asarray(valid, dtype=bool)
    interpolated = np.zeros(len(valid), dtype=bool)
    T = len(valid)
    for start, end in runs(~valid):
        if start == 0 or end == T or (end - start) > max_gap:
            continue
        before, after = values[start - 1], values[end]
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            continue
        # straight line from the last valid frame to the next valid frame:
        # gap frame k of (n-1) gets weight w = k/n on the "after" value
        n = end - start + 1
        for k, t in enumerate(range(start, end), 1):
            w = k / n
            values[t] = (1 - w) * before + w * after
        interpolated[start:end] = True
    return values, interpolated


def smooth_valid_runs(values, valid, window, polyorder):
    """Savitzky-Golay smoothing applied separately to each run of valid frames."""
    out = np.array(values, dtype=np.float64, copy=True)
    if not window or window < 3:
        return out
    for start, end in runs(valid):
        # smoothing across a NaN gap would invent values, so each run of
        # valid frames is filtered on its own; short runs get a smaller odd
        # window, runs under 3 frames are left as they are
        length = end - start
        w = min(window, length if length % 2 == 1 else length - 1)
        if w < 3:
            continue
        p = min(polyorder, w - 1)
        out[start:end] = savgol_filter(out[start:end], w, p, axis=0, mode="interp")
    return out


def body_frame(pose_px, pose_valid):
    """Body coordinate frame from the shoulders.

    Returns origin (T,2) = per-frame shoulder midpoint (NaN where the pose is
    invalid), scale = median shoulder width in pixels, x_axis = median unit
    vector right->left shoulder, up_axis = x_axis rotated 90 degrees upwards.
    The origin follows the body every frame; scale and axes are medians over
    the whole sequence so one noisy frame cannot rescale or tilt the frame.
    """
    T = len(pose_px)
    nan2 = np.full(2, np.nan)
    if not pose_valid.any():
        return np.full((T, 2), np.nan), np.nan, nan2, nan2
    left, right = pose_px[:, L_SHOULDER], pose_px[:, R_SHOULDER]
    widths = np.linalg.norm(left - right, axis=1)
    scale = float(np.median(widths[pose_valid]))
    directions = (left - right) / widths[:, None]
    x_axis = np.median(directions[pose_valid], axis=0)
    x_axis = x_axis / np.linalg.norm(x_axis)
    up_axis = np.array([x_axis[1], -x_axis[0]])     # image y points down
    origin = (left + right) / 2.0
    origin[~pose_valid] = np.nan
    return origin, scale, x_axis, up_axis


def to_body(points_px, origin, scale, x_axis, up_axis):
    """Pixel coordinates (T, K, 2) -> body coordinates (T, K, 2)."""
    rel = points_px - origin[:, None, :]
    return np.stack([rel @ x_axis, rel @ up_axis], axis=-1) / scale


def world_to_body(world, x_axis):
    """Rotate hand world landmarks (camera axes: x right, y down, z away from
    camera) into body axes (X signer-left, Y up, Z towards camera)."""
    a, b = x_axis
    rotation = np.array([[a, b, 0.0], [b, -a, 0.0], [0.0, 0.0, -1.0]])
    return world @ rotation.T


def _clean_pose(raw, px_scale, p):
    """Pose landmarks in pixels: mark missing frames NaN, fill short gaps,
    smooth. Returns (pose_px, detected, interpolated, valid)."""
    pose_px = raw["pose"][:, :, :2].astype(np.float64) * px_scale
    detected = (np.asarray(raw["pose_present"], dtype=bool)
                & np.isfinite(pose_px).all(axis=(1, 2)))
    pose_px[~detected] = np.nan
    pose_px, interpolated = interpolate_short_gaps(pose_px, detected, p["max_gap_frames"])
    valid = detected | interpolated
    pose_px = smooth_valid_runs(pose_px, valid, p["smooth_window"], p["smooth_polyorder"])
    return pose_px, detected, interpolated, valid


def _implausible_hands(imgs, detected, pose_px, pose_valid, p):
    """Per hand, frames whose detection is physically implausible (see module
    doc, step 2). Only judged where the pose is valid; without a pose nothing
    is rejected. Returns {hand: (T,) bool}."""
    T = len(pose_valid)
    rejected = {hand: np.zeros(T, dtype=bool) for hand in HANDS}

    # (a) unreachable from the hand's own elbow
    for hand in HANDS:
        if not pose_valid.any():
            continue
        upper_arm = np.median(np.linalg.norm(
            pose_px[pose_valid, OWN_SHOULDER[hand]] - pose_px[pose_valid, OWN_ELBOW[hand]], axis=1))
        reach = np.linalg.norm(imgs[hand][:, 0] - pose_px[:, OWN_ELBOW[hand]], axis=1)
        with np.errstate(invalid="ignore"):          # NaN comparisons are simply False
            rejected[hand] |= detected[hand] & pose_valid & (reach > p["max_elbow_reach"] * upper_arm)

    # (b) both slots hold the same hand: drop the copy further from its own pose wrist
    both = detected["left"] & detected["right"]
    if both.any():
        a, b = imgs["left"], imgs["right"]
        with np.errstate(invalid="ignore"):
            palm = (np.linalg.norm(a[:, 9] - a[:, 0], axis=1) + np.linalg.norm(b[:, 9] - b[:, 0], axis=1)) / 2
            dup = both & (np.linalg.norm(a - b, axis=2).mean(axis=1) < p["duplicate_gap_palms"] * palm)
            gap_l = np.linalg.norm(a[:, 0] - pose_px[:, OWN_WRIST["left"]], axis=1)
            gap_r = np.linalg.norm(b[:, 0] - pose_px[:, OWN_WRIST["right"]], axis=1)
        dup &= pose_valid
        rejected["left"] |= dup & (gap_l > gap_r)
        rejected["right"] |= dup & (gap_r >= gap_l)     # tie -> the right slot is dropped
    return rejected


def _clean_hand(img, world, detected, p):
    """Missing/rejected frames -> NaN, then fill short gaps and smooth, for both
    the image (pixel) and world (metres) landmarks with the same masks.
    Returns (img, world, interpolated, valid)."""
    img = img.copy()
    world = world.copy()
    img[~detected] = np.nan
    world[~detected] = np.nan
    img, interpolated = interpolate_short_gaps(img, detected, p["max_gap_frames"])
    world, _ = interpolate_short_gaps(world, detected, p["max_gap_frames"])
    valid = detected | interpolated
    img = smooth_valid_runs(img, valid, p["smooth_window"], p["smooth_polyorder"])
    world = smooth_valid_runs(world, valid, p["smooth_window"], p["smooth_polyorder"])
    return img, world, interpolated, valid


REFERENCE_FPS = 15.0      # the frame-count defaults above were set at this frame rate


def frame_params_for_fps(fps, ref_fps=REFERENCE_FPS):
    """Frame-count defaults scaled to keep the same DURATION at another frame
    rate (25 fps re-run). Identity at 15 fps, so all 15 fps results are unchanged."""
    if abs(float(fps) - ref_fps) < 0.01:
        return {}
    k = float(fps) / ref_fps
    w = int(round(DEFAULT_PARAMS["smooth_window"] * k))
    return {"max_gap_frames": int(round(DEFAULT_PARAMS["max_gap_frames"] * k)),
            "smooth_window": w if w % 2 else w + 1}


def clean_sequence(raw, params=None):
    """Clean one landmark sequence (dict from landmarks_io.load_landmarks).

    Used identically for reference videos and learner attempts
    (isl.pipeline.process). Returns a "clean" dict with, per hand:
    <hand>_px (T,21,2) pixels, <hand>_body (T,21,2) body coordinates,
    <hand>_world_body (T,21,3) metres in body axes, <hand>_palm_px (T,),
    and masks <hand>_detected / _rejected / _interpolated / _valid;
    plus pose_px, pose_body, pose masks, body frame (origin, scale, axes),
    T, fps, width, height, frame_indices, timestamps_ms and the params used.
    """
    p = dict(DEFAULT_PARAMS, **frame_params_for_fps(raw["fps"]), **(params or {}))
    width, height = int(raw["width"]), int(raw["height"])
    fps = float(raw["fps"])
    px_scale = np.array([width, height], dtype=np.float64)   # 0-1 coordinates -> pixels
    T = raw["pose"].shape[0]

    pose_px, pose_detected, pose_interp, pose_valid = _clean_pose(raw, px_scale, p)
    origin, scale, x_axis, up_axis = body_frame(pose_px, pose_valid)

    out = {
        "T": T, "fps": fps, "width": width, "height": height,
        "frame_indices": np.asarray(raw["frame_indices"]),
        "timestamps_ms": np.asarray(raw["timestamps_ms"]),
        "pose_px": pose_px,
        "pose_body": to_body(pose_px, origin, scale, x_axis, up_axis),
        "pose_detected": pose_detected, "pose_interpolated": pose_interp,
        "pose_valid": pose_valid,
        "body_origin_px": origin, "body_scale_px": scale,
        "body_x_axis": x_axis, "body_up_axis": up_axis,
        "mirrored": False, "params": p,
    }

    # ---- hands: raw detections -> plausibility checks -> gap fill + smoothing ----
    imgs, worlds, raw_detected = {}, {}, {}
    for hand in HANDS:
        imgs[hand] = raw[f"{hand}_hand"][:, :, :2].astype(np.float64) * px_scale
        worlds[hand] = raw[f"{hand}_hand_world"].astype(np.float64)
        raw_detected[hand] = (np.asarray(raw[f"{hand}_present"], dtype=bool)
                              & np.isfinite(imgs[hand]).all(axis=(1, 2))
                              & np.isfinite(worlds[hand]).all(axis=(1, 2)))
    rejected_all = _implausible_hands(imgs, raw_detected, pose_px, pose_valid, p)

    for hand in HANDS:
        rejected = rejected_all[hand]
        detected = raw_detected[hand] & ~rejected
        img, world, interp, valid = _clean_hand(imgs[hand], worlds[hand], detected, p)

        out[f"{hand}_px"] = img
        out[f"{hand}_body"] = to_body(img, origin, scale, x_axis, up_axis)
        out[f"{hand}_world_body"] = (world_to_body(world, x_axis)
                                     if np.isfinite(x_axis).all() else np.full_like(world, np.nan))
        out[f"{hand}_palm_px"] = np.linalg.norm(img[:, 9] - img[:, 0], axis=1)
        out[f"{hand}_detected"] = detected
        out[f"{hand}_rejected"] = rejected
        out[f"{hand}_interpolated"] = interp
        out[f"{hand}_valid"] = valid
    return out


def mirror_clean(clean):
    """Mirror a cleaned sequence left<->right (e.g. for a left-handed signer).

    Swaps the hand slots, swaps paired pose landmarks and negates the body X
    axis. Not applied automatically anywhere in the pipeline."""
    m = dict(clean)
    m["pose_body"] = clean["pose_body"][:, POSE_MIRROR] * np.array([-1.0, 1.0])
    m["pose_px"] = clean["pose_px"][:, POSE_MIRROR]
    for src, dst in (("left", "right"), ("right", "left")):
        m[f"{dst}_body"] = clean[f"{src}_body"] * np.array([-1.0, 1.0])
        m[f"{dst}_world_body"] = clean[f"{src}_world_body"] * np.array([-1.0, 1.0, 1.0])
        for key in ("px", "palm_px", "detected", "rejected", "interpolated", "valid"):
            m[f"{dst}_{key}"] = clean[f"{src}_{key}"]
    m["mirrored"] = not clean.get("mirrored", False)
    return m

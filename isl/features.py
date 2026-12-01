"""
Per-frame feature groups computed from a cleaned sequence (isl.cleaning).

Every group is computed separately for the signer's LEFT and RIGHT hand
(anatomical sides, decided by the pose wrists). Each group has its own
(T,) validity mask; invalid frames are NaN.

A. HANDSHAPE (29 values) - from hand world landmarks (3D, metres).
   Invariant to where the hand is, to camera distance (ratios / angles) and
   to hand rotation. Mirror-invariant, so left and right hands are comparable.
     15 flexion angles  (deg, 0 = straight): 3 joints x 5 fingers
      4 spread angles   (deg) between neighbouring fingers
      4 thumb-tip to finger-tip distances / palm length
      5 finger-tip to wrist distances    / palm length
      1 palm width (index MCP - pinky MCP) / palm length
   palm length = wrist -> middle-finger MCP distance.

B. LOCATION (7 values) - body coordinates, unit = shoulder width.
     palm_x, palm_y   palm centre (mean of wrist + 4 MCPs)
     distances from palm centre to: forehead_est, nose, mouth, chin_est,
     chest_est. nose = pose landmark 0, mouth = midpoint of 9/10.
     MediaPipe Pose has no forehead/chin/chest landmark, so these are
     ESTIMATES: forehead = eye-mid + (eye-mid - mouth); chin = mouth +
     0.6*(mouth - eye-mid); chest = 0.6 shoulder widths below shoulder mid.

C. MOVEMENT (9 values per frame + per-sequence summary) - body coordinates.
     x, y, dx, dy (displacement from previous frame), vx, vy (shoulder
     widths per second), speed, dir_x, dir_y (unit direction; NaN when
     speed < min_direction_speed, because direction of a still hand is noise)
   Summary: path_length, net_displacement, active_duration_s,
            mean_speed, peak_speed, valid_fraction.
   NOTE: the summary is computed over ALL valid frames of the video (rest
   included), not over the segmented active range. Its "active_duration_s"
   is the time between the first and last valid palm frame; it is NOT the
   same as descriptors.hand_descriptors()["active_duration_s"], which is the
   length of the segmented active range. The name is kept because it is
   stored in the feature files.
   hand_distance: palm-centre distance between the two hands (shoulder widths).

D. ORIENTATION (6 values) - body axes (X signer-left, Y up, Z to camera).
     palm normal (unit vector out of the palm) and finger direction
     (unit vector wrist -> middle MCP).
   Marked unreliable (NaN) when the palm triangle is nearly degenerate, the
   3D palm size is implausible, or the hand is tiny in the image. Depth (Z)
   from a single camera is the least reliable part.
"""

import numpy as np

from .cleaning import HANDS

FEATURE_VERSION = 1
PALM_POINTS = [0, 5, 9, 13, 17]
FINGERS = {
    "thumb": ([0, 1, 2, 3, 4], ["cmc", "mcp", "ip"]),
    "index": ([0, 5, 6, 7, 8], ["mcp", "pip", "dip"]),
    "middle": ([0, 9, 10, 11, 12], ["mcp", "pip", "dip"]),
    "ring": ([0, 13, 14, 15, 16], ["mcp", "pip", "dip"]),
    "pinky": ([0, 17, 18, 19, 20], ["mcp", "pip", "dip"]),
}
SPREAD_PAIRS = [("thumb_index", (2, 4), (5, 6)), ("index_middle", (5, 6), (9, 10)),
                ("middle_ring", (9, 10), (13, 14)), ("ring_pinky", (13, 14), (17, 18))]
TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

HANDSHAPE_NAMES = (
    [f"{f}_{j}_flex_deg" for f, (_, joints) in FINGERS.items() for j in joints]
    + [f"{name}_spread_deg" for name, _, _ in SPREAD_PAIRS]
    + [f"thumb_tip_to_{f}_tip" for f in ("index", "middle", "ring", "pinky")]
    + [f"{f}_tip_to_wrist" for f in TIPS]
    + ["palm_width_ratio"]
)
LOCATION_NAMES = ["palm_x", "palm_y", "dist_forehead_est", "dist_nose", "dist_mouth",
                  "dist_chin_est", "dist_chest_est"]
MOVEMENT_NAMES = ["x", "y", "dx", "dy", "vx", "vy", "speed", "dir_x", "dir_y"]
MOVEMENT_SUMMARY_NAMES = ["path_length", "net_displacement", "active_duration_s",
                          "mean_speed", "peak_speed", "valid_fraction"]
ORIENTATION_NAMES = ["normal_x", "normal_y", "normal_z", "finger_x", "finger_y", "finger_z"]

DEFAULT_FEATURE_PARAMS = {
    "min_direction_speed": 0.3,       # shoulder widths / s
    "min_palm_sine": 0.2,             # sin(angle) between wrist->index & wrist->pinky MCP
    "palm_length_m": (0.04, 0.20),    # plausible 3D wrist->middle MCP length
    "min_palm_px": 8.0,               # hand too small in the image below this
}


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def _angle_deg(u, v):
    cos = np.sum(_unit(u) * _unit(v), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def handshape_features(world):
    """world: (T, 21, 3) -> (T, 29)."""
    P = world
    cols = []
    for chain, _ in FINGERS.values():
        for k in range(1, 4):
            cols.append(_angle_deg(P[:, chain[k]] - P[:, chain[k - 1]],
                                   P[:, chain[k + 1]] - P[:, chain[k]]))
    for _, (a0, a1), (b0, b1) in SPREAD_PAIRS:
        cols.append(_angle_deg(P[:, a1] - P[:, a0], P[:, b1] - P[:, b0]))
    palm = np.linalg.norm(P[:, 9] - P[:, 0], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        for f in ("index", "middle", "ring", "pinky"):
            cols.append(np.linalg.norm(P[:, 4] - P[:, TIPS[f]], axis=-1) / palm)
        for tip in TIPS.values():
            cols.append(np.linalg.norm(P[:, tip] - P[:, 0], axis=-1) / palm)
        cols.append(np.linalg.norm(P[:, 5] - P[:, 17], axis=-1) / palm)
    return np.stack(cols, axis=-1)


def face_points(pose_body):
    """Reference points on the body in body coordinates, each (T, 2)."""
    eye_mid = (pose_body[:, 2] + pose_body[:, 5]) / 2
    mouth = (pose_body[:, 9] + pose_body[:, 10]) / 2
    nose = pose_body[:, 0]
    chest = np.zeros_like(nose)
    chest[:, 1] = -0.6
    chest[~np.isfinite(nose).all(axis=1)] = np.nan
    return {
        "forehead_est": eye_mid + (eye_mid - mouth),
        "nose": nose,
        "mouth": mouth,
        "chin_est": mouth + 0.6 * (mouth - eye_mid),
        "chest_est": chest,
    }


def _velocity(pos, valid, fps):
    """Central differences inside each run of valid frames (units / s)."""
    from .cleaning import runs
    vel = np.full_like(pos, np.nan)
    for s, e in runs(valid):
        if e - s >= 2:
            vel[s:e] = np.gradient(pos[s:e], axis=0) * fps
    return vel


def movement_features(pos, valid, fps, min_direction_speed):
    """Per-frame movement features of one palm trajectory, plus a summary.

    pos: (T, 2) palm centre in body coordinates (NaN where invalid);
    valid: (T,) bool. Returns (feats (T, 9) in MOVEMENT_NAMES order,
    summary (6,) in MOVEMENT_SUMMARY_NAMES order).
    dx/dy need two consecutive valid frames; velocity uses central
    differences inside each valid run only (never across a gap), so a gap
    produces NaN rather than a fake jump.
    """
    T = len(pos)
    disp = np.full((T, 2), np.nan)
    both = valid[1:] & valid[:-1]
    disp[1:][both] = (pos[1:] - pos[:-1])[both]
    vel = _velocity(pos, valid, fps)
    speed = np.linalg.norm(vel, axis=1)
    direction = np.full((T, 2), np.nan)
    with np.errstate(invalid="ignore"):
        moving = speed >= min_direction_speed
    direction[moving] = vel[moving] / speed[moving, None]
    feats = np.column_stack([pos, disp, vel, speed, direction])

    steps = np.linalg.norm(disp, axis=1)
    idx = np.where(valid)[0]
    if len(idx):
        net = float(np.linalg.norm(pos[idx[-1]] - pos[idx[0]]))
        active = (idx[-1] - idx[0]) / fps
    else:
        net, active = np.nan, 0.0
    finite_speed = speed[np.isfinite(speed)]
    summary = np.array([
        np.nansum(steps) if np.isfinite(steps).any() else np.nan,
        net, active,
        finite_speed.mean() if finite_speed.size else np.nan,
        finite_speed.max() if finite_speed.size else np.nan,
        valid.mean() if T else 0.0,
    ])
    return feats, summary


def orientation_features(world_body, hand, palm_px, valid, params):
    """Palm normal + finger direction in body axes; unreliable frames -> NaN."""
    P = world_body
    to_index = P[:, 5] - P[:, 0]
    to_pinky = P[:, 17] - P[:, 0]
    cross = np.cross(to_index, to_pinky) if hand == "right" else np.cross(to_pinky, to_index)
    with np.errstate(invalid="ignore", divide="ignore"):
        sine = np.linalg.norm(cross, axis=1) / (np.linalg.norm(to_index, axis=1)
                                                * np.linalg.norm(to_pinky, axis=1))
        palm_m = np.linalg.norm(P[:, 9] - P[:, 0], axis=1)
        lo, hi = params["palm_length_m"]
        reliable = (valid & (sine >= params["min_palm_sine"]) & (palm_m >= lo) & (palm_m <= hi)
                    & (palm_px >= params["min_palm_px"]))
    feats = np.column_stack([_unit(cross), _unit(P[:, 9] - P[:, 0])])
    feats[~reliable] = np.nan
    return feats, reliable


def compute_features(clean, params=None):
    """Return a dict of feature arrays for both hands (see module docstring)."""
    p = dict(DEFAULT_FEATURE_PARAMS, **(params or {}))
    fps = clean["fps"]
    pose_valid = clean["pose_valid"]
    faces = face_points(clean["pose_body"])
    out = {"feature_version": FEATURE_VERSION, "feature_params": p}
    palms = {}

    for hand in HANDS:
        valid = clean[f"{hand}_valid"]

        hs = handshape_features(clean[f"{hand}_world_body"])
        hs_valid = valid & np.isfinite(hs).all(axis=1)
        hs[~hs_valid] = np.nan

        palm = clean[f"{hand}_body"][:, PALM_POINTS].mean(axis=1)
        loc_valid = valid & pose_valid & np.isfinite(palm).all(axis=1)
        palm[~loc_valid] = np.nan
        dists = [np.linalg.norm(palm - faces[k], axis=1)
                 for k in ("forehead_est", "nose", "mouth", "chin_est", "chest_est")]
        loc = np.column_stack([palm] + dists)
        palms[hand] = (palm, loc_valid)

        mov, summary = movement_features(palm, loc_valid, fps, p["min_direction_speed"])

        ori, ori_valid = orientation_features(clean[f"{hand}_world_body"], hand,
                                              clean[f"{hand}_palm_px"], valid, p)

        out.update({
            f"handshape_{hand}": hs, f"handshape_{hand}_valid": hs_valid,
            f"location_{hand}": loc, f"location_{hand}_valid": loc_valid,
            f"movement_{hand}": mov, f"movement_{hand}_valid": loc_valid,
            f"movement_summary_{hand}": summary,
            f"orientation_{hand}": ori, f"orientation_{hand}_valid": ori_valid,
        })

    both = palms["left"][1] & palms["right"][1]
    hand_distance = np.full(clean["T"], np.nan)
    hand_distance[both] = np.linalg.norm(palms["left"][0] - palms["right"][0], axis=1)[both]
    out["hand_distance"] = hand_distance
    out["hand_distance_valid"] = both
    return out


NAMES = {
    "handshape_names": HANDSHAPE_NAMES,
    "location_names": LOCATION_NAMES,
    "movement_names": MOVEMENT_NAMES,
    "movement_summary_names": MOVEMENT_SUMMARY_NAMES,
    "orientation_names": ORIENTATION_NAMES,
}

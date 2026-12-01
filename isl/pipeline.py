"""
One entry point used for references AND learner attempts:

    raw landmarks -> clean_sequence -> compute_features -> segment_hand (x2)

plus saving/loading of the feature file format (documented in
features/README.md, written by scripts/extract_features.py).
"""

import json
from pathlib import Path

import numpy as np

from .cleaning import HANDS, clean_sequence
from .features import NAMES, compute_features
from .segmentation import segment_hand, summarise

META_FIELDS = ["source_path", "sign_id", "sign_name", "sign_folder"]


def process(raw, clean_params=None, feature_params=None, seg_params=None):
    clean = clean_sequence(raw, clean_params)
    feats = compute_features(clean, feature_params)
    segs = {}
    for hand in HANDS:
        segs[hand] = segment_hand(feats[f"movement_{hand}"], feats[f"movement_{hand}_valid"],
                                  clean["fps"], clean["timestamps_ms"], seg_params)
    return clean, feats, segs


def to_arrays(raw, clean, feats, segs):
    """Flatten everything worth keeping into npz-compatible arrays."""
    arrays = {k: v for k, v in feats.items() if isinstance(v, np.ndarray)}
    arrays.update({k: np.array(v) for k, v in NAMES.items()})
    for hand in HANDS:
        for key in ("detected", "rejected", "interpolated", "valid"):
            arrays[f"{hand}_{key}"] = clean[f"{hand}_{key}"]
        arrays[f"segment_labels_{hand}"] = segs[hand]["labels"]
        ar = segs[hand]["active_range"]
        arrays[f"active_range_{hand}"] = np.array(ar if ar else (-1, -1), dtype=np.int32)
    arrays["pose_valid"] = clean["pose_valid"]
    arrays["frame_indices"] = clean["frame_indices"]
    arrays["timestamps_ms"] = clean["timestamps_ms"]
    arrays["fps"] = np.array(clean["fps"])
    arrays["frame_count"] = np.array(clean["T"])
    arrays["body_scale_px"] = np.array(clean["body_scale_px"])
    for k in META_FIELDS:
        arrays[k] = np.array(str(raw.get(k, "")))
    arrays["feature_version"] = np.array(feats["feature_version"])
    arrays["params_json"] = np.array(json.dumps({
        "cleaning": clean["params"], "features": feats["feature_params"],
        "segmentation": segs["left"]["params"]}))
    return arrays


def save_features(path, arrays, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (use overwrite=True)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def seg_from_arrays(F, hand):
    ar = tuple(int(x) for x in F[f"active_range_{hand}"])
    return {"labels": F[f"segment_labels_{hand}"], "active_range": None if ar[0] < 0 else ar}


def segment_summary(segs):
    return {hand: summarise(segs[hand]) for hand in HANDS}

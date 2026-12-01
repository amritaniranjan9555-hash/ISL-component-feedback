"""
Movement measure v3: speed-invariant, DTW-based (hybrid DTW + TCN design,
docs/HYBRID_DTW_TCN.md). Movement is judged by this module, not by the TCN.

Why (v2, isl/movement_measure.py, failed its acceptance check): v2 re-cut the
main movement segment in every attempt with speed thresholds, so the segment
moved when the signer was faster or slower, and it included the movement
DURATION. Result: 54% of correct time-warped clips scored as errors.

v3:
  1. The main movement segment is cut ONCE, on the reference clip
     (isl.synthetic.movement_segment, the same segment the perturbations act on).
  2. The attempt is aligned to the reference with DTW on the dominant hand's
     handshape + location + orientation features (NOT movement: a movement
     error must not steer the alignment; NOT speed). Each feature is divided by
     an alignment scale fitted on TRAINING clips only.
  3. The attempt's main movement is RE-TIMED onto the reference segment's
     timeline: per reference frame, the mean palm position of the attempt
     frames aligned to it (retimed_path). This is the "DTW handles speed" step.
  4. Descriptors of the palm (x, y) path in each segment, none time-based:
        extent  4 x std of the positions along their first principal axis (sw)
                (a std, not max - min: robust when a short segment drops a frame)
        path    sum of frame-to-frame palm steps (sw), on the attempt's own
                frames (speed-free by itself; detects repetitions)
        shape   the centred path divided by its RMS radius (scale-free)
  5. Effect of attempt vs reference, in units of natural spread:
        extent, path  |log ratio| / MAD of log value over the sign's training clips
        shape         DTW distance / median DTW distance of the training clips
                      to their medoid (the same "median deviation from the
                      centre" idea as the MAD)
     effect = max of the three.
  6. Not measurable (None, never 0) when the reference's segment has fewer than
     MIN_REF_FRAMES valid frames or the mapped attempt segment fewer than
     MIN_ATT_FRAMES. At 15 fps the median main movement is only 5 frames; below
     that, "faster" and "smaller" cannot be told apart (docs/HYBRID_DTW_TCN.md).
"""

import math

import numpy as np

from .dtw import dtw_cost_matrix, euclidean
from .features_v2 import FEATURE_NAMES_V2
from .movement_measure import active_range_from_labels
from .synthetic import movement_segment

MIN_REF_FRAMES = 5
MIN_ATT_FRAMES = 5
ALIGN_WINDOW = 0.3
LOG_SPREAD_FLOOR = 0.05
DESCRIPTORS = ("extent", "path", "shape")
ALIGN_COLS = [i for i, n in enumerate(FEATURE_NAMES_V2)
              if n.startswith("dominant.") and ".movement." not in n]
_PXY = [FEATURE_NAMES_V2.index("dominant.location.palm_x"), FEATURE_NAMES_V2.index("dominant.location.palm_y")]
_SPEED = FEATURE_NAMES_V2.index("dominant.movement.speed")


# ----------------------------------------------------------------------------
# segments and alignment
# ----------------------------------------------------------------------------

def reference_segment(X, labels):
    """(s, e) main movement of a reference clip, or None."""
    ar = active_range_from_labels(labels)
    if ar is None:
        return None
    s, e, _ = movement_segment(labels, ar, np.asarray(X)[:, _SPEED])
    return int(s), int(e)


def fit_align_scale(clips_X):
    """Per-feature std of the alignment features over TRAINING clips."""
    A = np.concatenate([np.asarray(X)[:, ALIGN_COLS] for X in clips_X]).astype(np.float64)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(A, axis=0)
    return np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)


def align(Xa, Xr, align_scale, window=ALIGN_WINDOW):
    """DTW path (original frame indices, (L, 2) = (attempt, reference)) on the
    alignment features; frames with any missing alignment feature are skipped.
    None if fewer than 4 valid frames on either side or no path."""
    A = np.asarray(Xa, np.float64)[:, ALIGN_COLS] / align_scale
    B = np.asarray(Xr, np.float64)[:, ALIGN_COLS] / align_scale
    ia, ib = np.where(np.isfinite(A).all(1))[0], np.where(np.isfinite(B).all(1))[0]
    if len(ia) < 4 or len(ib) < 4:
        return None
    _, path = dtw_cost_matrix(euclidean(A[ia], B[ib]), window)
    if path is None:
        return None
    return np.column_stack([ia[path[:, 0]], ib[path[:, 1]]])


def retimed_path(Xa, path, ref_seg, min_frames=None):
    """The attempt's palm path RE-TIMED onto the reference segment's timeline:
    for every reference frame j in the segment, the mean palm position of the
    attempt frames DTW-aligned to j. Both paths then have one point per
    reference frame, whatever the attempt's speed (iteration 8: the plain
    mapped range picked up repeated hold frames at the segment ends when the
    attempt was slower). None if fewer than `min_frames` DISTINCT attempt frames
    with a valid palm position fall in the segment."""
    min_frames = MIN_ATT_FRAMES if min_frames is None else min_frames
    if path is None or ref_seg is None:
        return None
    P = np.asarray(Xa, np.float64)[:, _PXY]
    pts, used = [], set()
    for j in range(ref_seg[0], ref_seg[1] + 1):
        rows = [i for i in path[path[:, 1] == j, 0] if np.isfinite(P[i]).all()]
        if rows:
            pts.append(P[rows].mean(0))
            used.update(rows)
    return np.array(pts) if len(used) >= min_frames and len(pts) >= 3 else None


def attempt_descriptors(Xa, Xr, ref_seg, align_scale):
    """extent + shape from the RE-TIMED path (speed removed); path length from
    the attempt's OWN frames in the mapped range (iteration 9: re-timing
    averages a repeated movement away; path length is speed-free by itself,
    since frames without motion add nothing, and it is what sees a repetition)."""
    path = align(Xa, Xr, align_scale)
    d = descriptors(retimed_path(Xa, path, ref_seg))
    own = segment_path(Xa, mapped_segment(path, ref_seg), MIN_ATT_FRAMES)
    if d is None or own is None:
        return None
    d["path"] = float(np.linalg.norm(np.diff(own, axis=0), axis=1).sum())
    return d


def mapped_segment(path, ref_seg):
    """Attempt frames aligned to the reference segment -> (s, e) or None."""
    if path is None or ref_seg is None:
        return None
    sel = path[(path[:, 1] >= ref_seg[0]) & (path[:, 1] <= ref_seg[1]), 0]
    return (int(sel.min()), int(sel.max())) if len(sel) else None


# ----------------------------------------------------------------------------
# descriptors, spread, effect
# ----------------------------------------------------------------------------

def segment_path(X, seg, min_frames):
    if seg is None:
        return None
    P = np.asarray(X, np.float64)[seg[0]:seg[1] + 1][:, _PXY]
    P = P[np.isfinite(P).all(1)]
    return P if len(P) >= min_frames else None


def descriptors(P):
    if P is None:
        return None
    C = P - P.mean(0)
    _, _, vt = np.linalg.svd(C, full_matrices=False)
    rms = float(np.sqrt((C ** 2).sum(1).mean()))
    return {"extent": float(4.0 * (C @ vt[0]).std()),
            "path": float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()),
            "shape": C / max(rms, 1e-3), "n_frames": int(len(P))}


def shape_distance(a, b, window=ALIGN_WINDOW):
    total, path = dtw_cost_matrix(euclidean(a["shape"], b["shape"]), window)
    return float(total / len(path))


def _log(v):
    return math.log(max(v, 1e-3))


def reference_descriptors(X, labels):
    """Descriptors of a reference clip's own main movement (None if < MIN_REF_FRAMES)."""
    return descriptors(segment_path(X, reference_segment(X, labels), MIN_REF_FRAMES))


def fit_spread(ref_descs):
    """Natural spread from the descriptors of one sign's TRAINING clips."""
    ds = [d for d in ref_descs if d is not None]
    if len(ds) < 3:
        return None
    out = {"n_clips": len(ds)}
    for k in ("extent", "path"):
        v = np.array([_log(d[k]) for d in ds])
        out[k] = max(float(np.median(np.abs(v - np.median(v)))), LOG_SPREAD_FLOOR)
    D = np.array([[shape_distance(a, b) for b in ds] for a in ds])
    med = int(np.argmin(D.sum(1)))
    out["shape"] = max(float(np.median(np.delete(D[med], med))), 1e-3)
    return out


def effect(ref_desc, att_desc, spread):
    """(max effect, {descriptor: effect}) or (None, {}) if not measurable."""
    if ref_desc is None or att_desc is None or spread is None:
        return None, {}
    parts = {k: abs(_log(att_desc[k]) - _log(ref_desc[k])) / spread[k] for k in ("extent", "path")}
    parts["shape"] = shape_distance(att_desc, ref_desc) / spread["shape"]
    return float(max(parts.values())), parts


class MovementScorer:
    """Reference-based movement score for a NEW attempt (no source clip):
    score = median over the sign's training reference clips of the v3 effect
    (attempt vs that reference). Not measurable if fewer than MIN_REFS
    references give a value. The flag threshold `tau` is set from validation
    clips by the caller (fit_threshold), never from test clips."""
    MIN_REFS = 3

    def __init__(self, refs, align_scale, spread):
        # refs: list of (X, labels); only references with a measurable segment are kept
        self.align_scale, self.spread = align_scale, spread
        self.refs = []
        for X, labels in refs:
            seg = reference_segment(X, labels)
            d = descriptors(segment_path(X, seg, MIN_REF_FRAMES))
            if d is not None:
                self.refs.append((np.asarray(X), seg, d))
        self.tau = None

    def score(self, Xa):
        if self.spread is None or len(self.refs) < self.MIN_REFS:
            return None
        vals = []
        for Xr, seg, d in self.refs:
            e, _ = effect(d, attempt_descriptors(Xa, Xr, seg, self.align_scale), self.spread)
            if e is not None:
                vals.append(e)
        return float(np.median(vals)) if len(vals) >= self.MIN_REFS else None

    def flag(self, score):
        return bool(score is not None and self.tau is not None and score > self.tau)


def fit_threshold(val_scores, max_false_alarm=0.05):
    """tau such that score > tau flags <= max_false_alarm of the VALIDATION
    correct clips' measurable scores."""
    v = np.sort([s for s in val_scores if s is not None])
    if not len(v):
        return None
    k = int(np.floor(len(v) * (1 - max_false_alarm)))
    return float(v[min(k, len(v) - 1)]) + 1e-9


def attempt_vs_reference(Xa, Xr, labels_r, spread, align_scale, ref_desc=None):
    """Full v3 measure of one attempt against one reference clip."""
    ref_seg = reference_segment(Xr, labels_r)
    ref_desc = ref_desc if ref_desc is not None else descriptors(segment_path(Xr, ref_seg, MIN_REF_FRAMES))
    if ref_desc is None:
        return None, {}
    return effect(ref_desc, attempt_descriptors(Xa, Xr, ref_seg, align_scale), spread)

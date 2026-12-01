"""
DTW re-timing of TCN inputs (tcn_v4, hybrid DTW + TCN; docs/HYBRID_DTW_TCN.md section 4).

Every sample is aligned with DTW to its sign's TEMPLATE and resampled onto the
template's timeline, so the network sees every attempt at the template's
length and phase whatever the signer's speed or pauses.

  template   per sign and fold: the medoid of the fold's REAL TRAINING clips
             (smallest summed DTW distance to the others)
  alignment  dominant handshape + location + orientation (NOT movement, NOT
             speed), in the fold's normalised units (training scaler), on
             frames where all three dominant groups are present; band 0.3
  resample   template frame j <- mean of the attempt frames aligned to j, per
             feature group over frames where that group is present (mask =
             any present); template frames left without a partner (missing
             in the template) take the nearest attempt frame by interpolating
             the path. frame labels: max over the aligned frames
  fallback   if either side has < MIN_FRAMES alignable frames: linear
             resampling to the template length (counted, reported)

Velocity (movement) columns are averaged like the others; they keep the
attempt's speed scale. The movement head is not trained in v4 (movement is
judged by isl.movement_dtw), so this only matters for the sign-match head.
"""

import numpy as np

from ..dtw import dtw_cost_matrix
from ..features_v2 import MASK_NAMES_V2, FEATURE_NAMES_V2, group_slices

WINDOW = 0.3
MIN_FRAMES = 4
ALIGN_GROUPS = [MASK_NAMES_V2.index(f"dominant.{c}") for c in ("handshape", "location", "orientation")]
ALIGN_COLS = [i for i, n in enumerate(FEATURE_NAMES_V2)
              if n.startswith("dominant.") and ".movement." not in n]


def _sqeuclid_rms(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).mean(-1))


def alignable(M):
    return np.asarray(M)[:, ALIGN_GROUPS].all(axis=1)


def align_path(Xa, Ma, Xt, Mt, window=WINDOW):
    """DTW path (L, 2) of ORIGINAL indices (attempt, template), or None."""
    ia, it = np.flatnonzero(alignable(Ma)), np.flatnonzero(alignable(Mt))
    if len(ia) < MIN_FRAMES or len(it) < MIN_FRAMES:
        return None
    cost = _sqeuclid_rms(np.asarray(Xa)[ia][:, ALIGN_COLS], np.asarray(Xt)[it][:, ALIGN_COLS])
    total, path = dtw_cost_matrix(cost, window)
    if path is None:
        return None
    return np.column_stack([ia[path[:, 0]], it[path[:, 1]]])


def dtw_distance(Xa, Ma, Xt, Mt):
    ia, it = np.flatnonzero(alignable(Ma)), np.flatnonzero(alignable(Mt))
    if len(ia) < MIN_FRAMES or len(it) < MIN_FRAMES:
        return np.inf
    cost = _sqeuclid_rms(np.asarray(Xa)[ia][:, ALIGN_COLS], np.asarray(Xt)[it][:, ALIGN_COLS])
    total, path = dtw_cost_matrix(cost, WINDOW)
    return np.inf if path is None else total / len(path)


def frame_map(path, T_att, T_tpl):
    """For each template frame j: the list of attempt frames mapped to it.
    Unmapped template frames get the nearest attempt frame by interpolating
    the path's (template -> mean attempt index) function."""
    groups = [[] for _ in range(T_tpl)]
    for a, t in path:
        groups[t].append(int(a))
    known = np.array([j for j in range(T_tpl) if groups[j]])
    means = np.array([np.mean(groups[j]) for j in known])
    for j in range(T_tpl):
        if not groups[j]:
            groups[j] = [int(np.clip(round(float(np.interp(j, known, means))), 0, T_att - 1))]
    return groups


def linear_map(T_att, T_tpl):
    idx = np.round(np.linspace(0, T_att - 1, T_tpl)).astype(int)
    return [[int(i)] for i in idx]


def resample(X, M, groups, frame_y=None):
    """Average X per feature group over present frames of each template frame."""
    T = len(groups)
    Xo = np.zeros((T, X.shape[1]), np.float32)
    Mo = np.zeros((T, M.shape[1]), bool)
    for j, rows in enumerate(groups):
        rows = np.asarray(rows)
        for g, sl in group_slices():
            ok = rows[M[rows, g]]
            if len(ok):
                Xo[j, sl] = X[ok, sl].mean(0)
                Mo[j, g] = True
    fy = None
    if frame_y is not None:
        fy = np.stack([frame_y[np.asarray(r)].max(0) for r in groups]).astype(np.float32)
    return Xo, Mo, fy


def build_templates(train_items, n_signs):
    """{sign index: {"X", "M", "source"}} = medoid of the REAL training clips."""
    out = {}
    for s in range(n_signs):
        real = [it for it in train_items if it["real"] and it["sign"] == s]
        if not real:
            continue
        D = np.array([[0.0 if i == j else dtw_distance(a["X"], a["M"], b["X"], b["M"])
                       for j, b in enumerate(real)] for i, a in enumerate(real)])
        D[~np.isfinite(D)] = 1e6
        k = int(np.argmin(D.sum(1)))
        out[s] = {"X": real[k]["X"].copy(), "M": real[k]["M"].copy(), "source": real[k]["source"]}
    return out


def retime_item(item, template, target_sign=None):
    """New item on the template's timeline (+ 'retime' = 'dtw' or 'linear')."""
    X, M = item["X"], item["M"]
    Tt = len(template["X"])
    path = align_path(X, M, template["X"], template["M"])
    groups = frame_map(path, len(X), Tt) if path is not None else linear_map(len(X), Tt)
    Xo, Mo, fy = resample(X, M, groups, item.get("frame_y"))
    out = dict(item)
    out.update(X=Xo, M=Mo, frame_y=fy, retime="dtw" if path is not None else "linear")
    return out


def retime_fold(fold_data):
    """Re-time train/val/test items of one fold IN PLACE to their OWN sign's
    template. Each item keeps its original arrays ("_orig") and a reference to
    the fold's templates ("_templates"), so that isl.model.data.present() can
    re-time it to the TARGET sign's template when it is presented as another
    sign (sign-match). Without that, the template length would reveal the true
    sign during training, while at inference every attempt is re-timed to the
    claimed sign's template."""
    tpl = build_templates(fold_data["train"], len(fold_data["signs"]))
    counts = {}
    for split in ("train", "val", "test"):
        new = []
        for it in fold_data[split]:
            r = retime_item(it, tpl[it["sign"]])
            r["_orig"] = {"X": it["X"], "M": it["M"], "frame_y": it["frame_y"]}
            r["_templates"] = tpl
            r["_cache"] = {}
            counts[f"{split}.{r['retime']}"] = counts.get(f"{split}.{r['retime']}", 0) + 1
            new.append(r)
        fold_data[split] = new
    fold_data["templates"] = tpl
    fold_data["retime_counts"] = counts
    return fold_data


def for_target(item, target_sign):
    """The item re-timed to `target_sign`'s template (cached per item)."""
    if "_orig" not in item or target_sign == item["sign"]:
        return item
    cache = item["_cache"]
    if target_sign not in cache:
        r = retime_item({**item, **item["_orig"]}, item["_templates"][target_sign])
        cache[target_sign] = {"X": r["X"], "M": r["M"], "frame_y": r["frame_y"], "retime": r["retime"]}
    out = dict(item)
    out.update(cache[target_sign])
    return out

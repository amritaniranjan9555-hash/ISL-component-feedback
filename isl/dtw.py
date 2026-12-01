"""
Dynamic Time Warping (NumPy only).

DTW lines up two sequences that have the same overall shape but different
speeds. It builds a cost matrix C[i, j] = distance between query frame i and
reference frame j, then finds the cheapest monotonic path from (0, 0) to
(n-1, m-1) using steps (1,0), (0,1), (1,1).

Choices:
* Missing frames: only frames whose features are valid are used. The path is
  reported in ORIGINAL frame indices. If too few valid frames remain, the
  result is "unavailable" (distance None) - never 0 and never NaN.
* Normalisation: accumulated cost / number of path steps, so the distance is
  "average per-frame mismatch along the best alignment" in the metric's units.
* Sakoe-Chiba band on normalised time: cell (i, j) is allowed only if
  |i/(n-1) - j/(m-1)| <= window (fraction of the duration). Symmetric in
  query/reference. window=None disables the band.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ----------------------------------------------------------------------------
# Frame distance metrics (pairwise: A (n, d), B (m, d) -> (n, m))
# ----------------------------------------------------------------------------

def euclidean(A, B):
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)


def make_standardized_rms(std):
    """RMS of per-feature differences divided by a fixed per-feature scale."""
    std = np.asarray(std, dtype=np.float64)

    def metric(A, B):
        z = (A[:, None, :] - B[None, :, :]) / std
        return np.sqrt(np.mean(z ** 2, axis=-1))
    return metric


def angular_deg(A, B):
    """Mean angle (degrees) between palm normals (cols 0-2) and between finger
    directions (cols 3-5)."""
    def ang(U, V):
        return np.degrees(np.arccos(np.clip(U @ V.T, -1.0, 1.0)))
    return 0.5 * (ang(A[:, :3], B[:, :3]) + ang(A[:, 3:6], B[:, 3:6]))


# ----------------------------------------------------------------------------
# Core DTW
# ----------------------------------------------------------------------------

def band_limits(n, m, window):
    """Inclusive (lo, hi) allowed column range for every row.

    Band on NORMALISED time: cell (i, j) is allowed when
    |i/(n-1) - j/(m-1)| <= window, i.e. the two sequences may be out of step
    by at most `window` of their duration. This is symmetric (swapping query
    and reference gives the transposed band). The window is widened to at
    least 1/(min(n, m)-1) so a path always exists."""
    if window is None or n < 2 or m < 2:
        return np.zeros(n, int), np.full(n, m - 1)
    w = max(window, 1.0 / (min(n, m) - 1))
    x = np.arange(n) / (n - 1)
    eps = 1e-9
    lo = np.clip(np.ceil((x - w) * (m - 1) - eps), 0, m - 1).astype(int)
    hi = np.clip(np.floor((x + w) * (m - 1) + eps), 0, m - 1).astype(int)
    return lo, hi


def dtw_cost_matrix(cost, window=None):
    """Classic DTW on a precomputed (n, m) frame-distance matrix.

    Recurrence (D is padded by one row/column so D[0, 0] = 0 is the start):
        D[i+1, j+1] = cost[i, j] + min(D[i, j],      # diagonal: both advance
                                       D[i, j+1],    # vertical: query advances
                                       D[i+1, j])    # horizontal: reference advances
    Cells outside the Sakoe-Chiba band stay +inf, so no path can use them.
    Returns (accumulated cost, path as (L, 2) int array of (i, j)) or
    (inf, None) if the band leaves no path. Raises on NaN/inf costs: missing
    frames must be removed by the caller (dtw_sequences) beforehand.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or 0 in cost.shape:
        raise ValueError("cost matrix must be 2-D and non-empty")
    if not np.isfinite(cost).all():
        raise ValueError("cost matrix contains NaN/inf - invalid frames must be removed first")
    n, m = cost.shape
    lo, hi = band_limits(n, m, window)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(n):
        cols = np.arange(lo[i], hi[i] + 1)
        c = cost[i, cols]
        from_prev = np.minimum(D[i, cols], D[i, cols + 1])        # diagonal, vertical
        tmp = c + from_prev
        # The horizontal term depends on the cell just computed to the left, so
        # a naive version needs a Python loop over j. Unrolled, the best value
        # at column j is "enter the row at some k <= j, then walk right":
        #     D[j] = min over k <= j of ( tmp[k] + c[k+1] + ... + c[j] )
        # With prefix sums S[j] = c[0] + ... + c[j] this is
        #     D[j] = S[j] + min over k <= j of ( tmp[k] - S[k] ),
        # i.e. a running minimum - one vectorised operation per row.
        # (Checked against a brute-force DTW in tests/test_dtw.py.)
        S = np.cumsum(c)
        D[i + 1, cols + 1] = S + np.minimum.accumulate(tmp - S)
    total = D[n, m]
    if not np.isfinite(total):
        return np.inf, None
    # Backtrack from the end to (0, 0), always stepping to the cheapest
    # predecessor. min() keeps the first of equal options, so ties prefer the
    # diagonal; this keeps paths short and deterministic.
    i, j = n, m
    path = [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        options = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(options, key=lambda o: o[0])
        path.append((i - 1, j - 1))
    return float(total), np.array(path[::-1], dtype=int)


@dataclass
class DTWResult:
    status: str                       # "ok" or a reason why it is unavailable
    distance: Optional[float] = None  # accumulated cost / path length
    total_cost: Optional[float] = None
    path: Optional[np.ndarray] = None # (L, 2) ORIGINAL frame indices (query, reference)
    step_costs: Optional[np.ndarray] = None
    n_query: int = 0                  # valid frames used
    n_ref: int = 0
    query_coverage: float = 0.0       # valid frames / frames considered
    ref_coverage: float = 0.0
    extra: dict = field(default_factory=dict)

    def as_dict(self, with_path=False):
        d = {"status": self.status, "distance": self.distance, "n_query": self.n_query,
             "n_ref": self.n_ref, "query_coverage": round(self.query_coverage, 3),
             "ref_coverage": round(self.ref_coverage, 3),
             "path_length": None if self.path is None else int(len(self.path))}
        if with_path and self.path is not None:
            d["path"] = self.path.tolist()
        d.update(self.extra)
        return d


def dtw_sequences(A, B, valid_a, valid_b, metric, window=0.25,
                  consider_a=None, consider_b=None, min_frames=6, min_coverage=0.4):
    """DTW between feature sequences with missing frames.

    A: (Ta, d), B: (Tb, d). valid_*: (T,) bool. consider_*: optional (T,) bool
    restricting which frames are compared (e.g. the active range); coverage =
    valid frames inside the considered span / frames in the span.
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    ca = np.ones(len(A), bool) if consider_a is None else np.asarray(consider_a, bool)
    cb = np.ones(len(B), bool) if consider_b is None else np.asarray(consider_b, bool)
    va = np.asarray(valid_a, bool) & ca & np.isfinite(A).all(axis=1)
    vb = np.asarray(valid_b, bool) & cb & np.isfinite(B).all(axis=1)
    ia, ib = np.where(va)[0], np.where(vb)[0]
    cov_a = len(ia) / max(int(ca.sum()), 1)
    cov_b = len(ib) / max(int(cb.sum()), 1)
    base = dict(n_query=len(ia), n_ref=len(ib), query_coverage=cov_a, ref_coverage=cov_b)
    if len(ia) < min_frames or cov_a < min_coverage:
        return DTWResult(status="insufficient_query_frames", **base)
    if len(ib) < min_frames or cov_b < min_coverage:
        return DTWResult(status="insufficient_reference_frames", **base)
    cost = metric(A[ia], B[ib])
    total, path = dtw_cost_matrix(cost, window)
    if path is None:
        return DTWResult(status="no_path_within_band", **base)
    step_costs = cost[path[:, 0], path[:, 1]]
    original = np.column_stack([ia[path[:, 0]], ib[path[:, 1]]])
    return DTWResult(status="ok", distance=total / len(path), total_cost=total,
                     path=original, step_costs=step_costs, **base)


def cost_along_path(path, A, B, valid_a, valid_b, metric):
    """Mean frame distance of another feature group along a given alignment
    path (original indices). Pairs where either frame is invalid are skipped.
    Returns (mean distance or None, fraction of path used)."""
    if path is None or len(path) == 0:
        return None, 0.0
    ok = (np.asarray(valid_a, bool)[path[:, 0]] & np.asarray(valid_b, bool)[path[:, 1]]
          & np.isfinite(A[path[:, 0]]).all(axis=1) & np.isfinite(B[path[:, 1]]).all(axis=1))
    if not ok.any():
        return None, 0.0
    pa, pb = path[ok, 0], path[ok, 1]
    d = np.array([metric(A[i:i + 1], B[j:j + 1])[0, 0] for i, j in zip(pa, pb)])
    return float(d.mean()), float(ok.mean())

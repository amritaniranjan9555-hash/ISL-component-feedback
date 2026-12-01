"""
EXPERIMENTAL variant-aware scoring (Task 5, weakness 1).

Baseline (isl.scoring): statistic = median distance to ALL references;
null = each reference's median distance to all other references. A valid
but less common variant (e.g. the larger "Thank you" of session S2) is far
from the majority, so it is flagged.

Session-aware alternative: references are grouped by recording session
(reports/recording_sessions.csv; a proxy for signer/variant).
    statistic(attempt) = min over sessions g of median distance to g's refs
    null(ref r)        = min over sessions g != session(r) of median distance
                         from r to g's refs (never its own session)
An attempt matching ANY session's way of signing scores low. Same bands as
the baseline (median / Tukey fence), so only the statistic changes.
Limitation: a variant performed by one session only still looks "outside"
for that session's own references in the null (no second example).
"""

from collections import defaultdict

import numpy as np


def session_min_statistic(distances, ref_sessions, exclude_session=None):
    by = defaultdict(list)
    for d, s in zip(distances, ref_sessions):
        if d is not None and np.isfinite(d) and s != exclude_session:
            by[s].append(d)
    meds = [float(np.median(v)) for v in by.values() if v]
    return min(meds) if meds else None


def session_min_null(D, sessions):
    """D: (n, n) pairwise distance matrix among references (NaN = unavailable)."""
    out = []
    for i in range(len(D)):
        row = [None if not np.isfinite(D[i, j]) or i == j else D[i, j] for j in range(len(D))]
        out.append(session_min_statistic(row, sessions, exclude_session=sessions[i]))
    return out


def median_null(D):
    out = []
    for i in range(len(D)):
        v = [D[i, j] for j in range(len(D)) if j != i and np.isfinite(D[i, j])]
        out.append(float(np.median(v)) if v else None)
    return out

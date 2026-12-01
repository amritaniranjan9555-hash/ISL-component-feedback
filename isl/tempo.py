"""
DTW tempo check (hybrid DTW + TCN, docs/HYBRID_DTW_TCN.md section 6).

The attempt is aligned with DTW to the claimed sign's template (the same
alignment the tcn_v4 model uses). The template's signing window (its active
range) is mapped onto the attempt through the DTW path:

    tempo = attempt frames covering the template's signing window
            / template signing-window frames

tempo < 1: faster than the reference signer; > 1: slower.

Validated speed range: the models were checked on x0.75 .. x1.33 time-warped
clips (TCN evaluation) and x0.5 .. x2.0 interpolated variants (Experiment 0).
Outside TEMPO_RANGE the result is reported as "out of range" so the app can
ask the learner to sign at a more usual speed.
"""

import numpy as np

from .model.retime import align_path

TEMPO_RANGE = (0.67, 1.5)


def tempo_ratio(Xn, M, template, template_active):
    """Xn, M: the attempt (normalised features + masks); template: {"X", "M"}
    on the same scale; template_active: (a, b) frames of the template's
    signing window. Returns (ratio, attempt (start, end) frames) or (None, None)."""
    path = align_path(Xn, M, template["X"], template["M"])
    if path is None or template_active is None:
        return None, None
    a, b = template_active
    sel = path[(path[:, 1] >= a) & (path[:, 1] <= b), 0]
    if not len(sel):
        return None, None
    span = int(sel.max() - sel.min() + 1)
    return float(span / (b - a + 1)), (int(sel.min()), int(sel.max()))


def tempo_status(ratio, rng=TEMPO_RANGE):
    if ratio is None:
        return "unknown"
    if ratio < rng[0]:
        return "too_fast"
    if ratio > rng[1]:
        return "too_slow"
    return "ok"

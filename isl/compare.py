"""
Component-wise comparison of a query (learner) and a reference sequence.

For one hand, each component gets its OWN DTW (its own optimal alignment and
distance). Distances are never combined into a single score.

Component     features compared                         metric / unit
-----------   ---------------------------------------   ------------------------------
movement      palm-centre trajectory, centred on its    Euclidean, shoulder widths
              own mean (shape of the path, not where)
location      palm-centre x, y in body coordinates      Euclidean, shoulder widths
handshape     29 handshape features                     RMS of differences divided by
                                                        dataset std ("std units")
orientation   palm normal + finger direction            mean angle, degrees

In addition, handshape / location / orientation are evaluated along the
MOVEMENT alignment path ("aligned_to_movement"). This answers "at the same
moment of the movement, how different was the handshape?" and stops a
component's own DTW from hiding errors by warping time.

Only frames inside each sequence's active range (no rest, see
isl.segmentation) are used when trim_rest=True.
"""

import numpy as np

from .dtw import angular_deg, cost_along_path, dtw_sequences, euclidean, make_standardized_rms
from .segmentation import active_mask

# Order matters only for iteration/output order of this module (report and
# CSV column order). The newer DL-2 / feedback code uses a different canonical
# order (isl.synthetic.COMPONENTS, isl.feedback.ORDER: handshape, location,
# movement, orientation). Always index results by NAME, never by position.
COMPONENTS = ("movement", "handshape", "location", "orientation")
UNITS = {"movement": "shoulder widths", "location": "shoulder widths",
         "handshape": "std units", "orientation": "degrees"}
DEFAULT_COMPARE_PARAMS = {"window": 0.25, "min_frames": 6, "min_coverage": 0.4,
                          "trim_rest": True}


def _considered(F, seg, hand, trim_rest):
    T = len(F[f"movement_{hand}_valid"])
    return active_mask(seg, T) if trim_rest else np.ones(T, bool)


def component_series(F, hand, component, consider):
    """Return (X, valid) - the per-frame values DTW compares for one component.

    movement : palm x, y CENTRED on their mean over the considered (active)
               valid frames, so only the shape of the path counts, not where
               it is (that is location's job). Only columns 0-1 (x, y) are
               used; velocity/direction columns are not part of the baseline.
    location : palm x, y in body coordinates (absolute position).
    handshape: all 29 handshape features.
    orientation: palm normal + finger direction (6 values).
    `valid` is the component's full validity mask; restricting to the active
    range (`consider`) happens later in dtw_sequences.
    """
    if component == "movement":
        pos = F[f"movement_{hand}"][:, :2].copy()
        valid = F[f"movement_{hand}_valid"] & consider
        if valid.any():
            pos -= pos[valid].mean(axis=0)
        return pos, F[f"movement_{hand}_valid"]
    if component == "location":
        return F[f"location_{hand}"][:, :2], F[f"location_{hand}_valid"]
    if component == "handshape":
        return F[f"handshape_{hand}"], F[f"handshape_{hand}_valid"]
    if component == "orientation":
        return F[f"orientation_{hand}"], F[f"orientation_{hand}_valid"]
    raise ValueError(component)


def metrics(handshape_std):
    """Frame-distance function per component. Handshape mixes degrees and
    length ratios, so each feature is divided by its dataset-wide std
    (features/handshape_scaler.json) before taking the RMS."""
    return {"movement": euclidean, "location": euclidean,
            "handshape": make_standardized_rms(handshape_std), "orientation": angular_deg}


def compare_hand(Fq, seg_q, Fr, seg_r, hand, handshape_std, params=None):
    """Compare one hand of a query (attempt) with one reference.

    Fq, Fr: feature dicts (features/*.npz layout); seg_q, seg_r: segmentation
    dicts with "active_range"; hand: "left"/"right"; handshape_std: (29,).
    Returns {component: isl.dtw.DTWResult}. A result's status is "ok" or the
    reason it is unavailable (too few valid frames in the active range,
    no path in the band); distance is None when unavailable, never 0.
    Non-movement results also carry extra["aligned_to_movement"].
    """
    p = dict(DEFAULT_COMPARE_PARAMS, **(params or {}))
    cq = _considered(Fq, seg_q, hand, p["trim_rest"])
    cr = _considered(Fr, seg_r, hand, p["trim_rest"])
    mets = metrics(handshape_std)
    results = {}
    series = {}
    for comp in COMPONENTS:
        Xq, vq = component_series(Fq, hand, comp, cq)
        Xr, vr = component_series(Fr, hand, comp, cr)
        series[comp] = (Xq, vq & cq, Xr, vr & cr)
        res = dtw_sequences(Xq, Xr, vq, vr, mets[comp], window=p["window"],
                            consider_a=cq, consider_b=cr,
                            min_frames=p["min_frames"], min_coverage=p["min_coverage"])
        if seg_q["active_range"] is None:
            res.extra["note"] = "no active signing detected in query for this hand"
        res.extra["unit"] = UNITS[comp]
        results[comp] = res

    move_path = results["movement"].path
    for comp in ("handshape", "location", "orientation"):
        Xq, vq, Xr, vr = series[comp]
        d, frac = cost_along_path(move_path, Xq, Xr, vq, vr, mets[comp])
        results[comp].extra["aligned_to_movement"] = d
        results[comp].extra["aligned_fraction_of_path"] = round(frac, 3)
    return results

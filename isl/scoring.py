"""
Component-wise scoring against the variation among reference recordings.

For one hand and one component (movement / handshape / location / orientation):

1. LEARNER STATISTIC  d = median DTW distance from the attempt to the usable
   references (the median is robust to the few references that perform a
   different variant of the sign).

2. REFERENCE (NULL) DISTRIBUTION  {D_r}: for every reference r, the median DTW
   distance from r to the OTHER references (leave-one-out). This is the same
   statistic computed for recordings that are known to be correct, so it says
   how far a correct performance typically is from the rest of the bank.
   Stored in <bank>/dtw/variability.json by scripts/reference_dtw.py.

3. BAND (no tuned constants; two standard summary statistics of {D_r}):
      "close"   : d <= median(D_r)            as close as a typical reference
      "within"  : d <= Q3 + 1.5 x IQR of D_r  inside the normal spread
                                              (Tukey's upper fence, a standard
                                              outlier convention)
      "outside" : d >  Q3 + 1.5 x IQR         further than the references'
                                              normal spread
   PROVISIONAL: with ~19 references, several probably from the same signer,
   these cut-offs are rough and not validated on learners.

4. REFERENCE PERCENTILE = % of references whose D_r <= d. Describes where the
   attempt sits among correct recordings. It is NOT an accuracy, probability
   or confidence value.

Status:
    "assessed"    - scored and used for feedback
    "unreliable"  - scored, but the attempt's hand coverage is below the bank's
                    quality criterion -> shown, no feedback
    "unavailable" - DTW distance missing for most references (too few valid
                    frames) -> no score, no feedback, never a 0 distance
"""

import math

import numpy as np

SCORING_VERSION = 1
MIN_AVAILABLE_FRACTION = 0.5    # of usable references
MIN_AVAILABLE_REFS = 5
BANDS = ("close", "within", "outside")


def tukey_fences(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def band_for(value, null):
    """Band of `value` relative to a reference distribution (see module doc)."""
    typical = float(np.median(null))
    _, upper = tukey_fences(null)
    if value <= typical:
        return "close"
    if value <= upper:
        return "within"
    return "outside"


def score_component(distances, null, quality_ok=True, quality_reason=""):
    """distances: list over usable references (None = unavailable for that ref).
    null: reference leave-one-out median distances {D_r}."""
    n_refs = len(distances)
    avail = [d for d in distances if d is not None and np.isfinite(d)]
    null = [x for x in null if x is not None and np.isfinite(x)]
    out = {"n_references": n_refs, "n_available": len(avail), "distance": None,
           "band": None, "reference_percentile": None, "typical": None, "upper_fence": None}
    if not null:
        out.update(status="unavailable", reason="no reference distribution for this component")
        return out
    out["typical"] = float(np.median(null))
    out["upper_fence"] = tukey_fences(null)[1]
    needed = max(MIN_AVAILABLE_REFS, math.ceil(MIN_AVAILABLE_FRACTION * n_refs))
    if len(avail) < needed:
        out.update(status="unavailable",
                   reason=f"distance available for only {len(avail)} of {n_refs} references "
                          f"(need {needed}); too few valid frames")
        return out
    d = float(np.median(avail))
    out.update(distance=d, band=band_for(d, null),
               reference_percentile=float(100.0 * np.mean(np.asarray(null) <= d)))
    if quality_ok:
        out.update(status="assessed", reason="")
    else:
        out.update(status="unreliable", reason=quality_reason)
    return out


def descriptor_check(value, ref_values):
    """Where a single descriptor (e.g. palm height during the hold) lies
    relative to the references, using Tukey fences on both sides.
    Returns (direction, severity): direction in {"high", "low", None};
    severity = distance beyond the fence in IQR units (0 if inside)."""
    v = [x for x in ref_values if x is not None and np.isfinite(x)]
    if value is None or not np.isfinite(value) or len(v) < MIN_AVAILABLE_REFS:
        return None, 0.0
    lo, hi = tukey_fences(v)
    q1, q3 = np.percentile(v, [25, 75])
    iqr = max(q3 - q1, 1e-9)
    if value > hi:
        return "high", float((value - hi) / iqr)
    if value < lo:
        return "low", float((lo - value) / iqr)
    return None, 0.0

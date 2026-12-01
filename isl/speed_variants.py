"""
Temporal variants of a cleaned landmark sequence for speed-robustness
experiments (Experiment 0, docs/SPEED_ROBUSTNESS.md). Diagnostic tooling only;
not used by the app.

A variant is a TIME MAP: for each output frame k (still 15 fps), the
fractional source frame src[k] in [0, T-1] it shows. resample_clean() builds
the new cleaned sequence by LINEAR INTERPOLATION between the two neighbouring
source frames -- unlike isl.synthetic.remap_frames (nearest frame), which
duplicates frames when slowing down and makes the central-difference
velocities alternate between 0 and double.

Validity rules (an invalid observation never becomes valid):
  * float per-frame arrays: linear interpolation (NaN in a neighbour -> NaN);
  * *_valid / *_detected: valid only if BOTH neighbours are (exact source
    frames, weight 0, take that frame's value);
  * *_interpolated / *_rejected: true if EITHER neighbour is;
  * hand and pose data are set to NaN wherever the new valid mask is False.
The identity map src = 0..T-1 reproduces the input exactly.
"""

import numpy as np

AND_FLAGS = ("_valid", "_detected")
OR_FLAGS = ("_interpolated", "_rejected")
NON_FRAME = ("body_x_axis", "body_up_axis")


# ----------------------------------------------------------------------------
# time maps
# ----------------------------------------------------------------------------

def identity(T):
    return np.arange(T, dtype=float)


def uniform(T, factor):
    """factor = output duration / input duration (2.0 = twice as slow)."""
    n = max(2, int(round((T - 1) * factor)) + 1)
    return np.linspace(0.0, T - 1, n)


def from_durations(d):
    """Time map from per-source-frame durations d[t] (output frames spent going
    from source frame t to t+1; the last entry is ignored)."""
    d = np.asarray(d, float)
    T = len(d)
    knots_out = np.concatenate([[0.0], np.cumsum(d[:-1])])          # output time of each source frame
    n = int(np.floor(knots_out[-1] + 1e-9)) + 1
    return np.interp(np.arange(n), knots_out, np.arange(T, dtype=float))


def holds(labels, hold_factor, move_factor):
    """Longer / shorter holds: hold frames last hold_factor, move frames move_factor."""
    labels = np.asarray(labels)
    d = np.ones(len(labels))
    d[labels == "hold"] = hold_factor
    d[labels == "move"] = move_factor
    return from_durations(d)


def slow_start(T, first=1.5, second=0.75):
    d = np.where(np.arange(T) < T // 2, first, second)
    return from_durations(d)


def smooth_random(T, seed, amplitude=0.3, n_knots=4):
    """Smoothly varying speed, local rate within [1-amplitude, 1+amplitude],
    total duration unchanged (mean rate normalised to 1)."""
    rng = np.random.default_rng(seed)
    knots = rng.uniform(np.log(1 - amplitude), np.log(1 + amplitude), n_knots)
    rate = np.exp(np.interp(np.linspace(0, n_knots - 1, T), np.arange(n_knots), knots))
    rate = np.clip(rate / rate.mean(), 1 - amplitude, 1 + amplitude)
    return from_durations(rate)


def pause_at(T, frame, n_frames):
    """Hold still at source frame `frame` for n_frames extra output frames."""
    frame = int(np.clip(frame, 0, T - 1))
    return np.concatenate([np.arange(frame + 1, dtype=float), np.full(n_frames, float(frame)),
                           np.arange(frame + 1, T, dtype=float)])


def rest_extension(T, n_frames):
    """Extra still frames at both ends (longer rest before and after the sign)."""
    return np.concatenate([np.zeros(n_frames), np.arange(T, dtype=float), np.full(n_frames, T - 1.0)])


def longest_hold_middle(labels):
    labels = np.asarray(labels)
    best, t = (None, 0), 0
    while t < len(labels):
        if labels[t] == "hold":
            u = t
            while u + 1 < len(labels) and labels[u + 1] == "hold":
                u += 1
            if u - t + 1 > best[1]:
                best = ((t + u) // 2, u - t + 1)
            t = u + 1
        else:
            t += 1
    return best[0]


def local_duration_factor(src):
    """Output frames per source frame at each output frame (1/(d src/dk));
    0 where the source time does not advance (pauses). Used ONLY by the
    diagnostic velocity rescaling (A1)."""
    g = np.gradient(np.asarray(src, float)) if len(src) > 1 else np.ones(1)
    out = np.zeros_like(g)
    ok = g > 1e-9
    out[ok] = 1.0 / g[ok]
    return out


# ----------------------------------------------------------------------------
# resampling
# ----------------------------------------------------------------------------

def _is_frame_array(k, v, T):
    return isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == T and k not in NON_FRAME \
        and k not in ("frame_indices", "timestamps_ms")


def resample_clean(clean, src):
    """New cleaned sequence showing source time src[k] at output frame k."""
    T = clean["T"]
    src = np.asarray(src, float)
    if src.ndim != 1 or len(src) < 2 or src.min() < 0 or src.max() > T - 1 + 1e-9 or np.any(np.diff(src) < -1e-9):
        raise ValueError("time map must be non-decreasing within [0, T-1]")
    i0 = np.floor(src + 1e-9).astype(int).clip(0, T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    w = src - i0
    w[w < 1e-9] = 0.0
    exact = w == 0.0
    out = {}
    for k, v in clean.items():
        if not _is_frame_array(k, v, T):
            out[k] = v
            continue
        if v.dtype == bool:
            a, b = v[i0], v[i1]
            if k.endswith(AND_FLAGS):
                out[k] = np.where(exact, a, a & b)
            elif k.endswith(OR_FLAGS):
                out[k] = np.where(exact, a, a | b)
            else:
                raise ValueError(f"unknown boolean per-frame array {k}")
        else:
            a, b = v[i0].astype(float), v[i1].astype(float)
            shape = (-1,) + (1,) * (v.ndim - 1)
            ww = w.reshape(shape)
            res = np.where(exact.reshape(shape), a, (1 - ww) * a + ww * b)
            out[k] = res.astype(v.dtype)
    n = len(src)
    out["T"] = n
    out["frame_indices"] = np.arange(n, dtype=clean["frame_indices"].dtype)
    out["timestamps_ms"] = np.round(np.arange(n) * 1000.0 / clean["fps"]).astype(np.int64)
    # invalid frames carry no observation (same convention as isl.cleaning)
    for hand in ("left", "right"):
        bad = ~out[f"{hand}_valid"]
        for key in (f"{hand}_px", f"{hand}_body", f"{hand}_world_body", f"{hand}_palm_px"):
            if key in out:
                out[key] = out[key].copy()
                out[key][bad] = np.nan
    if "pose_valid" in out:
        bad = ~out["pose_valid"]
        for key in ("pose_px", "pose_body"):
            out[key] = out[key].copy()
            out[key][bad] = np.nan
    return out


def variant_maps(T, labels, cfg, fps=15.0):
    """All time maps of the Experiment 0 config: {name: src}."""
    maps = {"x1.00": identity(T)}
    for f in cfg["uniform_factors"]:
        if abs(f - 1.0) > 1e-9:
            maps[f"x{f:.2f}"] = uniform(T, f)
    for name, (hf, mf) in cfg["hold_variants"].items():
        maps[name] = holds(labels, hf, mf)
    maps["slow_start"] = slow_start(T, *cfg["slow_start"])
    for s in cfg["smooth_seeds"]:
        maps[f"smooth_{s}"] = smooth_random(T, s, cfg["smooth_amplitude"])
    mid = longest_hold_middle(labels)
    maps["pause_mid"] = pause_at(T, mid if mid is not None else T // 2, int(round(cfg["pause_s"] * fps)))
    maps["rest_ends"] = rest_extension(T, int(round(cfg["rest_extension_s"] * fps)))
    return maps

#!/usr/bin/env python3
"""
Three report figures built from REAL project data with the project's own code
(read-only; writes only these three PNGs into visualizations/):

  feature_extraction.png    MVI_9986 frame 19, signer's right hand: the 51
                            per-hand features (isl/features.py) and where they
                            come from. Values are read from the stored feature
                            file features/Greetings/55. Thank you/MVI_9986.npz.
  signing_segmentation.png  MVI_0006: stored segmentation labels
                            (isl/segmentation.py output saved in the feature
                            file) for both hands, with the speed / height
                            signals and thresholds that produced them.
  dtw_alignment.png         Movement component of isl.compare.compare_hand:
                            MVI_9949 (comparison) vs MVI_9986 (reference),
                            cost matrix, Sakoe-Chiba band and optimal path.

Run on a compute node (OpenCV reads the video frames):
    srun -p rtx --cpus-per-task=2 --mem=4G --time=00:15:00 \
        python visualizations/make_report_figures.py
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.cleaning import clean_sequence  # noqa: E402
from isl.compare import DEFAULT_COMPARE_PARAMS, compare_hand, component_series  # noqa: E402
from isl.dtw import band_limits, euclidean  # noqa: E402
from isl.features import (HANDSHAPE_NAMES, LOCATION_NAMES, MOVEMENT_NAMES, ORIENTATION_NAMES,  # noqa: E402
                          PALM_POINTS, face_points)
from isl.landmarks_io import load_landmarks, load_npz  # noqa: E402
from isl.pipeline import seg_from_arrays  # noqa: E402
from isl.segmentation import DEFAULT_SEG_PARAMS, active_mask  # noqa: E402

OUT = ROOT / "visualizations"
SIGN = "55. Thank you"
DPI = 220

# one consistent, restrained palette for all three figures
COMP = {"handshape": "#2F5D8C", "location": "#3E8E5A", "movement": "#C46A1C", "orientation": "#6A4C93"}
STATE = {"rest": "#C9C9C9", "hold": "#2F5D8C", "move": "#E3A44B", "missing": "#FFFFFF"}
INK = "#222222"
GRID = "#E6E6E6"
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5, "legend.fontsize": 9.5, "legend.frameon": False, "figure.facecolor": "white",
})


def paths(stem):
    return (ROOT / "preprocessed" / "Greetings" / SIGN / f"{stem}.mp4",
            ROOT / "landmarks" / "Greetings" / SIGN / f"{stem}.npz",
            ROOT / "features" / "Greetings" / SIGN / f"{stem}.npz")


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def light_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def fmt(v, nd=2):
    return "NaN" if not np.isfinite(v) else f"{v:.{nd}f}"


def draw_hand(ax, P, i, j, color=INK, lw=1.4, ms=3.2):
    for a, b in HAND_EDGES:
        ax.plot([P[a, i], P[b, i]], [P[a, j], P[b, j]], "-", color=color, lw=lw)
    ax.plot(P[:, i], P[:, j], "o", color=color, ms=ms)


# ---------------------------------------------------------------------------
# 1. feature extraction
# ---------------------------------------------------------------------------

def feature_extraction(stem="MVI_9986", hand="right"):
    video, lm, fp = paths(stem)
    raw, F = load_landmarks(lm), load_npz(fp)
    clean = clean_sequence(raw)
    frames = read_frames(video)
    # example frame: middle of the last hold with both hands detected (same rule as the earlier figures)
    lab = F[f"segment_labels_{hand}"]
    both = raw["left_present"] & raw["right_present"]
    holds = [t for t in range(len(lab)) if lab[t] == "hold" and both[t]]
    runs = np.split(holds, np.where(np.diff(holds) != 1)[0] + 1)
    t = int(runs[-1][len(runs[-1]) // 2])

    hs, loc, mov, ori = (F[f"{g}_{hand}"][t] for g in ("handshape", "location", "movement", "orientation"))
    assert all(F[f"{g}_{hand}_valid"][t] for g in ("handshape", "location", "movement", "orientation"))
    W, H = int(raw["width"]), int(raw["height"])
    world = clean[f"{hand}_world_body"][t]
    body = clean[f"{hand}_body"][t]
    palm = body[PALM_POINTS].mean(axis=0)
    assert np.allclose(palm, loc[:2])            # stored location = palm centre of the cleaned landmarks
    fpts = {k: v[t] for k, v in face_points(clean["pose_body"]).items()}

    fig = plt.figure(figsize=(17, 12.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 0.85, 0.85], hspace=0.45, wspace=0.32,
                          left=0.04, right=0.985, top=0.9, bottom=0.03)
    fig.suptitle(f"Component-wise feature extraction - 'Thank you' ({stem}), frame {t + 1}, signer's right hand",
                 fontsize=15, fontweight="bold", x=0.04, ha="left")
    fig.text(0.04, 0.925, "Per hand and per frame: 29 handshape + 7 location + 9 movement + 6 palm orientation "
             "= 51 features (isl/features.py). Values below are read from the stored feature file "
             f"features/Greetings/{SIGN}/{stem}.npz.", fontsize=10.5, color="#444444")

    # (a) the frame with the inputs
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(frames[t], extent=(0, W, H, 0))
    px = clean[f"{hand}_px"][t]
    for a, b in HAND_EDGES:
        ax.plot(px[[a, b], 0], px[[a, b], 1], "-", color="white", lw=1.6)
    ax.plot(px[:, 0], px[:, 1], "o", color=COMP["handshape"], ms=3, mec="white", mew=0.4)
    pp = clean["pose_px"][t]
    ax.plot(pp[[11, 12], 0], pp[[11, 12], 1], "s", color="white", ms=6, mec=INK)
    ax.plot(pp[[0, 2, 5, 9, 10], 0], pp[[0, 2, 5, 9, 10], 1], "o", color="white", ms=4, mec=INK)
    ax.set_xlim(190, 460)
    ax.set_ylim(250, 30)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Input: video frame + landmarks")
    ax.text(0.02, -0.04, "21 hand landmarks (signer's right hand)\n■ shoulders 11, 12   ● nose, eyes, mouth\n"
            "(cleaned values: gaps filled, smoothed)", transform=ax.transAxes, va="top", fontsize=9)

    # (b) handshape geometry
    ax = fig.add_subplot(gs[0, 1])
    draw_hand(ax, world * 100, 0, 1, color=COMP["handshape"])
    for k in (0, 5, 6, 7, 8):
        pass
    ax.annotate("", xy=world[8, :2] * 100, xytext=world[4, :2] * 100,
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, ls="--"))
    ax.text(*(world[[4, 8], :2].mean(0) * 100 + [0.4, 0]), "thumb-tip ↔\nindex-tip", fontsize=8.5)
    ax.annotate("", xy=world[9, :2] * 100, xytext=world[0, :2] * 100,
                arrowprops=dict(arrowstyle="<->", color="#888888", lw=1.0))
    ax.text(*(world[[0, 9], :2].mean(0) * 100 + [0.4, 0]), "palm length\n(normaliser)", fontsize=8.5, color="#666666")
    ax.set_aspect("equal")
    light_axes(ax)
    ax.set_xlabel("X (cm, body axes)")
    ax.set_ylabel("Y (cm, up)")
    ax.set_title("A. Handshape (29) - 3-D hand landmarks", color=COMP["handshape"])

    # (c) location
    ax = fig.add_subplot(gs[0, 2])
    pb = clean["pose_body"][t]
    ax.plot(pb[[11, 12], 0], pb[[11, 12], 1], "-s", color="#999999", ms=5, lw=2)
    draw_hand(ax, body, 0, 1, color="#9DB7D1", lw=1, ms=2)
    ax.plot(*palm, "o", color=COMP["location"], ms=9, mec="white", zorder=5)
    names = [("forehead_est", "forehead*"), ("nose", "nose"), ("mouth", "mouth"), ("chin_est", "chin*"),
             ("chest_est", "chest*")]
    for (k, lbl), d in zip(names, loc[2:]):
        q = fpts[k]
        ax.plot([palm[0], q[0]], [palm[1], q[1]], "-", color=COMP["location"], lw=0.8, alpha=0.7)
        ax.plot(*q, "o", color="white", mec=INK, ms=5)
        ax.text(q[0] + 0.04, q[1], f"{lbl} {d:.2f}", fontsize=8.5, va="center")
    ax.plot(0, 0, "+", color=INK, ms=10, mew=1.5)
    ax.set_aspect("equal")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.9, 1.15)
    light_axes(ax)
    ax.set_xlabel("X (shoulder widths)")
    ax.set_ylabel("Y (shoulder widths, up)")
    ax.set_title("B. Location (7) - palm centre vs body", color=COMP["location"])

    # (d) movement
    ax = fig.add_subplot(gs[0, 3])
    seg = seg_from_arrays(F, hand)
    act = active_mask(seg, len(lab)) & F[f"movement_{hand}_valid"]
    traj = F[f"movement_{hand}"][:, :2]
    ax.plot(traj[act, 0], traj[act, 1], "-o", color="#D9B38C", ms=3, lw=1.2, label="palm path (active range)")
    ax.plot(*traj[t], "o", color=COMP["movement"], ms=9, mec="white", zorder=5, label=f"frame {t + 1}")
    vx, vy = mov[4], mov[5]
    ax.annotate("", xy=(traj[t, 0] + vx * 0.25, traj[t, 1] + vy * 0.25), xytext=traj[t],
                arrowprops=dict(arrowstyle="->", color=COMP["movement"], lw=2))
    ax.set_xlim(-1.3, 0.5)
    ax.set_ylim(-1.25, 0.35)
    ax.set_aspect("equal")
    light_axes(ax)
    ax.set_xlabel("X (shoulder widths)")
    ax.set_ylabel("Y (shoulder widths, up)")
    ax.legend(loc="lower left")
    ax.set_title("C. Movement (9) - palm trajectory", color=COMP["movement"])
    ax.text(0.02, 0.98, "arrow = velocity × 0.25 s", transform=ax.transAxes, va="top", fontsize=8.5)

    # (e) orientation: front and side views of the 3-D hand with the two unit vectors
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.35)
    for k, (i, j, xl) in enumerate(((0, 1, "X (cm)"), (2, 1, "Z (cm, to camera)"))):
        ax = fig.add_subplot(sub[0, k])
        P = world * 100
        draw_hand(ax, P, i, j, color="#B9A9D2", lw=1, ms=2)
        c = P[[0, 5, 9, 13, 17]].mean(0)
        for vec, col, lbl in ((ori[:3], COMP["orientation"], "palm normal"), (ori[3:], "#B07CC6", "finger dir.")):
            ax.annotate("", xy=(c[i] + vec[i] * 6, c[j] + vec[j] * 6), xytext=(c[i], c[j]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
        ax.set_aspect("equal")
        light_axes(ax)
        ax.set_xlabel(xl)
        if k == 0:
            ax.set_ylabel("Y (cm, up)")
        ax.set_title("front view" if k == 0 else "side view", fontsize=10, fontweight="normal")
    fig.text(0.04, 0.585, "D. Palm orientation (6) - unit vectors", color=COMP["orientation"], fontsize=12,
             fontweight="bold")

    # value tables
    def table(ax, rows, ncol, title, color):
        ax.axis("off")
        ax.set_title(title, color=color, loc="left")
        cells = [[n, v] for n, v in rows]
        per = int(np.ceil(len(cells) / ncol))
        cols = [cells[i * per:(i + 1) * per] for i in range(ncol)]
        for c, chunk in enumerate(cols):
            for r, (n, v) in enumerate(chunk):
                y = 0.97 - r * (0.94 / max(per, 1))
                ax.text(c / ncol, y, n, fontsize=8.6, va="top", color="#333333", transform=ax.transAxes)
                ax.text(c / ncol + 0.94 / ncol, y, v, fontsize=8.6, va="top", ha="right", family="DejaVu Sans Mono",
                        transform=ax.transAxes, color=INK)

    hs_rows = [(n.replace("_flex_deg", " flex (°)").replace("_spread_deg", " spread (°)").replace("_", " "),
                fmt(v, 1) if "deg" in n else fmt(v, 3)) for n, v in zip(HANDSHAPE_NAMES, hs)]
    table(fig.add_subplot(gs[1, 1:4]), hs_rows, 3,
          "A. Handshape - 15 flexion angles (0° = straight), 4 spreads, 4 thumb-tip distances,\n"
          "5 fingertip-wrist distances, palm width (distances ÷ palm length)", COMP["handshape"])
    loc_rows = [(n.replace("_est", "*").replace("_", " "), fmt(v, 3)) for n, v in zip(LOCATION_NAMES, loc)]
    table(fig.add_subplot(gs[2, 0]), loc_rows, 1, "B. Location (shoulder widths)", COMP["location"])
    mov_units = ["sw", "sw", "sw/frame", "sw/frame", "sw/s", "sw/s", "sw/s", "unit", "unit"]
    mov_rows = [(f"{n} ({u})", fmt(v, 3)) for n, v, u in zip(MOVEMENT_NAMES, mov, mov_units)]
    table(fig.add_subplot(gs[2, 1]), mov_rows, 1, "C. Movement", COMP["movement"])
    ori_rows = [(n.replace("_", " "), fmt(v, 3)) for n, v in zip(ORIENTATION_NAMES, ori)]
    table(fig.add_subplot(gs[2, 2]), ori_rows, 1, "D. Palm orientation (body axes)", COMP["orientation"])

    ax = fig.add_subplot(gs[2, 3])
    ax.axis("off")
    ax.set_title("How each group is computed", loc="left")
    notes = (
        "Handshape: angles and length ratios from the\n3-D hand landmarks → independent of hand\n"
        "position, rotation and size.\n\n"
        "Location: palm centre (wrist + 4 knuckles) in\nbody coordinates + distances to face/chest.\n"
        "* forehead, chin, chest are ESTIMATED\n(MediaPipe has no such landmarks).\n\n"
        "Movement: position, frame-to-frame step,\nvelocity, speed; direction is NaN when\n"
        "speed < 0.3 sw/s (still hand).\n\n"
        "Orientation: palm normal and wrist→middle-\nknuckle direction; depth (Z) from one\n"
        "camera is the least reliable part.")
    ax.text(0, 0.97, notes, va="top", fontsize=8.8, transform=ax.transAxes, color="#333333")

    fig.savefig(OUT / "feature_extraction.png", dpi=DPI)
    plt.close(fig)
    return {"video": stem, "frame": t + 1, "speed": float(mov[6])}


# ---------------------------------------------------------------------------
# 2. signing segmentation
# ---------------------------------------------------------------------------

def signing_segmentation(stem="MVI_0006"):
    video, lm, fp = paths(stem)
    raw, F = load_landmarks(lm), load_npz(fp)
    frames = read_frames(video)
    T = len(frames)
    assert T == len(F["segment_labels_right"])
    times = F["timestamps_ms"] / 1000.0
    p = DEFAULT_SEG_PARAMS

    thumbs = np.linspace(0, T - 1, 8).round().astype(int)
    fig = plt.figure(figsize=(17, 10.6))
    gs = fig.add_gridspec(5, len(thumbs), height_ratios=[1.15, 0.42, 0.42, 1.25, 1.25], hspace=0.5,
                          wspace=0.04, left=0.07, right=0.985, top=0.83, bottom=0.07)
    fig.suptitle(f"Signing segmentation - 'Thank you' ({stem}), {T} frames at 15 fps (stored output of "
                 "isl/segmentation.py)", fontsize=15, fontweight="bold", x=0.07, ha="left")
    fig.text(0.07, 0.925, "Each frame of each hand is labelled from the palm's speed and height:\n"
             f"REST = palm below {p['rest_y']} shoulder widths (hands down);  "
             f"HOLD = speed < {p['hold_speed']} sw/s for ≥ {p['min_hold_frames']} frames;  "
             "MOVE = otherwise;  MISSING = no valid hand data (never treated as a hold).",
             fontsize=10.5, color="#444444", va="top", linespacing=1.5)
    for k, tt in enumerate(thumbs):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(frames[tt][20:350, 170:470])
        ax.set_xticks([])
        ax.set_yticks([])
        lr = F["segment_labels_right"][tt]
        ll = F["segment_labels_left"][tt]
        ax.set_title(f"frame {tt + 1}  ({times[tt]:.2f} s)\nR: {lr}   L: {ll}", fontsize=9, fontweight="normal")

    x = np.arange(T)
    for row, hand in ((1, "right"), (2, "left")):
        ax = fig.add_subplot(gs[row, :])
        lab = F[f"segment_labels_{hand}"]
        for t in range(T):
            st = lab[t]
            ax.add_patch(Rectangle((t - 0.5, 0), 1, 1, facecolor=STATE[st], edgecolor="white", lw=0.6,
                                   hatch="///" if st == "missing" else None))
        ar = F[f"active_range_{hand}"]
        if ar[0] >= 0:
            ax.annotate("", xy=(ar[1] + 0.5, 1.12), xytext=(ar[0] - 0.5, 1.12),
                        arrowprops=dict(arrowstyle="<->", lw=1, color=INK), annotation_clip=False)
            ax.text((ar[0] + ar[1]) / 2, 1.2, f"active range: frames {ar[0] + 1}-{ar[1] + 1}", ha="center",
                    fontsize=8.5)
        for tt in thumbs:
            ax.axvline(tt, color=INK, lw=0.6, ls=":")
        ax.set_xlim(-0.5, T - 0.5)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.5])
        ax.set_yticklabels([f"signer's\n{hand} hand"])
        ax.set_xticks(x[::2])
        ax.set_xticklabels([str(i + 1) for i in x[::2]], fontsize=8.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if row == 1:
            ax.legend(handles=[Patch(facecolor=STATE[s], edgecolor="#888888", hatch="///" if s == "missing" else None,
                                     label=s) for s in ("rest", "move", "hold", "missing")],
                      ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.85))

    ax = fig.add_subplot(gs[3, :])
    for hand, ls in (("right", "-"), ("left", "--")):
        sp = F[f"movement_{hand}"][:, 6]
        ax.plot(x, sp, ls, marker="o", ms=3, color=INK if hand == "right" else "#888888", lw=1.3,
                label=f"{hand} palm speed")
    ax.axhline(p["hold_speed"], color=STATE["hold"], lw=1.2)
    ax.text(T - 0.4, p["hold_speed"] + 0.15, f"hold threshold {p['hold_speed']} sw/s", ha="right",
            color=STATE["hold"], fontsize=9)
    light_axes(ax)
    ax.set_xlim(-0.5, T - 0.5)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([str(i + 1) for i in x[::2]])
    ax.set_ylabel("speed (shoulder widths / s)")
    ax.legend(loc="upper right")
    ax.set_title("Why: palm speed (gaps = no valid data)", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[4, :])
    for hand, ls in (("right", "-"), ("left", "--")):
        ax.plot(x, F[f"movement_{hand}"][:, 1], ls, marker="o", ms=3,
                color=INK if hand == "right" else "#888888", lw=1.3, label=f"{hand} palm height")
    ax.axhline(p["rest_y"], color="#7A7A7A", lw=1.2)
    ax.text(T - 0.4, p["rest_y"] + 0.08, f"rest level {p['rest_y']} sw", ha="right", color="#555555", fontsize=9)
    light_axes(ax)
    ax.set_xlim(-0.5, T - 0.5)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([str(i + 1) for i in x[::2]])
    ax.set_xlabel("frame number (15 fps; frame k is at (k-1)/15 s)")
    ax.set_ylabel("palm height Y (sw, up)")
    ax.legend(loc="upper right")
    ax.set_title("Why: palm height relative to the shoulders", loc="left", fontsize=11)

    fig.savefig(OUT / "signing_segmentation.png", dpi=DPI)
    plt.close(fig)
    counts = {h: {s: int((F[f"segment_labels_{h}"] == s).sum()) for s in STATE} for h in ("right", "left")}
    return {"video": stem, "frames": T, "counts": counts}


# ---------------------------------------------------------------------------
# 3. DTW alignment (movement component, exactly as compare_hand computes it)
# ---------------------------------------------------------------------------

def dtw_alignment(ref_stem="MVI_9986", query_stem="MVI_9949", hand="right"):
    Fr, Fq = load_npz(paths(ref_stem)[2]), load_npz(paths(query_stem)[2])
    seg_r, seg_q = seg_from_arrays(Fr, hand), seg_from_arrays(Fq, hand)
    params = DEFAULT_COMPARE_PARAMS
    std = np.array(json.loads((ROOT / "features" / "handshape_scaler.json").read_text())["std"])
    res = compare_hand(Fq, seg_q, Fr, seg_r, hand, std, params)["movement"]
    assert res.status == "ok"

    # rebuild exactly what dtw_sequences used: centred palm x,y on valid active frames
    cq, cr = active_mask(seg_q, len(Fq["pose_valid"])), active_mask(seg_r, len(Fr["pose_valid"]))
    Xq, vq = component_series(Fq, hand, "movement", cq)
    Xr, vr = component_series(Fr, hand, "movement", cr)
    iq, ir = np.where(vq & cq & np.isfinite(Xq).all(1))[0], np.where(vr & cr & np.isfinite(Xr).all(1))[0]
    C = euclidean(Xq[iq], Xr[ir])
    pos_q = {f: k for k, f in enumerate(iq)}
    pos_r = {f: k for k, f in enumerate(ir)}
    path = np.array([(pos_q[i], pos_r[j]) for i, j in res.path])
    assert np.isclose(C[path[:, 0], path[:, 1]].sum() / len(path), res.distance)
    lo, hi = band_limits(len(iq), len(ir), params["window"])

    fig = plt.figure(figsize=(15, 11.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.9, 3.0], height_ratios=[0.9, 3.0], hspace=0.06, wspace=0.05,
                          left=0.09, right=0.66, top=0.84, bottom=0.08)
    fig.suptitle("DTW alignment of two real 'Thank you' recordings - movement component", fontsize=15,
                 fontweight="bold", x=0.09, ha="left")
    fig.text(0.09, 0.93, f"Reference {ref_stem} (reference bank, session S1) vs comparison {query_stem} "
             "(session S3: a different signer, standing in for a learner).\nSigner's right hand: palm centre (x, y) "
             "in shoulder widths, centred on its own mean, active range only -\nexactly the inputs of "
             "isl.compare.compare_hand → isl.dtw.dtw_sequences.", fontsize=10.5, color="#444444", va="top",
             linespacing=1.4)

    tr = np.arange(len(ir))
    tq = np.arange(len(iq))
    # reference on top (columns)
    ax_r = fig.add_subplot(gs[0, 1])
    ax_r.plot(tr, Xr[ir, 0], "-o", ms=3, color=COMP["handshape"], lw=1.3, label="x (sideways)")
    ax_r.plot(tr, Xr[ir, 1], "-o", ms=3, color=COMP["movement"], lw=1.3, label="y (up)")
    ax_r.set_xlim(-0.5, len(ir) - 0.5)
    ax_r.set_xticks([])
    light_axes(ax_r)
    ax_r.set_ylabel("sw")
    ax_r.set_title(f"1. Reference sequence: {ref_stem}, frames {ir[0] + 1}-{ir[-1] + 1} ({len(ir)} frames)",
                   loc="left", fontsize=11)
    ax_r.legend(loc="upper right", ncol=2)
    # comparison on the left (rows)
    ax_q = fig.add_subplot(gs[1, 0])
    ax_q.plot(Xq[iq, 0], tq, "-o", ms=3, color=COMP["handshape"], lw=1.3)
    ax_q.plot(Xq[iq, 1], tq, "-o", ms=3, color=COMP["movement"], lw=1.3)
    ax_q.set_ylim(len(iq) - 0.5, -0.5)
    ax_q.set_yticks(tq[::2])
    ax_q.set_yticklabels([str(iq[k] + 1) for k in tq[::2]])
    light_axes(ax_q)
    ax_q.set_xlabel("sw")
    ax_q.set_ylabel(f"2. Comparison sequence: {query_stem} frame ({len(iq)} frames)")
    # cost matrix + band + path
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(C, cmap="Greys", origin="upper", aspect="auto",
                   extent=(-0.5, len(ir) - 0.5, len(iq) - 0.5, -0.5))
    rows = np.arange(len(iq))
    ax.step(lo - 0.5, rows, where="mid", color=COMP["location"], lw=1.2, ls="--")
    ax.step(hi + 0.5, rows, where="mid", color=COMP["location"], lw=1.2, ls="--",
            label=f"Sakoe-Chiba band (window {params['window']:.2f})")
    ax.plot(path[:, 1], path[:, 0], "-", color="#C0392B", lw=2.4, label="optimal alignment path")
    ax.plot(path[:, 1], path[:, 0], "o", color="#C0392B", ms=3.5)
    ax.set_xticks(tr[::2])
    ax.set_xticklabels([str(ir[k] + 1) for k in tr[::2]])
    ax.set_yticks([])
    ax.set_xlabel(f"Reference {ref_stem} frame")
    ax.set_title("3-4. Cost matrix (frame distance) and optimal path", loc="left", fontsize=11)
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("frame distance (shoulder widths)")

    # explanation panel
    n_diag = int((np.diff(path, axis=0).sum(1) == 2).sum())
    n_q = int((np.diff(path, axis=0) == [1, 0]).all(1).sum())
    n_r = int((np.diff(path, axis=0) == [0, 1]).all(1).sum())
    txt = (
        "How to read it\n\n"
        "Each cell = distance between one comparison\nframe (row) and one reference frame (column).\n"
        "Dark = similar position, light = different.\n\n"
        "DTW finds the monotonic path from the first\nto the last pair with the lowest total cost.\n"
        "Steps: diagonal (both advance), down (only\nthe comparison advances), right (only the\n"
        "reference advances) - so one sequence may\n'wait' while the other catches up. Different\n"
        "durations and signing speeds are absorbed.\n\n"
        f"Sakoe-Chiba constraint: a cell is allowed only\nif |i/(n-1) - j/(m-1)| ≤ {params['window']}"
        " - the two\nsequences may be out of step by at most 25%\nof their duration (dashed lines).\n\n"
        "This comparison\n"
        f"  lengths: {len(iq)} vs {len(ir)} frames\n"
        f"  path: {len(path)} steps ({n_diag} diagonal,\n        {n_q} down, {n_r} right)\n"
        f"  total cost {res.total_cost:.3f}  ÷ {len(path)} steps\n"
        f"  = DTW distance {res.distance:.3f} shoulder widths\n\n"
        "The other components (handshape, location,\norientation) get their own DTW in the same\n"
        "way; distances are never added together.")
    fig.text(0.735, 0.84, txt, va="top", fontsize=10, color="#333333", linespacing=1.35)

    fig.savefig(OUT / "dtw_alignment.png", dpi=DPI)
    plt.close(fig)
    return {"reference": ref_stem, "comparison": query_stem, "n_ref": len(ir), "n_query": len(iq),
            "path_steps": len(path), "distance": res.distance, "window": params["window"]}


def main():
    for name in ("feature_extraction.png", "signing_segmentation.png", "dtw_alignment.png"):
        if (OUT / name).exists():
            print("note: replacing existing", name)
    print(feature_extraction())
    print(signing_segmentation())
    print(dtw_alignment())


if __name__ == "__main__":
    main()

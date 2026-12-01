#!/usr/bin/env python3
"""
Viva demonstration: landmark extraction and coordinate normalisation for ONE
real "Thank you" video (MVI_9986, reference bank, session S1).

Everything is drawn from STORED project data:
  * video  : preprocessed/Greetings/55. Thank you/MVI_9986.mp4   (read only)
  * landmarks: landmarks/Greetings/55. Thank you/MVI_9986.npz    (MediaPipe output, read only)
  * normalisation: isl.cleaning.clean_sequence / body_frame / to_body (the
    pipeline's own code). Hand-computed intermediate values are asserted to
    equal the pipeline's values.
Nothing in the project is modified; outputs go to visualizations/.

Run on a compute node (OpenCV is needed to read/write video):
    srun -p rtx --cpus-per-task=2 --mem=4G --time=00:20:00 \
        python visualizations/make_visualizations.py

Drawing conventions (drawing only): MediaPipe's documented pose and hand
skeleton topologies. Pose landmarks with visibility < 0.5 are drawn as faint
hollow circles and are not connected; landmarks outside the image are not
drawn. Missing hands are not drawn and are reported as "not detected".
"""

import math
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.cleaning import L_SHOULDER, R_SHOULDER, body_frame, clean_sequence, to_body  # noqa: E402
from isl.landmarks_io import load_landmarks, load_npz  # noqa: E402

OUT = ROOT / "visualizations"
SIGN = "55. Thank you"
STEM = "MVI_9986"            # session S1, reference bank member
OTHER = "MVI_9949"           # session S3, different camera - for the comparison figure
VIDEO = ROOT / "preprocessed" / "Greetings" / SIGN / f"{STEM}.mp4"
LANDMARKS = ROOT / "landmarks" / "Greetings" / SIGN / f"{STEM}.npz"

POSE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
              (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
              (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
              (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
              (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]
UPPER_BODY = list(range(0, 25))          # face, shoulders, arms, hips
VIS_MIN = 0.5

# colours (RGB for matplotlib; BGR conversion for OpenCV)
C_BODY = (0.95, 0.95, 0.95)
C_BODY_JOINT = (1.0, 0.80, 0.10)
C_LEFT = (1.0, 0.45, 0.10)                # signer's LEFT hand (appears on image right)
C_RIGHT = (0.15, 0.65, 1.0)               # signer's RIGHT hand (appears on image left)
C_ORIGIN = (0.85, 0.15, 0.85)


def bgr(c):
    return tuple(int(255 * v) for v in c[::-1])


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def pick_hold_frame(raw, F):
    """Middle frame of the LAST hold run of the right hand with both hands detected."""
    lab = F["segment_labels_right"]
    both = raw["left_present"] & raw["right_present"]
    holds = [t for t in range(len(lab)) if lab[t] == "hold" and both[t]]
    runs, cur = [], []
    for t in holds:
        if cur and t != cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(t)
    if cur:
        runs.append(cur)
    return runs[-1][len(runs[-1]) // 2]


def pose_drawable(raw, t, W, H):
    """Per pose landmark: 'vis' (draw solid), 'low' (in frame, visibility < 0.5),
    'out' (outside the image)."""
    p = raw["pose"][t]
    state = []
    for i in range(33):
        x, y, v = p[i, 0], p[i, 1], p[i, 3]
        if not (np.isfinite(x) and 0 <= x <= 1 and 0 <= y <= 1):
            state.append("out")
        elif v < VIS_MIN:
            state.append("low")
        else:
            state.append("vis")
    return state


# ---------------------------------------------------------------------------
# 1. annotated landmark video
# ---------------------------------------------------------------------------

def put_label(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 6, y - h - 8), (x + w + 6, y + base + 4), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_overlay(frame, raw, t, k=2):
    """Draw the STORED landmarks of frame t on a k-times upscaled frame."""
    H, W = frame.shape[:2]
    img = cv2.resize(frame, (W * k, H * k), interpolation=cv2.INTER_CUBIC)
    sx, sy = W * k, H * k
    state = pose_drawable(raw, t, W, H)
    P = raw["pose"][t]
    pt = lambda xy: (int(round(xy[0] * sx)), int(round(xy[1] * sy)))  # noqa: E731
    for a, b in POSE_EDGES:
        if state[a] == "vis" and state[b] == "vis":
            cv2.line(img, pt(P[a]), pt(P[b]), bgr(C_BODY), 2, cv2.LINE_AA)
    for i in range(33):
        if state[i] == "vis":
            cv2.circle(img, pt(P[i]), 4 if i <= 10 else 6, bgr(C_BODY_JOINT), -1, cv2.LINE_AA)
        elif state[i] == "low":
            cv2.circle(img, pt(P[i]), 6, (150, 150, 150), 1, cv2.LINE_AA)
    for side, col in (("left", C_LEFT), ("right", C_RIGHT)):
        if not raw[f"{side}_present"][t]:
            continue
        Hd = raw[f"{side}_hand"][t]
        for a, b in HAND_EDGES:
            cv2.line(img, pt(Hd[a]), pt(Hd[b]), bgr(col), 2, cv2.LINE_AA)
        for i in range(21):
            cv2.circle(img, pt(Hd[i]), 4, bgr(col), -1, cv2.LINE_AA)
            cv2.circle(img, pt(Hd[i]), 4, (255, 255, 255), 1, cv2.LINE_AA)
    n_vis, n_low, n_out = state.count("vis"), state.count("low"), state.count("out")
    return img, (n_vis, n_low, n_out)


def landmark_video(frames, raw, F, path):
    T = len(frames)
    fps_out = 15.0
    k = 2
    H, W = frames[0].shape[:2]
    size = (W * k, H * k)
    writer, codec = open_writer(path, fps_out, size)
    labels = F["segment_labels_right"]

    # title card (2 s)
    title = cv2.resize(frames[0], size) // 3
    for line, (txt, sc) in enumerate([("ISL sign 'Thank you'  -  MediaPipe landmarks", 1.1),
                                      (f"INCLUDE {STEM} (reference bank, session S1)", 0.8),
                                      ("Stored landmarks from our pipeline, shown at 0.5x speed", 0.8),
                                      ("body (33)   |   signer's LEFT hand (21)   |   signer's RIGHT hand (21)", 0.75)]):
        cv2.putText(title, txt, (60, 220 + 70 * line), cv2.FONT_HERSHEY_SIMPLEX, sc,
                    [(255, 255, 255), (220, 220, 220), (220, 220, 220), (255, 255, 255)][line], 2, cv2.LINE_AA)
    for _ in range(int(2 * fps_out)):
        writer.write(title)

    for t in range(T):
        img, (n_vis, n_low, n_out) = draw_overlay(frames[t], raw, t, k)
        put_label(img, f"Frame {t + 1}/{T}   t = {raw['timestamps_ms'][t] / 1000:.3f} s", (20, 45))
        put_label(img, f"Body: {n_vis} drawn, {n_low} low-visibility (hollow), {n_out} outside frame",
                  (20, 95), 0.65)
        for row, (side, col) in enumerate((("left", C_LEFT), ("right", C_RIGHT))):
            ok = raw[f"{side}_present"][t]
            txt = (f"Signer's {side.upper()} hand: detected (21 points)" if ok
                   else f"Signer's {side.upper()} hand: NOT DETECTED - nothing drawn")
            put_label(img, txt, (20, 140 + 45 * row), 0.65, bgr(col) if ok else (80, 80, 255))
        put_label(img, f"Right-hand phase (segmentation): {labels[t]}", (20, size[1] - 25), 0.65)
        put_label(img, "0.5x speed", (size[0] - 170, 45), 0.65)
        for _ in range(2):                    # every frame twice -> 0.5x speed
            writer.write(img)
    writer.release()
    return codec


def open_writer(path, fps, size):
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w, fourcc
    raise RuntimeError("no working video codec")


# ---------------------------------------------------------------------------
# matplotlib helpers
# ---------------------------------------------------------------------------

def plot_skeleton(ax, pose_xy, left_xy, right_xy, pose_ok, left_ok, right_ok, lw=2.0, ms=4, alpha=1.0,
                  body_color=(0.25, 0.25, 0.25), label_hands=True):
    for a, b in POSE_EDGES:
        if a in UPPER_BODY and b in UPPER_BODY and pose_ok[a] and pose_ok[b]:
            ax.plot(*zip(pose_xy[a], pose_xy[b]), "-", color=body_color, lw=lw, alpha=alpha)
    idx = [i for i in UPPER_BODY if pose_ok[i]]
    ax.plot(pose_xy[idx, 0], pose_xy[idx, 1], "o", color=C_BODY_JOINT, mec="k", mew=0.5, ms=ms, alpha=alpha)
    for xy, ok, col, name in ((left_xy, left_ok, C_LEFT, "signer's left hand"),
                              (right_xy, right_ok, C_RIGHT, "signer's right hand")):
        if not ok:
            continue
        for a, b in HAND_EDGES:
            ax.plot(*zip(xy[a], xy[b]), "-", color=col, lw=lw * 0.8, alpha=alpha)
        ax.plot(xy[:, 0], xy[:, 1], "o", color=col, ms=ms * 0.7, alpha=alpha,
                label=name if label_hands else None)


def nice_step(raw_step):
    """1, 2 or 5 x 10^k closest above raw_step (for readable axis ticks)."""
    k = 10 ** math.floor(math.log10(raw_step))
    for m in (1, 2, 5, 10):
        if m * k >= raw_step:
            return m * k
    return 10 * k


def fig_to_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()


# ---------------------------------------------------------------------------
# 2. landmark extraction figure
# ---------------------------------------------------------------------------

def extraction_figure(frame, raw, t, path):
    H, W = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    state = pose_drawable(raw, t, W, H)
    pose_px = raw["pose"][t, :, :2] * [W, H]
    vis_ok = [s == "vis" for s in state]
    L = raw["left_hand"][t, :, :2] * [W, H]
    R = raw["right_hand"][t, :, :2] * [W, H]
    lp, rp = bool(raw["left_present"][t]), bool(raw["right_present"][t])

    fig = plt.figure(figsize=(20, 10.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.72], hspace=0.28, wspace=0.04,
                          top=0.9, bottom=0.02, left=0.02, right=0.98)
    titles = ["1. Original video frame", "2. Body landmarks\n(MediaPipe Pose, 33 points)",
              "3. Hand landmarks\n(MediaPipe Hands, 21 per hand)", "4. Combined\nlandmark representation"]
    for col, ttl in enumerate(titles):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(rgb if col in (0, 3) else (rgb * 0.45).astype(np.uint8), extent=(0, W, H, 0))
        if col in (1, 3):
            plot_skeleton(ax, pose_px, L, R, vis_ok, False, False, lw=2, ms=5, body_color=C_BODY)
        if col in (2, 3):
            plot_skeleton(ax, pose_px, L, R, [False] * 33, lp, rp, lw=2, ms=6, label_hands=(col == 2))
        if col == 2:
            ax.legend(loc="lower center", fontsize=10, framealpha=0.85)
        ax.set_xlim(170, 480)              # crop to the signer (pixels of the 640x360 frame)
        ax.set_ylim(345, 25)
        ax.set_title(ttl, fontsize=15, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # coordinate table
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    mid = (raw["pose"][t, L_SHOULDER, :2] + raw["pose"][t, R_SHOULDER, :2]) / 2
    rows = [
        ("Left wrist  (hand landmark 0, signer's left)", raw["left_hand"][t, 0, :2], "hand"),
        ("Right wrist (hand landmark 0, signer's right)", raw["right_hand"][t, 0, :2], "hand"),
        ("Left wrist  (pose landmark 15)", raw["pose"][t, 15, :2], f"vis {raw['pose'][t, 15, 3]:.3f}"),
        ("Right wrist (pose landmark 16)", raw["pose"][t, 16, :2], f"vis {raw['pose'][t, 16, 3]:.3f}"),
        ("Left shoulder (pose 11)", raw["pose"][t, 11, :2], f"vis {raw['pose'][t, 11, 3]:.3f}"),
        ("Right shoulder (pose 12)", raw["pose"][t, 12, :2], f"vis {raw['pose'][t, 12, 3]:.3f}"),
        ("Shoulder midpoint = (pose 11 + pose 12) / 2", mid, "computed"),
        ("Right index fingertip (hand landmark 8)", raw["right_hand"][t, 8, :2], "hand"),
        ("Left index fingertip (hand landmark 8)", raw["left_hand"][t, 8, :2], "hand"),
    ]
    cells = [[name, f"{xy[0]:.4f}", f"{xy[1]:.4f}", f"{xy[0] * W:.1f}", f"{xy[1] * H:.1f}", note]
             for name, xy, note in rows]
    tab = ax.table(cellText=cells, colLabels=["landmark", "x (0-1)", "y (0-1)", f"x px (× {W})",
                                              f"y px (× {H})", "note"],
                   loc="center", cellLoc="center", colWidths=[0.36, 0.1, 0.1, 0.12, 0.12, 0.12])
    tab.auto_set_font_size(False)
    tab.set_fontsize(12)
    tab.scale(1, 1.75)
    for (r, c), cell in tab.get_celld().items():
        if r == 0:
            cell.set_facecolor("#333333")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif "LEFT" in cells[r - 1][0].upper() and "hand" in cells[r - 1][0]:
            cell.set_facecolor("#ffe3cc")
        elif "Right" in cells[r - 1][0] and "hand" in cells[r - 1][0]:
            cell.set_facecolor("#d6ecff")
        elif "midpoint" in cells[r - 1][0]:
            cell.set_facecolor("#f5d6f5")
    ax.set_title("MediaPipe returns, for every frame, x and y as FRACTIONS of the image width/height (0-1, origin "
                 "top-left, y pointing DOWN),\nplus z (relative depth) and, for the body, a visibility score.   "
                 f"Stored values, {STEM} frame {t + 1} (t = {raw['timestamps_ms'][t] / 1000:.3f} s), "
                 f"landmarks/Greetings/{SIGN}/{STEM}.npz", fontsize=12.5)
    fig.suptitle(f"Landmark extraction: 'Thank you' ({STEM}), frame {t + 1}", fontsize=18, fontweight="bold",
                 y=0.985)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. normalisation: stages A (pixels) -> B (body-centred, pixels) -> C (shoulder widths)
# ---------------------------------------------------------------------------

def stages(clean, t):
    """Recompute the three stages with the pipeline's own body_frame/to_body and
    check stage C equals the pipeline's stored body coordinates."""
    origin, scale, x_axis, up_axis = body_frame(clean["pose_px"], clean["pose_valid"])
    out = {"origin": origin[t], "scale": scale, "x_axis": x_axis, "up_axis": up_axis, "A": {}, "B": {}, "C": {}}
    for name, key in (("pose", "pose_px"), ("left", "left_px"), ("right", "right_px")):
        px = clean[key][t]
        rel = px - origin[t]
        B = np.stack([rel @ x_axis, rel @ up_axis], axis=-1)          # body-centred, still pixels
        C = B / scale                                                   # shoulder widths
        pipe = clean["pose_body" if name == "pose" else f"{name}_body"][t]
        ok = np.isfinite(C).all(axis=1)
        assert np.allclose(C[ok], pipe[ok], atol=1e-12), f"stage C differs from pipeline ({name})"
        assert np.allclose(to_body(clean[key][t:t + 1], origin[t:t + 1], scale, x_axis, up_axis)[0][ok],
                           C[ok], atol=1e-12)
        out["A"][name], out["B"][name], out["C"][name] = px, B, C
    return out


def normalisation_figure(frame, raw, clean, t, path):
    H, W = frame.shape[:2]
    st = stages(clean, t)
    vis = [s == "vis" for s in pose_drawable(raw, t, W, H)]
    lp, rp = bool(clean["left_valid"][t]), bool(clean["right_valid"][t])
    ang = math.degrees(math.atan2(-st["x_axis"][1], st["x_axis"][0]))
    o = st["origin"]

    fig, axes = plt.subplots(1, 3, figsize=(22, 6.9))
    # A
    ax = axes[0]
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), extent=(0, W, H, 0), alpha=0.55)
    plot_skeleton(ax, st["A"]["pose"], st["A"]["left"], st["A"]["right"], vis, lp, rp)
    ax.plot(*o, "*", color=C_ORIGIN, ms=18, mec="k")
    ax.annotate(f"shoulder midpoint\n({o[0]:.1f}, {o[1]:.1f}) px", o, xytext=(o[0] + 70, o[1] - 70),
                fontsize=11, color=C_ORIGIN, arrowprops=dict(arrowstyle="->", color=C_ORIGIN))
    ax.annotate("", xy=(40, 330), xytext=(40, 230), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(48, 285, "+y (down)", fontsize=11)
    ax.annotate("", xy=(140, 340), xytext=(40, 340), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(70, 330, "+x", fontsize=11)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xlabel("x (pixels, 0 = left edge)", fontsize=12)
    ax.set_ylabel("y (pixels, 0 = top edge, increasing DOWNWARDS)", fontsize=12)
    ax.set_title("A. Image coordinates (pixels)\nx_px = x × 640,  y_px = y × 360   (origin top-left)",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)

    # B
    ax = axes[1]
    plot_skeleton(ax, st["B"]["pose"], st["B"]["left"], st["B"]["right"], vis, lp, rp)
    ax.plot(0, 0, "*", color=C_ORIGIN, ms=18, mec="k", zorder=5)
    ax.axhline(0, color="0.7", lw=1)
    ax.axvline(0, color="0.7", lw=1)
    ax.annotate("", xy=(60, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.5, color="k"))
    ax.annotate("", xy=(0, 60), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.5, color="k"))
    ax.text(62, 4, "+X → signer's left", fontsize=11)
    ax.text(4, 63, "+Y up", fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlim(-200, 200)
    ax.set_ylim(-180, 110)
    ax.grid(alpha=0.3)
    ax.set_xlabel("X (pixels along the shoulder line)", fontsize=12)
    ax.set_ylabel("Y (pixels, UP is positive)", fontsize=12)
    ax.set_title("B. Body-centred (still pixels)\nX = (p − midpoint)·x̂ ,  Y = (p − midpoint)·ŷ",
                 fontsize=14, fontweight="bold")
    ax.text(0.02, 0.02, f"x̂ = median R→L shoulder direction = ({st['x_axis'][0]:.4f}, {st['x_axis'][1]:.4f})\n"
            f"   (shoulder line tilted {ang:+.2f}° in the image)\n"
            f"ŷ = x̂ turned 90° to point UP = ({st['up_axis'][0]:.4f}, {st['up_axis'][1]:.4f})",
            transform=ax.transAxes, fontsize=10.5, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    # C
    ax = axes[2]
    plot_skeleton(ax, st["C"]["pose"], st["C"]["left"], st["C"]["right"], vis, lp, rp)
    ax.plot(0, 0, "*", color=C_ORIGIN, ms=18, mec="k", zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(-1.85, 1.13)
    ax.set_xticks(np.arange(-2, 2.01, 0.5))
    ax.set_yticks(np.arange(-1.5, 1.01, 0.5))
    ax.grid(alpha=0.35)
    sh = st["C"]["pose"][[R_SHOULDER, L_SHOULDER]]
    ax.annotate("", xy=sh[1] + [0, 0.18], xytext=sh[0] + [0, 0.18],
                arrowprops=dict(arrowstyle="<->", lw=2.5, color="green"))
    ax.text(0, sh[0][1] + 0.24, "1 shoulder width", color="green", ha="center", fontsize=12, fontweight="bold")
    ax.set_xlabel("X (shoulder widths)", fontsize=12)
    ax.set_ylabel("Y (shoulder widths)", fontsize=12)
    ax.set_title(f"C. Shoulder-width normalised\nX_sw = X / {st['scale']:.2f} px,  Y_sw = Y / {st['scale']:.2f} px",
                 fontsize=14, fontweight="bold")
    ax.text(0.02, 0.02, f"scale = MEDIAN shoulder width over all {clean['T']} frames = {st['scale']:.2f} px\n"
            "Shoulders now sit at about X = ±0.5.\nThese are exactly the values stored by the pipeline\n"
            "(clean['pose_body'], clean['left_body'], clean['right_body']).",
            transform=ax.transAxes, fontsize=10.5, va="bottom", bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    fig.suptitle(f"Coordinate normalisation in isl/cleaning.py (body_frame + to_body) - {STEM}, frame {t + 1}. "
                 "Landmarks are the CLEANED values (short gaps filled, Savitzky-Golay smoothed) that the pipeline uses.",
                 fontsize=13.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return st


# ---------------------------------------------------------------------------
# 4. numerical example
# ---------------------------------------------------------------------------

def example_figure(raw, clean, st, t, path):
    W, H = int(raw["width"]), int(raw["height"])
    raw_n = raw["right_hand"][t, 0, :2]
    raw_px = raw_n * [W, H]
    p = clean["right_px"][t, 0]
    Lsh, Rsh = clean["pose_px"][t, L_SHOULDER], clean["pose_px"][t, R_SHOULDER]
    o = (Lsh + Rsh) / 2
    w_frame = float(np.linalg.norm(Lsh - Rsh))
    S = st["scale"]
    xa, ua = st["x_axis"], st["up_axis"]
    r = p - o
    Xp, Yp = float(r @ xa), float(r @ ua)
    X, Y = Xp / S, Yp / S
    pipe = clean["right_body"][t, 0]
    assert np.allclose(o, st["origin"]) and np.allclose([X, Y], pipe, atol=1e-12)
    others = [("Signer's left wrist", clean["left_px"][t, 0], clean["left_body"][t, 0]),
              ("Right index fingertip", clean["right_px"][t, 8], clean["right_body"][t, 8]),
              ("Left index fingertip", clean["left_px"][t, 8], clean["left_body"][t, 8])]

    lines = [
        ("Numerical example: signer's RIGHT wrist (hand landmark 0)", 20, "bold", "k"),
        (f"{STEM}, frame {t + 1} (t = {raw['timestamps_ms'][t] / 1000:.3f} s), image {W} × {H} px", 13, "normal", "0.3"),
        ("", 6, "normal", "k"),
        ("Step 1 - MediaPipe output (stored, fractions of the image)", 15, "bold", C_RIGHT),
        (f"    x = {raw_n[0]:.5f},  y = {raw_n[1]:.5f}", 14, "normal", "k"),
        ("Step 2 - convert to pixels", 15, "bold", C_RIGHT),
        (f"    x_px = {raw_n[0]:.5f} × {W} = {raw_px[0]:.2f},   y_px = {raw_n[1]:.5f} × {H} = {raw_px[1]:.2f}", 14, "normal", "k"),
        (f"    after cleaning (gap filling + Savitzky-Golay smoothing): p = ({p[0]:.2f}, {p[1]:.2f}) px", 13, "normal", "0.35"),
        ("Step 3 - shoulder midpoint (cleaned pose landmarks 11 and 12)", 15, "bold", C_ORIGIN),
        (f"    left shoulder = ({Lsh[0]:.2f}, {Lsh[1]:.2f}),  right shoulder = ({Rsh[0]:.2f}, {Rsh[1]:.2f})", 14, "normal", "k"),
        (f"    midpoint o = ({o[0]:.2f}, {o[1]:.2f}) px", 14, "normal", "k"),
        ("Step 4 - shoulder width (the unit)", 15, "bold", "green"),
        (f"    this frame: |L − R| = {w_frame:.2f} px;   used scale = MEDIAN over all {clean['T']} frames = {S:.2f} px", 14, "normal", "k"),
        ("Step 5 - body-centred coordinates (translate, rotate to the shoulder line, y up)", 15, "bold", "k"),
        (f"    r = p − o = ({r[0]:.2f}, {r[1]:.2f}) px", 14, "normal", "k"),
        (f"    x̂ = ({xa[0]:.4f}, {xa[1]:.4f}),   ŷ = ({ua[0]:.4f}, {ua[1]:.4f})   (ŷ points up because image y points down)", 13, "normal", "k"),
        (f"    X = r·x̂ = {Xp:.2f} px,    Y = r·ŷ = {Yp:.2f} px", 14, "normal", "k"),
        ("Step 6 - divide by shoulder width", 15, "bold", "green"),
        (f"    X_sw = {Xp:.2f} / {S:.2f} = {X:.4f},    Y_sw = {Yp:.2f} / {S:.2f} = {Y:.4f}   shoulder widths", 14, "normal", "k"),
        (f"    pipeline value clean['right_body'][{t}, 0] = ({pipe[0]:.4f}, {pipe[1]:.4f})   ✓ identical", 14, "bold", (0.1, 0.55, 0.1)),
        ("", 6, "normal", "k"),
        ("Meaning: the right wrist is "
         f"{abs(X):.2f} shoulder widths to the signer's {'right' if X < 0 else 'left'} of the shoulder midpoint "
         f"and {abs(Y):.2f} shoulder widths {'below' if Y < 0 else 'above'} it.", 14, "bold", "k"),
        ("", 6, "normal", "k"),
        ("Same steps for other landmarks of this frame:", 14, "bold", "k"),
    ]
    for name, px, b in others:
        lines.append((f"    {name}: ({px[0]:.2f}, {px[1]:.2f}) px  →  ({b[0]:+.4f}, {b[1]:+.4f}) shoulder widths",
                      13, "normal", "k"))
    fig = plt.figure(figsize=(22, 11))
    y = 0.97
    for txt, size, weight, col in lines:
        fig.text(0.02, y, txt, fontsize=size, fontweight=weight, color=col, va="top", family="DejaVu Sans")
        y -= 0.012 + size * 0.0026

    # diagram: final normalised skeleton with the wrist vector and its components
    ax = fig.add_axes([0.66, 0.30, 0.32, 0.62])
    vis = [s == "vis" for s in pose_drawable(raw, t, W, H)]
    plot_skeleton(ax, st["C"]["pose"], st["C"]["left"], st["C"]["right"], vis,
                  bool(clean["left_valid"][t]), bool(clean["right_valid"][t]), label_hands=False)
    ax.plot(0, 0, "*", color=C_ORIGIN, ms=20, mec="k", zorder=6)
    ax.annotate("", xy=(X, Y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=3, color="crimson"))
    ax.plot([0, X], [0, 0], "--", color="crimson", lw=1.5)
    ax.plot([X, X], [0, Y], "--", color="crimson", lw=1.5)
    ax.text(X / 2, 0.05, f"X = {X:.3f}", color="crimson", ha="center", fontsize=13, fontweight="bold")
    ax.text(X - 0.05, Y / 2, f"Y = {Y:.3f}", color="crimson", ha="right", fontsize=13, fontweight="bold")
    ax.plot(X, Y, "o", color="crimson", ms=10, mec="k", zorder=7)
    ax.set_aspect("equal")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 0.85)
    ax.grid(alpha=0.35)
    ax.set_xlabel("X (shoulder widths, + = signer's left)", fontsize=12)
    ax.set_ylabel("Y (shoulder widths, up)", fontsize=12)
    ax.set_title("Result: right wrist in body coordinates\n(origin ★ = shoulder midpoint)", fontsize=14,
                 fontweight="bold")
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return {"X": X, "Y": Y}


# ---------------------------------------------------------------------------
# 5. why normalisation matters
# ---------------------------------------------------------------------------

def comparison_figure(raw, clean, t, raw2, clean2, t2, path):
    W, H = int(raw["width"]), int(raw["height"])
    fig, axes = plt.subplots(1, 3, figsize=(23, 8))
    vis1 = [s == "vis" for s in pose_drawable(raw, t, W, H)]
    vis2 = [s == "vis" for s in pose_drawable(raw2, t2, W, H)]
    colors = [(0.15, 0.15, 0.15), (0.75, 0.1, 0.1)]

    # (a) two real signers, image pixels
    ax = axes[0]
    for c, rw, cl, tt, vis, nm in ((colors[0], raw, clean, t, vis1, f"{STEM} (S1)"),
                                   (colors[1], raw2, clean2, t2, vis2, f"{OTHER} (S3)")):
        plot_skeleton(ax, cl["pose_px"][tt], cl["left_px"][tt], cl["right_px"][tt], vis,
                      bool(cl["left_valid"][tt]), bool(cl["right_valid"][tt]), body_color=c, label_hands=False)
        o = (cl["pose_px"][tt, 11] + cl["pose_px"][tt, 12]) / 2
        ax.plot(*o, "*", color=c, ms=16, mec="k")
        ax.plot([], [], "-", color=c, lw=3,
                label=f"{nm}: shoulder width {cl['body_scale_px']:.1f} px, midpoint ({o[0]:.0f}, {o[1]:.0f})")
    ax.set_xlim(170, 470)                 # zoomed: pixels of the 640x360 frame
    ax.set_ylim(300, 30)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", fontsize=9.5)
    ax.set_title("Two real signers, image pixels\n(different camera, distance, body size, position)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px, down)")

    # (b) same two, normalised
    ax = axes[1]
    for c, cl, tt, vis in ((colors[0], clean, t, vis1), (colors[1], clean2, t2, vis2)):
        plot_skeleton(ax, cl["pose_body"][tt], cl["left_body"][tt], cl["right_body"][tt], vis,
                      bool(cl["left_valid"][tt]), bool(cl["right_valid"][tt]), body_color=c, label_hands=False)
    ax.plot(0, 0, "*", color=C_ORIGIN, ms=18, mec="k")
    ax.set_aspect("equal")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.85, 1.1)
    ax.grid(alpha=0.3)
    ax.set_title("Same two frames after normalisation\n(shoulder midpoint = origin, unit = shoulder width)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("X (shoulder widths)")
    ax.set_ylabel("Y (shoulder widths, up)")
    ax.text(0.02, 0.02, "Remaining differences are real differences in how the two\n"
            "people hold their hands (plus the limitations listed below).",
            transform=ax.transAxes, fontsize=10.5, bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    # (c) simulated camera change on the SAME video: exact invariance through the real pipeline
    s, dx, dy = 0.65, 0.18, 0.08
    sim = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    for key in ("pose", "left_hand", "right_hand"):
        xy = sim[key][..., :2]
        sim[key][..., 0] = 0.5 + s * (xy[..., 0] - 0.5) + dx
        sim[key][..., 1] = 0.5 + s * (xy[..., 1] - 0.5) + dy
    csim = clean_sequence(sim)
    diffs = [np.nanmax(np.abs(csim[k] - clean[k])) for k in ("pose_body", "left_body", "right_body")]
    ax = axes[2]
    ax.set_xlim(220, 520)                 # zoomed: pixels of the 640x360 frame
    ax.set_ylim(300, 30)
    ax.set_aspect("equal")
    plot_skeleton(ax, clean["pose_px"][t], clean["left_px"][t], clean["right_px"][t], vis1,
                  bool(clean["left_valid"][t]), bool(clean["right_valid"][t]), body_color=(0.15, 0.15, 0.15),
                  label_hands=False)
    plot_skeleton(ax, csim["pose_px"][t], csim["left_px"][t], csim["right_px"][t], vis1,
                  bool(csim["left_valid"][t]), bool(csim["right_valid"][t]), body_color=(0.1, 0.5, 0.1),
                  alpha=0.8, label_hands=False)
    ax.plot([], [], "-", color=(0.15, 0.15, 0.15), lw=3, label=f"{STEM} as recorded")
    ax.plot([], [], "-", color=(0.1, 0.5, 0.1), lw=3,
            label=f"SIMULATED: {int(s * 100)}% size, shifted (+{dx * W:.0f}, +{dy * H:.0f}) px")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_title("Simulated 'further away + moved' camera\n(same video, coordinates scaled & shifted)",
                 fontsize=14, fontweight="bold")
    ax.text(0.02, 0.97, "Both run through isl.cleaning.clean_sequence:\nmax difference of normalised coordinates\n"
            f"over all {clean['T']} frames = {max(diffs):.1e} shoulder widths\n→ identical (floating-point rounding only)",
            transform=ax.transAxes, fontsize=10.5, va="top", bbox=dict(boxstyle="round", fc="#e8f5e9", ec="0.6"))

    fig.text(0.5, -0.02,
             "What normalisation removes: where the person stands in the frame (translation), how big they appear "
             "(camera distance / body size, via shoulder width), and a constant tilt of the shoulder line.\n"
             "What it does NOT remove: camera perspective and viewing angle, a body turned towards/away from the "
             "camera (narrower apparent shoulders), leaning, depth (location uses only 2-D x, y),\n"
             "different arm-to-shoulder proportions between people, or a mirrored camera image. "
             "The scale and axes are medians over the whole video, not re-estimated per frame.",
             ha="center", va="top", fontsize=12.5, bbox=dict(boxstyle="round", fc="#fff8e1", ec="0.6"))
    fig.suptitle("Why normalisation matters (actual landmarks)", fontsize=18, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return max(diffs)


# ---------------------------------------------------------------------------
# 6. animated normalisation explanation
# ---------------------------------------------------------------------------

def normalisation_video(frames, raw, clean, st, t, path):
    W, H = int(raw["width"]), int(raw["height"])
    fps = 15
    vis = [s == "vis" for s in pose_drawable(raw, t, W, H)]
    lp, rp = bool(clean["left_valid"][t]), bool(clean["right_valid"][t])
    S = st["scale"]
    # display coordinates (y up) for each stage, in pixels
    A = {k: np.column_stack([v[:, 0] - W / 2, H / 2 - v[:, 1]]) for k, v in st["A"].items()}
    B = st["B"]
    first = None
    writer = None

    def frame_img(pts, lim, title, sub, unit, scale_div=1.0, origin_star=False, bg=None):
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        ax = fig.add_axes([0.09, 0.1, 0.60, 0.78])
        if bg is not None:
            ax.imshow(bg, extent=(-W / 2, W / 2, -H / 2, H / 2), alpha=0.35)
        plot_skeleton(ax, pts["pose"], pts["left"], pts["right"], vis, lp, rp, label_hands=False)
        if origin_star:
            ax.plot(0, 0, "*", color=C_ORIGIN, ms=20, mec="k", zorder=6)
        ax.set_xlim(-lim[0], lim[0])
        ax.set_ylim(-lim[1], lim[1])
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        # ticks at "nice" values of the CURRENT unit (pixels / divisor)
        step = nice_step(2 * lim[0] / scale_div / 8)
        for axis, half in ((ax.xaxis, lim[0]), (ax.yaxis, lim[1])):
            vals = np.arange(-np.floor(half / scale_div / step), np.floor(half / scale_div / step) + 1) * step
            axis.set_ticks(vals * scale_div)
            axis.set_ticklabels([f"{v:.0f}" if step >= 1 else f"{v:.1f}" if step >= 0.1 else f"{v:.2f}"
                                 for v in vals])
        ax.set_xlim(-lim[0], lim[0])
        ax.set_ylim(-lim[1], lim[1])
        ax.set_xlabel(f"X ({unit})", fontsize=13)
        ax.set_ylabel(f"Y ({unit}, up)", fontsize=13)
        fig.text(0.72, 0.85, title, fontsize=17, fontweight="bold", va="top", wrap=True)
        fig.text(0.72, 0.72, sub, fontsize=13, va="top", wrap=True)
        fig.text(0.72, 0.08, f"{STEM}, frame {t + 1}\nisl/cleaning.py: body_frame + to_body", fontsize=11,
                 color="0.4")
        img = fig_to_rgb(fig)
        plt.close(fig)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def write(img, n):
        nonlocal writer
        if writer is None:
            writer, _ = open_writer(path, fps, (img.shape[1], img.shape[0]))
        for _ in range(n):
            writer.write(img)

    bg = cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB)
    lim = (W / 2, H / 2)
    write(frame_img(A, lim, "A. Image coordinates",
                    "MediaPipe gives x, y as fractions of the image.\n× 640 and × 360 → pixels.\n"
                    "Plotted here with y flipped so up is up\n(in the image, y grows downwards).",
                    "pixels", bg=bg), 45)
    # A -> B morph (translate to the shoulder midpoint and rotate to the shoulder line)
    for k in range(1, 31):
        a = 0.5 - 0.5 * math.cos(math.pi * k / 30)
        pts = {n: (1 - a) * A[n] + a * B[n] for n in A}
        write(frame_img(pts, lim, "A → B: move the origin",
                        f"Subtract the shoulder midpoint\n({st['origin'][0]:.1f}, {st['origin'][1]:.1f}) px\n"
                        "and express positions along the\nshoulder line (X) and upwards (Y).",
                        "pixels", origin_star=a > 0.5), 1)
    write(frame_img(B, lim, "B. Body-centred",
                    "Origin (0, 0) = shoulder midpoint.\nUnits are still pixels, so a person\n"
                    "closer to the camera would give\nlarger numbers.", "pixels", origin_star=True), 45)
    # B -> C: change of unit (÷ shoulder width); the skeleton keeps its size, the axis units change
    for k in range(1, 31):
        a = k / 30
        div = 1 + a * (S - 1)
        write(frame_img(B, lim, "B → C: divide by shoulder width",
                        f"Every coordinate ÷ {S:.1f} px\n(median shoulder width of this video).\n"
                        f"Axis units: pixels → shoulder widths\n(current divisor {div:.1f})",
                        "pixels ÷ " + f"{div:.1f}", scale_div=div, origin_star=True), 1)
    write(frame_img(B, lim, "C. Normalised",
                    "Unit = 1 shoulder width.\nShoulders at X ≈ ±0.5.\nThe same sign by a smaller or\n"
                    "further-away person gives similar\nnumbers. These are the values the\nfeatures are computed from.",
                    "shoulder widths", scale_div=S, origin_star=True), 60)

    # whole sign: video with overlay | normalised skeleton over time
    for tt in range(len(frames)):
        over, _ = draw_overlay(frames[tt], raw, tt, 1)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        ax1 = fig.add_axes([0.02, 0.18, 0.5, 0.64])
        ax1.imshow(cv2.cvtColor(over, cv2.COLOR_BGR2RGB))
        ax1.set_title(f"Video + stored landmarks, frame {tt + 1}/{len(frames)}", fontsize=13)
        ax1.axis("off")
        ax2 = fig.add_axes([0.58, 0.12, 0.4, 0.76])
        visn = [s == "vis" for s in pose_drawable(raw, tt, W, H)]
        plot_skeleton(ax2, clean["pose_body"][tt], clean["left_body"][tt], clean["right_body"][tt], visn,
                      bool(clean["left_valid"][tt]), bool(clean["right_valid"][tt]), label_hands=False)
        trail = clean["right_body"][:tt + 1, [0, 5, 9, 13, 17]].mean(axis=1)
        ax2.plot(trail[:, 0], trail[:, 1], "-", color=C_RIGHT, lw=1.5, alpha=0.6)
        ax2.plot(0, 0, "*", color=C_ORIGIN, ms=14, mec="k")
        ax2.set_xlim(-1.5, 1.5)
        ax2.set_ylim(-2.0, 1.0)
        ax2.set_aspect("equal")
        ax2.grid(alpha=0.3)
        ax2.set_xlabel("X (shoulder widths)")
        ax2.set_ylabel("Y (shoulder widths, up)")
        miss = [s for s in ("left", "right") if not clean[f"{s}_valid"][tt]]
        ax2.set_title("Normalised (cleaned) landmarks" + (f"\n{' & '.join(miss)} hand missing" if miss else
                                                          "\nline = right palm path"), fontsize=12)
        fig.suptitle("The whole sign in normalised coordinates (0.5x speed)", fontsize=16, fontweight="bold")
        img = cv2.cvtColor(fig_to_rgb(fig), cv2.COLOR_RGB2BGR)
        plt.close(fig)
        write(img, 2)
    writer.release()


# ---------------------------------------------------------------------------

def verify_video(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()
    return {"frames_header": n, "frames_decoded": decoded, "size": (w, h), "fps": fps, "codec": fourcc,
            "duration_s": decoded / fps if fps else None}


def main():
    OUT.mkdir(exist_ok=True)
    raw = load_landmarks(LANDMARKS)
    F = load_npz(ROOT / "features" / "Greetings" / SIGN / f"{STEM}.npz")
    frames = read_frames(VIDEO)
    assert len(frames) == len(raw["pose"]) == int(raw["frame_count"]), "video and landmark frame counts differ"
    assert raw["source_path"] == f"preprocessed/Greetings/{SIGN}/{STEM}.mp4"
    clean = clean_sequence(raw)
    t = pick_hold_frame(raw, F)
    print(f"source {VIDEO.relative_to(ROOT)}: {len(frames)} frames, example frame index {t} (frame {t + 1})")

    codec = landmark_video(frames, raw, F, OUT / "thank_you_landmarks.mp4")
    extraction_figure(frames[t], raw, t, OUT / "landmark_extraction.png")
    st = normalisation_figure(frames[t], raw, clean, t, OUT / "coordinate_normalization.png")
    ex = example_figure(raw, clean, st, t, OUT / "normalization_example.png")

    raw2 = load_landmarks(ROOT / "landmarks" / "Greetings" / SIGN / f"{OTHER}.npz")
    F2 = load_npz(ROOT / "features" / "Greetings" / SIGN / f"{OTHER}.npz")
    t2 = pick_hold_frame(raw2, F2)
    maxdiff = comparison_figure(raw, clean, t, raw2, clean_sequence(raw2), t2, OUT / "normalization_comparison.png")
    normalisation_video(frames, raw, clean, st, t, OUT / "normalization_demo.mp4")

    print(f"right wrist normalised at frame {t + 1}: X={ex['X']:.4f}, Y={ex['Y']:.4f}")
    print(f"comparison frame of {OTHER}: {t2 + 1}; simulated-camera invariance max diff {maxdiff:.2e}")
    print("codec used:", codec)
    for v in ("thank_you_landmarks.mp4", "normalization_demo.mp4"):
        print(v, verify_video(OUT / v))


if __name__ == "__main__":
    main()

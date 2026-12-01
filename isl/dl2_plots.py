"""Diagnostic figures for synthetic errors (Matplotlib, Agg)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .synthetic import PALM  # noqa: E402

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def trajectory_grid(source_clean, variants, hand, active_range, path, title):
    """variants: list of (label, clean). Palm path in body coordinates."""
    n = len(variants)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows), squeeze=False)
    a, b = active_range
    src = source_clean[f"{hand}_body"][:, PALM].mean(1)
    for ax, (label, c) in zip(axes.flat, variants):
        p = c[f"{hand}_body"][:, PALM].mean(1)
        ax.plot(src[a:b + 1, 0], src[a:b + 1, 1], "-", color="0.6", lw=2, label="source")
        ax.plot(p[:, 0], p[:, 1], ".-", color="tab:red", lw=1.2, ms=3, label="synthetic")
        ax.plot([-0.5, 0.5], [0, 0], "k-", lw=2, alpha=0.3)
        ax.set_title(label, fontsize=8)
        ax.set_aspect("equal")
        ax.set_xlim(-1.4, 0.8)
        ax.set_ylim(-2.0, 0.9)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, loc="lower left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def skeleton_grid(source_clean, variants, hand, frame, path, title):
    """3D hand (world landmarks, body axes) at one frame: front view (X-Y) and
    side view (Z-Y) for the source and each variant."""
    n = len(variants) + 1
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.8), squeeze=False)
    items = [("source", source_clean)] + variants
    for k, (label, c) in enumerate(items):
        P = c[f"{hand}_world_body"][frame]
        for row, (i, j, xl) in enumerate(((0, 1, "X"), (2, 1, "Z (to camera)"))):
            ax = axes[row, k]
            for u, v in BONES:
                ax.plot([P[u, i], P[v, i]], [P[u, j], P[v, j]], "-", color="tab:blue" if u else "0.4", lw=1.5)
            ax.plot(P[[4, 8, 12, 16, 20], i], P[[4, 8, 12, 16, 20], j], "o", color="tab:red", ms=3)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(label, fontsize=7)
            if k == 0:
                ax.set_ylabel(f"front (X-Y)" if row == 0 else "side (Z-Y)", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def effect_heatmap(labels, ratios, components, path, title):
    M = np.array([[np.nan if r.get(c) is None else r[c] for c in components] for r in ratios], float)
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(labels) + 1.8))
    im = ax.imshow(np.clip(M, 0, 10), cmap="magma_r", aspect="auto", vmin=0, vmax=10)
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5,
                        color="white" if M[i, j] > 5 else "black")
    fig.colorbar(im, ax=ax, label="effect / natural reference spread (clipped at 10)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def aligned_pair_figure(pairs, indices, path):
    """For a few aligned pairs: selected attempt vs reference features along the
    DTW path, with the steps whose attempt frame was modified shaded."""
    names = list(pairs["feature_names"])
    show = [("primary.handshape.index_pip_flex_deg", "index PIP flex (deg)"),
            ("primary.location.palm_y", "palm y (sw)"),
            ("primary.movement.speed", "speed (sw/s)"),
            ("primary.orientation.normal_z", "palm normal z")]
    comps = list(pairs["component_names"])
    fig, axes = plt.subplots(len(indices), len(show), figsize=(3.3 * len(show), 2.3 * len(indices)), squeeze=False)
    for row, p in enumerate(indices):
        a, b = pairs["pair_offsets"][p], pairs["pair_offsets"][p + 1]
        lab = pairs["step_labels"][a:b]
        for col, (fname, title) in enumerate(show):
            ax = axes[row, col]
            k = names.index(fname)
            comp = fname.split(".")[1]
            mod = lab[:, comps.index(comp)]
            for s in np.where(mod)[0]:
                ax.axvspan(s - 0.5, s + 0.5, color="#fdd0a2", lw=0)
            ax.plot(pairs["reference_x"][a:b, k], "-", color="0.5", label="reference")
            ax.plot(pairs["attempt_x"][a:b, k], ".-", color="tab:red", ms=3, label="attempt")
            ax.tick_params(labelsize=6)
            if row == 0:
                ax.set_title(title, fontsize=8)
            if col == 0:
                pid = str(pairs["pair_id"][p]).split("/")[-1]
                ax.set_ylabel(pid[:38], fontsize=6)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Aligned pairs (x = DTW step); shaded = attempt frame modified for that component", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

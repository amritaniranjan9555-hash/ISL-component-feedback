"""Matplotlib figures (Agg backend; works without a display or libGL)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .compare import component_series  # noqa: E402
from .dtw import band_limits, euclidean  # noqa: E402
from .segmentation import active_mask  # noqa: E402

SEG_COLOURS = {"rest": "#d9d9d9", "hold": "#9ecae1", "move": "#fdae6b", "missing": "#ffffff"}


def heatmap(matrix, labels, title, unit, path):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    m = np.ma.masked_invalid(matrix)
    im = ax.imshow(m, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("reference")
    ax.set_ylabel("query")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label=unit)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def alignment_figure(Fq, seg_q, Fr, seg_r, hand, result, names, path, window):
    """Movement DTW: cost matrix + band + path, and x/y trajectories before
    and after alignment."""
    cq, cr = active_mask(seg_q, len(Fq["pose_valid"])), active_mask(seg_r, len(Fr["pose_valid"]))
    Xq, vq = component_series(Fq, hand, "movement", cq)
    Xr, vr = component_series(Fr, hand, "movement", cr)
    iq, ir = np.where(vq & cq)[0], np.where(vr & cr)[0]
    cost = euclidean(Xq[iq], Xr[ir])
    lo, hi = band_limits(len(iq), len(ir), window)

    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(cost, origin="lower", cmap="magma_r", aspect="auto")
    ax.plot(np.r_[lo - 0.5], np.arange(len(iq)), "w--", lw=0.8)
    ax.plot(np.r_[hi + 0.5], np.arange(len(iq)), "w--", lw=0.8, label="Sakoe-Chiba band")
    pos_q = {f: k for k, f in enumerate(iq)}
    pos_r = {f: k for k, f in enumerate(ir)}
    p = result.path
    ax.plot([pos_r[j] for j in p[:, 1]], [pos_q[i] for i in p[:, 0]], "c-", lw=2, label="DTW path")
    ax.set_xlabel(f"reference valid frame ({names[1]})")
    ax.set_ylabel(f"query valid frame ({names[0]})")
    ax.set_title(f"Movement cost matrix, {hand} hand\nDTW distance {result.distance:.3f} shoulder widths")
    ax.legend(loc="lower right", fontsize=7)

    t_q, t_r = Fq["timestamps_ms"] / 1000, Fr["timestamps_ms"] / 1000
    for row, (k, lab) in enumerate(((0, "x (towards signer's left)"), (1, "y (up)"))):
        a1 = fig.add_subplot(gs[row, 1])
        a1.plot(t_q[iq], Xq[iq, k], "o-", ms=3, label=names[0])
        a1.plot(t_r[ir], Xr[ir, k], "s-", ms=3, label=names[1])
        a1.set_title(f"before alignment: centred {lab}", fontsize=9)
        a1.set_xlabel("time (s)")
        a1.set_ylabel("shoulder widths")
        a1.legend(fontsize=7)
        a2 = fig.add_subplot(gs[row, 2])
        a2.plot(np.arange(len(p)), Xq[p[:, 0], k], "o-", ms=3, label=names[0])
        a2.plot(np.arange(len(p)), Xr[p[:, 1], k], "s-", ms=3, label=names[1])
        a2.set_title(f"after DTW alignment: centred {lab}", fontsize=9)
        a2.set_xlabel("alignment step")
        a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def trajectory_figure(attempt_F, refs, hand, path, title, pose_body=None):
    """Palm-centre paths in body coordinates (active range only): every
    reference (grey) and the attempt (red). If the attempt's cleaned
    `pose_body` is given, its median nose / mouth / estimated chin are marked."""
    from .features import face_points
    from .pipeline import seg_from_arrays
    fig, ax = plt.subplots(figsize=(6, 6.5))

    def path_of(F, seg):
        T = len(F["pose_valid"])
        m = active_mask(seg, T) & F[f"location_{hand}_valid"]
        return F[f"location_{hand}"][m, :2]
    for r in refs:
        p = path_of(r["F"], r["seg"][hand])
        if len(p):
            ax.plot(p[:, 0], p[:, 1], "-", color="0.7", lw=1)
    ax.plot([], [], "-", color="0.7", label="reference signers")
    p = path_of(attempt_F, seg_from_arrays(attempt_F, hand))
    if len(p):
        ax.plot(p[:, 0], p[:, 1], "o-", color="tab:red", lw=2.5, ms=3, label="your attempt")
        ax.plot(p[0, 0], p[0, 1], "s", color="tab:red", ms=8, label="start")
    if pose_body is not None:
        fp = face_points(pose_body)
        for name, marker in (("nose", "^"), ("mouth", "D"), ("chin_est", "v")):
            xy = np.nanmedian(fp[name], axis=0)
            if np.isfinite(xy).all():
                ax.plot(*xy, marker, color="tab:blue", ms=7)
                ax.annotate(name.replace("_est", " (est.)"), xy, xytext=(5, 3),
                            textcoords="offset points", fontsize=7, color="tab:blue")
    ax.axhline(0, color="0.85", lw=0.8)
    ax.axvline(0, color="0.85", lw=0.8)
    ax.plot([-0.5, 0.5], [0, 0], "k-", lw=3, alpha=0.4, label="shoulders")
    ax.set_xlabel("x (shoulder widths, + = towards signer's left)")
    ax.set_ylabel("y (shoulder widths, + = up)")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def segmentation_figure(items, hand, path):
    """items: list of (name, F). Speed curve with hold/move/rest/missing shading."""
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 1.9 * len(items)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, (name, F) in zip(axes, items):
        t = F["timestamps_ms"] / 1000
        labels = F[f"segment_labels_{hand}"]
        dt = 1 / float(F["fps"])
        for k, lab in enumerate(labels):
            ax.axvspan(t[k] - dt / 2, t[k] + dt / 2, color=SEG_COLOURS[str(lab)], lw=0)
        ax.plot(t, F[f"movement_{hand}"][:, 6], "k.-", lw=1, ms=3, label="speed")
        ax.plot(t, F[f"movement_{hand}"][:, 1], "g-", lw=1, label="palm y")
        a, b = F[f"active_range_{hand}"]
        if a >= 0:
            ax.axvline(t[a] - dt / 2, color="r", lw=1)
            ax.axvline(t[b] + dt / 2, color="r", lw=1)
        ax.axhline(0.6, color="b", ls=":", lw=0.8)
        ax.set_ylabel("sw/s | sw", fontsize=8)
        ax.set_title(f"{name} ({hand} hand): grey=rest blue=hold orange=move white=missing; "
                     "red lines = active range; dotted = hold threshold", fontsize=8)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cleaning_figure(raw_xy, clean, hand, name, path):
    """Palm x/y in pixels: raw detections vs cleaned, with interpolated frames marked."""
    t = clean["timestamps_ms"] / 1000
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for k, lab in enumerate(("x (px)", "y (px)")):
        ax = axes[k]
        ax.plot(t, raw_xy[:, k], "o", ms=4, mfc="none", label="raw detection")
        ax.plot(t, clean[f"{hand}_px"][:, [0, 5, 9, 13, 17]].mean(1)[:, k], "-", label="cleaned")
        interp = clean[f"{hand}_interpolated"]
        ax.plot(t[interp], clean[f"{hand}_px"][interp][:, [0, 5, 9, 13, 17]].mean(1)[:, k], "x",
                color="r", label="interpolated")
        rej = clean[f"{hand}_rejected"]
        if rej.any():
            ax.plot(t[rej], raw_xy[rej, k], "k*", ms=9, label="rejected")
        ax.set_ylabel(lab)
    axes[0].set_title(f"{name}: {hand} palm centre, raw vs cleaned")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

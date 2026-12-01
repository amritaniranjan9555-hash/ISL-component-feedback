#!/usr/bin/env python3
"""
ISL learner feedback prototype (command line).

Choose a sign, give an attempt (webcam recording, video file or landmark
file), and get component-wise results and feedback for handshape, hand
location, movement and palm orientation.

    # on the HPC (MediaPipe -> compute node), from a video:
    srun -p rtx --cpus-per-task=4 --mem=8G --time=00:15:00 \
        python scripts/isl_feedback.py --sign "Thank you" --video attempt.mp4

    # from an existing landmark file (any node, NumPy only):
    python scripts/isl_feedback.py --sign "Thank you" --landmarks landmarks/.../X.npz

    # on a local machine with a webcam and the same environment:
    python scripts/isl_feedback.py --sign "Thank you" --record --seconds 4

Without --sign, the available signs are listed and you are asked to choose.
Outputs go to feedback_outputs/<name>_<timestamp>/:
    report.txt, report.html (open in a browser), assessment.json,
    feedback.json, landmarks.npz / prepared.mp4 (video input), figures.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from isl.assess import assess  # noqa: E402
from isl.feedback import build_feedback, render_text  # noqa: E402
from isl.landmarks_io import PROJECT_DIR, load_landmarks, project_path, read_inventory  # noqa: E402
from isl.reference_bank import BANK_ROOT  # noqa: E402


def available_banks():
    banks = {}
    for d in sorted(BANK_ROOT.glob("*/manifest.json")):
        m = json.loads(d.read_text())
        if (d.parent / "dtw" / "variability.json").exists():
            banks[m["sign_name"]] = d.parent
    return banks


def choose_sign(sign, banks):
    if sign:
        for name, path in banks.items():
            if sign.strip().lower() in (name.lower(), path.name.split("_")[0]):
                return name, path
        sys.exit(f"No reference bank for sign {sign!r}. Available: {', '.join(banks)}")
    names = list(banks)
    print("Available signs:")
    for i, n in enumerate(names, 1):
        print(f"  {i}. {n}")
    choice = input("Choose a sign number: ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(names):
        sys.exit("invalid choice")
    return names[int(choice) - 1], banks[names[int(choice) - 1]]


def reference_source_for(path):
    """If the input is one of the dataset videos (preprocessed or original) or
    their landmark file, return its inventory file_path, so that recording
    can be excluded from its own reference set (leave-one-out)."""
    try:
        rel = str(Path(path).resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return None
    for row in read_inventory():
        lm = "landmarks/" + "/".join(Path(row["file_path"]).parts[1:])
        if rel in (row["file_path"], row.get("original_path", ""), str(Path(lm).with_suffix(".npz"))):
            return row["file_path"]
    return None


def run_attempt(sign_name, bank, out, video=None, landmarks=None, record=False, seconds=4.0,
                camera="0", flip=False, preview=True, exclude_source=None, verbose=True):
    """Full prototype path for one attempt; returns (result, feedback, text).
    Used by the CLI below and by scripts/validate_feedback.py."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    meta = {"sign": sign_name, "bank": str(bank)}
    say = print if verbose else (lambda *a, **k: None)

    if landmarks:
        lm_path = project_path(landmarks)
        input_label = str(landmarks)
        exclude = exclude_source or reference_source_for(lm_path)
    else:
        from isl.extraction import extract_to_npz
        from isl.video_io import prepare_video, record_webcam
        if record:
            say(f"Recording {seconds:.1f} s from camera {camera} ...")
            video_path, rec = record_webcam(out / "recorded.mp4", seconds, camera,
                                            flip=flip, show=preview)
            meta["recording"] = rec
            input_label = f"webcam recording ({camera})"
            exclude = exclude_source
            flip_now = False                       # already applied while recording
        else:
            video_path = project_path(video)
            input_label = str(video)
            exclude = exclude_source or reference_source_for(video_path)
            flip_now = flip
        prepared, info = prepare_video(video_path, out / "prepared.mp4", flip=flip_now)
        meta["video"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in info.items()}
        say("Extracting landmarks (" + ("converted to 15 fps / 640x480 box" if info.get("converted")
                                         else "video already in reference format") + ") ...")
        lm_path = extract_to_npz(prepared, out / "landmarks.npz", source_label=input_label)
    return _assess_and_report(lm_path, bank, exclude, input_label, meta, out)


def _make_figures(result, internals, out):
    """Per hand: palm path vs all references, and the movement DTW alignment
    with the closest reference. Returns [(caption, png path)]."""
    from isl.plots import alignment_figure, trajectory_figure
    figures = []
    for hand, h in result["hands"].items():
        per_ref = internals["per_reference"][hand]
        usable = [r for r, _ in per_ref]
        if not usable:
            continue
        p = out / f"trajectory_{hand}.png"
        trajectory_figure(internals["arrays"], usable, hand, p,
                          f"{hand} hand palm path vs {len(usable)} references (body coordinates)",
                          internals["clean"]["pose_body"])
        figures.append((f"{hand.capitalize()} hand: palm path compared with the reference signers", p))
        best = [(res["movement"].distance, r, res) for r, res in per_ref if res["movement"].distance is not None]
        if best:
            _, r, res = min(best, key=lambda x: x[0])
            rname = Path(r["entry"]["source_path"]).stem
            p = out / f"alignment_{hand}_vs_{rname}.png"
            attempt_seg = {"labels": internals["arrays"][f"segment_labels_{hand}"],
                           "active_range": h["alignment_with_closest"]["attempt_active_range"]}
            alignment_figure(internals["arrays"], attempt_seg, r["F"], r["seg"][hand], hand,
                             res["movement"], ("attempt", rname), p, result["compare_params"]["window"])
            figures.append((f"{hand.capitalize()} hand: movement alignment (DTW) with the closest "
                            f"reference {rname}", p))
    return figures


def _assess_and_report(lm_path, bank, exclude, input_label, meta, out):
    """Assess saved landmarks, build feedback and write all report files.
    Figures are optional: a plotting error is printed, never fatal."""
    raw = load_landmarks(lm_path)
    result, internals = assess(raw, bank, exclude_source=exclude, input_label=input_label)
    fb = build_feedback(result)
    result["run"] = meta
    try:
        figures = _make_figures(result, internals, out)
    except Exception as exc:  # figures must never break the feedback
        print(f"(figures failed: {exc})")
        figures = []

    from isl.report_html import render_html
    text = render_text(result, fb)
    (out / "report.txt").write_text(text + "\n")
    (out / "assessment.json").write_text(json.dumps(result, indent=1))
    (out / "feedback.json").write_text(json.dumps(fb, indent=1))
    (out / "report.html").write_text(render_html(result, fb, figures))
    return result, fb, text


def _display_path(path):
    """Path relative to the project when it is inside it, otherwise absolute
    (an --out folder may be anywhere)."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def main():
    ap = argparse.ArgumentParser(description="ISL component-wise feedback prototype")
    ap.add_argument("--sign")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file of the attempt")
    src.add_argument("--record", action="store_true", help="record from a webcam")
    src.add_argument("--landmarks", help="existing landmark .npz (skips MediaPipe)")
    ap.add_argument("--seconds", type=float, default=4.0, help="recording length (--record)")
    ap.add_argument("--camera", default="0", help="camera index or a video file (--record)")
    ap.add_argument("--flip", action="store_true",
                    help="mirror the frames (only if your camera already delivers a mirrored image)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--exclude-source", help="inventory file_path to leave out of the references "
                                             "(detected automatically for dataset videos)")
    ap.add_argument("--out")
    args = ap.parse_args()

    sign, bank = choose_sign(args.sign, available_banks())
    name = Path(args.video or args.landmarks).stem if (args.video or args.landmarks) else "webcam"
    out = project_path(args.out) if args.out else \
        PROJECT_DIR / "feedback_outputs" / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    _, _, text = run_attempt(sign, bank, out, video=args.video, landmarks=args.landmarks,
                             record=args.record, seconds=args.seconds, camera=args.camera,
                             flip=args.flip, preview=not args.no_preview,
                             exclude_source=args.exclude_source)
    print(text)
    print(f"\nSaved to {_display_path(out)}/ (open report.html in a browser)")


if __name__ == "__main__":
    main()

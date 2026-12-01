#!/usr/bin/env python3
"""
Analyse one sign attempt with the experimental tcn_v3 bundle (Phase 0 CLI).
Uses the same code as the web app (app/service.py).

    # from a video (MediaPipe -> compute node):
    srun -p rtx --cpus-per-task=4 --mem=8G --time=00:15:00 \\
        python scripts/analyze_video.py --sign "Thank you" --video attempt.mp4 [--mirrored]
    # from an existing landmark file (any node):
    python scripts/analyze_video.py --sign "Thank you" --landmarks path/to/landmarks.npz

Writes app_data/jobs/<id>/result.json (video mode) or --out (landmark mode)
and prints a short summary. Exit code 2 for a hard error (code + message shown).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.errors import AppError  # noqa: E402
from app.service import analyze_landmark_file, analyze_video  # noqa: E402


def summary(result):
    lines = [f"Sign: {result['sign']}   model: {result['model']['name']} ({result['model']['status']})",
             f"Sign check: {result['sign_check']['status']} (p={result['sign_check']['probability']})"]
    for c in result["components"]:
        if c["status"] == "experimental":
            lines.append(f"  {c['hand']:12s} {c['component']:12s} {c['decision']:24s} p={c['probability']}"
                         + (f"  peak {c['peak_time_s']} s" if c["peak_time_s"] is not None else ""))
        else:
            lines.append(f"  {c['hand']:12s} {c['component']:12s} {c['status']}")
    lines += [f"Warning: {w}" for w in result["warnings"]] + [f"Note: {result['disclaimer']}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--landmarks")
    ap.add_argument("--mirrored", action="store_true", help="flip the video (mirrored recording / left-handed)")
    ap.add_argument("--out", help="landmark mode: where to write result.json")
    args = ap.parse_args()
    t0 = time.time()
    try:
        if args.video:
            job_id, job_dir, result = analyze_video(args.video, args.sign, mirrored=args.mirrored)
            where = job_dir / "result.json"
        else:
            result = analyze_landmark_file(args.landmarks, args.sign)
            where = Path(args.out) if args.out else None
            if where:
                where.parent.mkdir(parents=True, exist_ok=True)
                where.write_text(json.dumps(result, indent=1))
    except AppError as exc:
        print(json.dumps(exc.to_dict(), indent=1))
        sys.exit(2)
    print(summary(result))
    print(f"result: {where}   ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()

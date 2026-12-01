"""Upload checks before and after landmark extraction (limits: configs/app.json)."""

from pathlib import Path

from .errors import AppError


def check_request(sign, filename, size_bytes, signs, limits):
    if sign not in signs:
        raise AppError("UNSUPPORTED_SIGN", f"{sign!r} is not one of {signs}")
    if Path(filename or "").suffix.lower() not in limits["extensions"]:
        raise AppError("INVALID_FILE_TYPE", f"extension of {filename!r}")
    if size_bytes is not None and size_bytes > limits["max_bytes"]:
        raise AppError("FILE_TOO_LARGE", f"{size_bytes} bytes > {limits['max_bytes']}")


def check_video_info(info, limits):
    """info = isl.video_io.video_info(path) (fps, width, height, frames)."""
    fps, frames = info.get("fps") or 0.0, info.get("frames") or 0
    if fps <= 0 or frames <= 0 or not info.get("width") or not info.get("height"):
        raise AppError("VIDEO_UNREADABLE", f"video info {info}")
    duration = frames / fps
    if frames < limits["min_frames"] or duration < limits["min_duration_s"]:
        raise AppError("VIDEO_TOO_SHORT", f"{duration:.2f} s, {frames} frames")
    if duration > limits["max_duration_s"]:
        raise AppError("VIDEO_TOO_LONG", f"{duration:.2f} s")
    if min(info["width"], info["height"]) < limits["min_short_side_px"]:
        raise AppError("VIDEO_TOO_SMALL", f"{info['width']}x{info['height']}")
    return duration


def check_analysis(analysis, limits):
    if analysis["pose_coverage"] < limits["min_pose_coverage"]:
        raise AppError("NO_PERSON_DETECTED", f"pose found in {analysis['pose_coverage']:.0%} of frames")
    if not analysis["signing_detected"]:
        raise AppError("NO_SIGNING_DETECTED", "no active range for the dominant hand")

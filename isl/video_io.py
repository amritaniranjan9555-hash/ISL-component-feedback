"""
Video input for learner attempts: webcam capture and conversion to the
reference video format. Needs OpenCV (imported lazily so the rest of the
package works without it).

The reference videos were made with ffmpeg (scripts/batch_preprocess.sh):
    fps=15, scale=640:480:force_original_aspect_ratio=decrease (even sizes)
prepare_video() reproduces that with OpenCV so an attempt enters
batch_extract_landmarks.extract_video() in the same format:
    * output frame k (time k/15 s) = input frame NEAREST in time
      (like ffmpeg's fps filter, default rounding "near")
    * resize to fit inside 640x480 keeping the aspect ratio, even sizes
    * optional horizontal flip (for cameras that deliver mirrored frames)
If the input already is 15 fps and fits the box (e.g. a preprocessed
reference video), it is used as-is so results are identical to the offline
pipeline.
"""

import time
from pathlib import Path

TARGET_FPS = 15.0
BOX = (640, 480)


def target_size(width, height, box=BOX):
    scale = min(box[0] / width, box[1] / height)
    w = int(width * scale) // 2 * 2
    h = int(height * scale) // 2 * 2
    return max(w, 2), max(h, 2)


def _writer(path, fps, size):
    import cv2
    path = Path(path)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise RuntimeError(f"could not open a video writer for {path}")
    return w


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def needs_conversion(info, flip=False):
    return (flip or abs(info["fps"] - TARGET_FPS) > 0.01
            or target_size(info["width"], info["height"]) != (info["width"], info["height"]))


def resample_frames(frames, times_s, size, flip=False):
    """Pick the frame nearest to every k/15 s and resize. Returns a list."""
    import bisect

    import cv2
    if not frames:
        return []
    t0 = times_s[0]
    rel = [t - t0 for t in times_s]
    n_out = int(round((rel[-1] + (rel[1] - rel[0] if len(rel) > 1 else 1 / TARGET_FPS)) * TARGET_FPS))
    out = []
    for k in range(max(n_out, 1)):
        t = k / TARGET_FPS
        i = bisect.bisect_left(rel, t)
        if i >= len(rel):
            i = len(rel) - 1
        elif i > 0 and (t - rel[i - 1]) <= (rel[i] - t):
            i -= 1
        f = frames[i]
        if flip:
            f = cv2.flip(f, 1)
        if (f.shape[1], f.shape[0]) != size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_CUBIC)
        out.append(f)
    return out


def prepare_video(src, dst, flip=False):
    """Convert `src` to the reference format at `dst` (.mp4). Returns
    (path actually to use, info dict). Pass-through when no change is needed."""
    import cv2
    info = video_info(src)
    if not needs_conversion(info, flip):
        return Path(src), {**info, "converted": False}
    cap = cv2.VideoCapture(str(src))
    fps = info["fps"] if info["fps"] > 0 else 30.0
    frames, times = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        times.append(len(frames) / fps)     # files are treated as constant frame rate
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {src}")
    size = target_size(frames[0].shape[1], frames[0].shape[0])
    out = resample_frames(frames, times, size, flip)
    w = _writer(dst, TARGET_FPS, size)
    for f in out:
        w.write(f)
    w.release()
    return Path(dst), {**info, "converted": True, "output_fps": TARGET_FPS,
                       "output_size": list(size), "output_frames": len(out), "flipped": flip}


def record_webcam(dst, seconds=4.0, camera=0, countdown=3, flip=False, show=True):
    """Record an attempt from a webcam (or any OpenCV source, e.g. a video
    file path - used for testing) and save it in the reference format.

    The preview window is mirrored for the learner's comfort, but the SAVED
    frames are not mirrored (unless flip=True for cameras whose driver already
    mirrors the image), so left/right match the reference videos.
    Frames are timestamped with the wall clock and resampled to 15 fps.
    """
    import cv2
    src = int(camera) if str(camera).isdigit() else str(camera)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera/source {camera!r}")
    is_file = isinstance(src, str)
    file_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else None
    window = "ISL attempt (press q to cancel)"
    try:
        if show and countdown and not is_file:
            end = time.time() + countdown
            while time.time() < end:
                ok, frame = cap.read()
                if not ok:
                    break
                disp = cv2.flip(frame, 1)
                cv2.putText(disp, f"Get ready: {int(end - time.time()) + 1}", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                cv2.imshow(window, disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt("cancelled")
        frames, times = [], []
        start = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = len(frames) / file_fps if is_file and file_fps else time.time() - start
            if t > seconds:
                break
            frames.append(frame)
            times.append(t)
            if show and not is_file:
                disp = cv2.flip(frame, 1)
                cv2.putText(disp, f"REC {seconds - t:0.1f}s", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.imshow(window, disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt("cancelled")
    finally:
        cap.release()
        if show and not is_file:
            cv2.destroyAllWindows()
    if len(frames) < 2:
        raise RuntimeError("no frames recorded")
    size = target_size(frames[0].shape[1], frames[0].shape[0])
    out = resample_frames(frames, times, size, flip)
    w = _writer(dst, TARGET_FPS, size)
    for f in out:
        w.write(f)
    w.release()
    return Path(dst), {"source": str(camera), "recorded_frames": len(frames),
                       "measured_fps": (len(frames) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else None,
                       "output_frames": len(out), "output_size": list(size), "flipped": flip}

"""
Analysis orchestration shared by the CLI (scripts/analyze_video.py) and the
API (Phase 1):

  check request -> save -> video_info + checks -> prepare_video (15 fps, fit
  640x480, optional flip) -> extract_to_npz (MediaPipe, same code as the
  dataset) -> analyze_landmarks (tcn_v3 bundle) -> checks -> feedback policy
  -> Result (schema-validated) -> result.json in the job folder.

All preprocessing and model code is the existing, tested project code; this
module only connects it and maps failures to error codes.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from isl.feedback_policy import apply_policy
from isl.hints import HintReferences
from isl.landmarks_io import PROJECT_DIR, load_landmarks
from isl.model.infer import Bundle, BundleError, analyze_landmarks

from .errors import AppError
from .schemas import Result
from .settings import app_config, bundle_path
from .storage import new_job_dir
from .validation import check_analysis, check_request, check_video_info

_BUNDLE = None
_HINT_REFS = None
_HEIGHT_REFS = None


def get_height_refs(cfg=None):
    """Reference values for the rule-based hand-height check (None if disabled)."""
    global _HEIGHT_REFS
    cfg = cfg or app_config()
    h = cfg["policy"].get("hand_height", {})
    if not h.get("enabled"):
        return None
    if _HEIGHT_REFS is None:
        from isl.hand_height import HeightReferences
        _HEIGHT_REFS = HeightReferences(PROJECT_DIR / h["references"])
    return _HEIGHT_REFS


def get_hint_refs(cfg=None):
    """Reference values for the validated handshape hints (None if disabled)."""
    global _HINT_REFS
    cfg = cfg or app_config()
    h = cfg["policy"].get("hints", {})
    if not h.get("enabled"):
        return None
    if _HINT_REFS is None:
        _HINT_REFS = HintReferences(PROJECT_DIR / h["references"])
    return _HINT_REFS


def get_bundle():
    """Load the model bundle once (hash-checked)."""
    global _BUNDLE
    if _BUNDLE is None:
        try:
            _BUNDLE = Bundle(bundle_path())
        except BundleError as exc:
            raise AppError("MODEL_UNAVAILABLE", str(exc))
    return _BUNDLE


def _hand_quality(q, used):
    if not used:
        return {"status": "not_used", "coverage": float(q["active_coverage"]), "reasons": []}
    return {"status": "ok" if q["usable"] else "not_visible_enough", "coverage": float(q["active_coverage"]),
            "reasons": list(q["reasons"])}


PORTRAIT_TIP = ("Tip: this video is in portrait (upright) format. The model learned from landscape studio "
                "recordings, so results for portrait phone videos are less reliable. For best results record in "
                "landscape with your head to hips in view.")


def recording_tip(video_meta, pol):
    v = video_meta or {}
    if v.get("width_in") and v.get("height_in") and v["height_in"] > v["width_in"]:
        return PORTRAIT_TIP
    return None


def reference_file(bundle, sign):
    """The reference signer's clip for `sign` = the DTW template's source video
    (a fold-5 TRAINING-session recording). None for bundles without templates."""
    t = (bundle.manifest.get("templates") or {}).get("sources") or {}
    signs = getattr(bundle, "signs", None) or []
    src = t.get(str(signs.index(sign))) if sign in signs else None
    p = PROJECT_DIR / src if src else None
    return p if p is not None and p.exists() else None


def reference_info(bundle, sign, hint_refs=None):
    from isl.hints import reference_handshape
    ok = reference_file(bundle, sign) is not None
    d = reference_handshape(sign, "dominant", hint_refs) if hint_refs is not None else None
    return {"available": ok, "url": f"/api/reference/{sign}" if ok else None,
            "handshape": (f"Handshape of the reference signers (average while signing): {d}." if d else None),
            "note": "Reference signer from the dataset the model learned from (one example; signers differ a "
                    "little in normal signing). 'Show me' jumps to the matching moment, found with DTW."}


def build_result(job_id, analysis, video_meta, bundle, cfg, artifacts, attempt_landmarks=None):
    fps = analysis["fps"]
    pol = apply_policy(analysis, cfg["policy"], get_hint_refs(cfg), get_height_refs(cfg))
    tip = recording_tip(video_meta, pol)
    if tip:
        pol["warnings"].append(tip)
    ar = analysis["active_range_frames"]
    m = bundle.manifest
    result = {
        "job_id": job_id, "sign": analysis["sign"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"name": m["model"], "bundle": m["name"], "scheme": m["scheme"], "fold": m["fold"],
                  "members": [mm["seed"] for mm in m["members"]], "status": "experimental",
                  "evaluation": m["evaluation"]},
        "video": video_meta,
        "quality": {"pose_coverage": round(analysis["pose_coverage"], 3),
                    "signing_detected": analysis["signing_detected"],
                    "active_range_s": None if ar is None else [round(ar[0] / fps, 2), round((ar[1] + 1) / fps, 2)],
                    "hands": {"dominant": _hand_quality(analysis["hand_quality"]["dominant"], True),
                              "nondominant": _hand_quality(analysis["hand_quality"]["nondominant"],
                                                           analysis["two_handed_sign"])}},
        "segments": [{"label": lab, "start_s": round(a / fps, 2), "end_s": round((b + 1) / fps, 2)}
                     for lab, a, b in analysis["segments_dominant"]],
        **pol,
        "reference": reference_info(bundle, analysis["sign"], get_hint_refs(cfg)),
        "artifacts": artifacts,
    }
    if attempt_landmarks is not None:                   # drawing data only (app/comparison.py)
        from .comparison import build_comparison
        result["comparison"] = build_comparison(analysis, bundle, attempt_landmarks,
                                                mirrored=bool((video_meta or {}).get("mirrored")))
    return Result(**result).model_dump()


def analyze_landmark_file(landmarks_path, sign, job_id="cli", video_meta=None, cfg=None):
    """Analysis from an existing landmark file (no video, no MediaPipe)."""
    cfg = cfg or app_config()
    bundle = get_bundle()
    check_request(sign, "x.mp4", None, bundle.signs, cfg["limits"])
    raw = load_landmarks(landmarks_path)
    analysis = analyze_landmarks(bundle, raw, sign)
    check_analysis(analysis, cfg["limits"])
    meta = video_meta or {"filename": Path(landmarks_path).name, "fps_in": float(raw["fps"]),
                          "frames_in": int(analysis["n_frames"]), "width_in": int(raw["width"]),
                          "height_in": int(raw["height"]), "duration_s": round(analysis["n_frames"] / analysis["fps"], 2),
                          "converted": False, "mirrored": False, "frames_processed": int(analysis["n_frames"]),
                          "fps_processed": float(analysis["fps"])}
    return build_result(job_id, analysis, meta, bundle, cfg, {"landmarks": str(landmarks_path)},
                        attempt_landmarks=landmarks_path)


def analyze_video(video_path, sign, mirrored=False, filename=None, jobs_root=None):
    """Full analysis of an uploaded / given video. Returns (job_id, job_dir, result).
    Raises AppError for hard errors (the job folder keeps an error.json)."""
    from isl.extraction import extract_to_npz          # MediaPipe + OpenCV (compute node)
    from isl.video_io import prepare_video, video_info
    cfg = cfg_limits = app_config()
    limits = cfg_limits["limits"]
    bundle = get_bundle()
    video_path = Path(video_path)
    filename = filename or video_path.name
    check_request(sign, filename, video_path.stat().st_size, bundle.signs, limits)
    job_id, job_dir = new_job_dir(jobs_root) if jobs_root else new_job_dir()
    try:
        upload = job_dir / ("upload" + Path(filename).suffix.lower())
        shutil.copyfile(video_path, upload)
        try:
            info = video_info(upload)
        except RuntimeError as exc:
            raise AppError("VIDEO_UNREADABLE", str(exc))
        duration = check_video_info(info, limits)
        try:
            prepared, pinfo = prepare_video(upload, job_dir / "prepared.mp4", flip=mirrored)
        except RuntimeError as exc:
            raise AppError("VIDEO_UNREADABLE", str(exc))
        lm = extract_to_npz(prepared, job_dir / "landmarks.npz", source_label=f"upload:{job_id}")
        raw = load_landmarks(lm)
        analysis = analyze_landmarks(bundle, raw, sign)
        check_analysis(analysis, limits)
        meta = {"filename": filename, "fps_in": round(float(info["fps"]), 3), "frames_in": int(info["frames"]),
                "width_in": int(info["width"]), "height_in": int(info["height"]), "duration_s": round(duration, 2),
                "converted": bool(pinfo["converted"]), "mirrored": bool(mirrored),
                "frames_processed": int(analysis["n_frames"]), "fps_processed": float(analysis["fps"])}
        result = build_result(job_id, analysis, meta, bundle, cfg, {"landmarks": "landmarks.npz",
                                                                    "upload": upload.name},
                              attempt_landmarks=lm)
        (job_dir / "result.json").write_text(json.dumps(result, indent=1))
        return job_id, job_dir, result
    except AppError as exc:
        (job_dir / "error.json").write_text(json.dumps(exc.to_dict(), indent=1))
        raise
    except Exception as exc:                            # unexpected: keep the details for the logs
        err = AppError("PROCESSING_FAILED", f"{type(exc).__name__}: {exc}")
        (job_dir / "error.json").write_text(json.dumps(err.to_dict(), indent=1))
        raise err from exc

"""
FastAPI app for the ISL learner-feedback prototype (Phase 1).

Routes
  GET  /api/health                 liveness + whether the model bundle loads
  GET  /api/signs                  the 9 signs, display policy, limits, disclaimer, limitations
  POST /api/analyze                multipart: video (file), sign (str), mirrored (bool)
                                   -> app.service.analyze_video (Phase 0, unchanged)
  GET  /api/jobs/{job_id}/result   the stored result.json of a finished job
  /                                static frontend (web/)

One analysis at a time (MediaPipe is CPU-heavy): a second request while one is
running gets BUSY (429). All failures are AppError -> {"error": {...}}.
Run (compute node):  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import json
import re
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from isl.landmarks_io import PROJECT_DIR

from . import service
from .errors import AppError
from .settings import JOBS_DIR, app_config
from .validation import check_request

WEB_DIR = PROJECT_DIR / "web"
UPLOAD_TMP = PROJECT_DIR / "app_data" / "incoming"          # git-ignored
JOB_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{8}$")
CHUNK = 1 << 20


def create_app(jobs_root=None):
    app = FastAPI(title="ISL learner feedback (experimental prototype)", docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")
    app.state.lock = threading.Lock()
    app.state.jobs_root = Path(jobs_root) if jobs_root else JOBS_DIR

    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError):
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.get("/api/health")
    def health():
        try:
            b = service.get_bundle()
            return {"status": "ok", "model": b.manifest["model"], "bundle": b.manifest["name"]}
        except AppError as exc:
            return JSONResponse(status_code=exc.http_status, content={"status": "unavailable", **exc.to_dict()})

    @app.get("/api/signs")
    def signs():
        cfg = app_config()
        b = service.get_bundle()
        pol = cfg["policy"]
        return {
            "signs": [{"name": s, "two_handed": s in b.two_handed} for s in b.signs],
            "components": {c: {"display": r["display"], "reason": r.get("reason")}
                           for c, r in pol["components"].items()},
            "limits": {k: cfg["limits"][k] for k in ("extensions", "max_bytes", "min_duration_s", "max_duration_s")},
            "model": {"name": b.manifest["model"], "status": "experimental"},
            "disclaimer": pol["disclaimer"], "limitations": pol["limitations"],
        }

    @app.post("/api/analyze")
    def analyze(video: UploadFile = File(...), sign: str = Form(...), mirrored: bool = Form(False)):
        cfg = app_config()
        bundle = service.get_bundle()
        check_request(sign, video.filename, None, bundle.signs, cfg["limits"])   # cheap checks first
        if not app.state.lock.acquire(blocking=False):
            raise AppError("BUSY")
        tmp = None
        try:
            UPLOAD_TMP.mkdir(parents=True, exist_ok=True)
            tmp = UPLOAD_TMP / f"{uuid.uuid4().hex}{Path(video.filename).suffix.lower()}"
            size = 0
            with open(tmp, "wb") as f:                                         # stream, enforce max size
                while True:
                    block = video.file.read(CHUNK)
                    if not block:
                        break
                    size += len(block)
                    if size > cfg["limits"]["max_bytes"]:
                        raise AppError("FILE_TOO_LARGE", f"> {cfg['limits']['max_bytes']} bytes")
                    f.write(block)
            _, _, result = service.analyze_video(tmp, sign, mirrored=mirrored, filename=video.filename,
                                                 jobs_root=app.state.jobs_root)
            return result
        finally:
            if tmp is not None and tmp.exists():
                tmp.unlink()
            app.state.lock.release()

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str):
        if not JOB_ID.match(job_id):                                           # no path traversal
            return JSONResponse(status_code=404, content={"error": {"code": "NOT_FOUND",
                                                                    "message": "Unknown job.", "detail": None}})
        p = app.state.jobs_root / job_id / "result.json"
        if not p.exists():
            return JSONResponse(status_code=404, content={"error": {"code": "NOT_FOUND",
                                                                    "message": "Unknown job.", "detail": None}})
        return json.loads(p.read_text())

    @app.get("/api/reference/{sign}")
    def reference(sign: str):
        b = service.get_bundle()
        p = service.reference_file(b, sign) if sign in b.signs else None   # whitelist: bundle signs only
        if p is None:
            return JSONResponse(status_code=404, content={"error": {"code": "NOT_FOUND",
                                                                    "message": "No reference clip.", "detail": None}})
        return FileResponse(p, media_type="video/mp4")

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


app = create_app()


def cleanup_incoming():
    """Remove partial uploads left by a crash (call at startup if wanted)."""
    if UPLOAD_TMP.exists():
        shutil.rmtree(UPLOAD_TMP)

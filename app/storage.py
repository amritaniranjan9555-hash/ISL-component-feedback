"""One folder per analysis job under app_data/jobs/<id>/ (git-ignored)."""

import shutil
import time
import uuid
from pathlib import Path

from .settings import JOBS_DIR


def new_job_dir(root=JOBS_DIR):
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    d = Path(root) / job_id
    d.mkdir(parents=True, exist_ok=False)
    return job_id, d


def cleanup(root=JOBS_DIR, max_age_hours=24.0):
    """Delete job folders older than max_age_hours. Returns the number removed."""
    root, n = Path(root), 0
    if not root.exists():
        return 0
    cutoff = time.time() - max_age_hours * 3600
    for d in root.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d)
            n += 1
    return n

"""Paths and limits for the prototype (configs/app.json)."""

import json
from functools import lru_cache
from pathlib import Path

from isl.landmarks_io import PROJECT_DIR

CONFIG_PATH = PROJECT_DIR / "configs" / "app.json"
JOBS_DIR = PROJECT_DIR / "app_data" / "jobs"          # git-ignored


@lru_cache(maxsize=1)
def app_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text())


def bundle_path(cfg=None):
    cfg = cfg or app_config()
    return PROJECT_DIR / cfg["bundle_manifest"]

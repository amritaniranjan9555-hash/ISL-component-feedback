"""
Data splits and per-fold statistics.

Signer identities are unknown in INCLUDE; recording sessions S1-S6
(reports/recording_sessions.csv) are the signer proxy. Two schemes:

  "loso6"   : 6 folds, test = one session, validation = the next session in
              the cycle (S1->S2, ..., S6->S1), train = the other 4.
  "merged5" : S1 and S2 merged into one group (they may be the same person,
              same camera and framing), giving 5 folds.

Rules enforced here (and tested):
  * a clip belongs to exactly one test fold;
  * within a fold, train / validation / test sessions are disjoint;
  * everything fitted on data (scalers, prototypes, thresholds, synthetic
    error sources) must use ONLY the fold's training clips -> fit_scaler()
    takes the training clip list explicitly.
"""

import csv
import json
from pathlib import Path

import numpy as np

from .landmarks_io import PROJECT_DIR, read_inventory

SESSIONS = ("S1", "S2", "S3", "S4", "S5", "S6")


def session_map():
    with open(PROJECT_DIR / "reports" / "recording_sessions.csv", newline="") as f:
        return {r["file_path"]: r["session_id"] for r in csv.DictReader(f)}


def groups_for(scheme):
    if scheme == "loso6":
        return [[s] for s in SESSIONS]
    if scheme == "merged5":
        return [["S1", "S2"], ["S3"], ["S4"], ["S5"], ["S6"]]
    raise ValueError(scheme)


def build_folds(scheme="loso6"):
    """Return a JSON-serialisable fold definition over all inventory clips."""
    sess = session_map()
    groups = groups_for(scheme)
    clips = [{"file_path": r["file_path"], "sign_id": r["sign_id"], "sign_name": r["sign_name"],
              "session": sess[r["file_path"]]} for r in read_inventory()]
    folds = []
    for k, test_g in enumerate(groups):
        val_g = groups[(k + 1) % len(groups)]
        train_g = [s for g in groups if g is not test_g and g is not val_g for s in g]
        role = {}
        for c in clips:
            s = c["session"]
            role[c["file_path"]] = "test" if s in test_g else "val" if s in val_g else "train"
        folds.append({"fold": k, "test_sessions": test_g, "val_sessions": val_g,
                      "train_sessions": train_g, "role": role})
    return {"scheme": scheme, "n_clips": len(clips), "clips": clips, "folds": folds}


def clips_with_role(folds_def, fold, role):
    roles = folds_def["folds"][fold]["role"]
    return [c for c in folds_def["clips"] if roles[c["file_path"]] == role]


def save_folds(path, folds_def):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(folds_def, indent=1))


def load_folds(path):
    return json.loads(Path(path).read_text())


def fit_scaler(X_list, M_list, group_slices):
    """Per-feature mean/std over VALID frames of the given (training) clips only.
    X_list: list of (T, D) arrays (NaN where missing); M_list: (T, G) masks;
    group_slices: list of (mask column, slice of feature columns)."""
    D = X_list[0].shape[1]
    sums, sq, n = np.zeros(D), np.zeros(D), np.zeros(D)
    for X, M in zip(X_list, M_list):
        for g, sl in group_slices:
            rows = M[:, g]
            if rows.any():
                v = X[rows][:, sl].astype(np.float64)
                sums[sl] += v.sum(0)
                sq[sl] += (v ** 2).sum(0)
                n[sl] += rows.sum()
    mean = sums / np.maximum(n, 1)
    std = np.sqrt(np.maximum(sq / np.maximum(n, 1) - mean ** 2, 0))
    std = np.where(std < 1e-6, 1.0, std)          # constant features are left unscaled
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "n_frames": n.astype(int)}

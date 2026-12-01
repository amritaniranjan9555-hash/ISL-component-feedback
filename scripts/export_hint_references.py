#!/usr/bin/env python3
"""
Export the reference values for the enabled measured handshape hints.

  * enabled hint types = "passing_hint_types" of the COMMITTED Phase C
    validation (reports/hints/direction_hint_validation.json); nothing else;
  * reference values = isl.descriptors.hand_descriptors of the usable REAL clips
    of each sign from the bundle fold's TRAINING sessions (loso6 fold 5:
    S2-S5) -- the same selection the validation used (never validation/test);
  * non-dominant references only for signs whose non-dominant hand is analysed.

Output: configs/bundles/tcn_v3_hint_references.json (small; git-tracked)
    python scripts/export_hint_references.py
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from isl.descriptors import hand_descriptors  # noqa: E402
from isl.dl2_data import sign_sources  # noqa: E402
from isl.features_v2 import role_hands  # noqa: E402
from isl.hints import parse_hint_type  # noqa: E402

VALIDATION = ROOT / "reports" / "hints" / "direction_hint_validation.json"
OUT = ROOT / "configs" / "bundles" / "tcn_v3_hint_references.json"


def main():
    bundle = json.loads((ROOT / "configs" / "bundles" / "tcn_v3_bundle.json").read_text())
    val = json.loads(VALIDATION.read_text())
    assert val["fold"] == bundle["fold"] and val["scheme"] == bundle["scheme"]
    enabled = sorted(val["passing_hint_types"])
    for ht in enabled:                                       # every passing type must meet both gates
        d = val["display_condition"][ht]
        assert d["gate"] == "PASS" and d["agreement"] >= 0.80 and d["wrong_rate"] <= 0.10, ht
    descriptors = sorted({parse_hint_type(ht)[0] for ht in enabled})
    role = json.loads((ROOT / "configs" / f"folds_{bundle['scheme']}.json").read_text())["folds"][bundle["fold"]]["role"]
    roles = role_hands(bundle["dominant_hand"])
    refs = {}
    for sign in bundle["signs"]:
        items, _ = sign_sources(sign)
        train = [i for i in items if i["usable"] and role[i["file_path"]] == "train"]
        refs[sign] = {"n_reference_clips": len(train), "values": {}}
        for r, hand in roles.items():
            if r == "nondominant" and sign not in bundle["two_handed_signs"]:
                continue
            D = [hand_descriptors(i["F"], hand) for i in train]
            refs[sign]["values"][r] = {name: [d.get(name) for d in D] for name in descriptors}
    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "export_git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True).stdout.strip(),
        "bundle": bundle["name"], "scheme": bundle["scheme"], "fold": bundle["fold"],
        "reference_sessions": bundle["sessions"]["train"],
        "validation_report": str(VALIDATION.relative_to(ROOT)),
        "validation_report_sha256": hashlib.sha256(VALIDATION.read_bytes()).hexdigest(),
        "enabled_hint_types": enabled,
        "references": refs,
    }
    OUT.write_text(json.dumps(out, indent=1))
    print("enabled:", enabled)
    print({s: v["n_reference_clips"] for s, v in refs.items()})
    print("written", OUT)


if __name__ == "__main__":
    main()

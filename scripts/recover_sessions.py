#!/usr/bin/env python3
"""
Recover RECORDING SESSIONS (not signer identities) from the metadata stored
inside the original INCLUDE .MOV files. Read-only; inventory.csv is NOT
modified and signer_id stays unknown.

Evidence used (per original .MOV, from the QuickTime header):
  * mvhd creation time (seconds resolution) and the Canon 'udta' block
    (camera model, body serial number, lens serial, capture date-time)
  * the sign folder (48..56)

Session rule (deterministic): per camera body serial, sort clips by capture
time; a new session starts when the sign number goes DOWN (the signer starts
again at "Hello") or when the gap to the previous clip exceeds --max-gap
seconds (default 600). Sessions are numbered S1.. in order of their first clip.

What a session means: one uninterrupted pass through the 9 greetings in
order, 3-4 repetitions each, by one person in front of one camera. It is a
strong proxy for "same signer", but NOT proof: the same person may have
recorded more than one session. No names or identities are inferred.

    python scripts/recover_sessions.py            # NumPy-free, a few seconds
Writes reports/recording_sessions.csv and reports/recording_sessions.md.
"""

import argparse
import csv
import datetime as dt
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from create_inventory import _find_child, _iter_boxes, _read_moov  # noqa: E402

EPOCH = dt.datetime(1904, 1, 1)


def mov_metadata(path):
    moov = _read_moov(path)
    mv = _find_child(moov, 0, len(moov), b"mvhd")
    if moov[mv[0]] == 1:
        created = struct.unpack(">Q", moov[mv[0] + 4:mv[0] + 12])[0]
    else:
        created = struct.unpack(">I", moov[mv[0] + 4:mv[0] + 8])[0]
    out = {"created": EPOCH + dt.timedelta(seconds=created), "camera_model": "", "body_serial": "",
           "exif_datetime": ""}
    udta = _find_child(moov, 0, len(moov), b"udta")
    if udta:
        strings = [s.decode("ascii") for s in re.findall(rb"[ -~]{5,}", moov[udta[0]:min(udta[1], udta[0] + 4000)])]
        models = [s for s in strings if s.startswith("Canon EOS")]
        out["camera_model"] = models[0] if models else ""
        dates = [s for s in strings if re.fullmatch(r"\d{4}:\d\d:\d\d \d\d:\d\d:\d\d", s)]
        out["exif_datetime"] = dates[0] if dates else ""
        # body serial: the 12-digit number that follows the lens model string
        serials = [s for s in strings if re.fullmatch(r"\d{12}", s)]
        out["body_serial"] = serials[0] if serials else ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gap", type=float, default=600.0)
    args = ap.parse_args()
    inv = list(csv.DictReader(open(ROOT / "inventory.csv")))
    recs = []
    for r in inv:
        meta = mov_metadata(ROOT / r["original_path"])
        recs.append({"file_path": r["file_path"], "original_path": r["original_path"],
                     "sign_id": int(r["sign_id"]), "sign_folder": r["sign_folder"], **meta})

    by_cam = defaultdict(list)
    for r in recs:
        by_cam[r["body_serial"]].append(r)
    runs = []
    for cam, items in by_cam.items():
        items.sort(key=lambda r: r["created"])
        cur = []
        for r in items:
            if cur and (r["sign_id"] < cur[-1]["sign_id"]
                        or (r["created"] - cur[-1]["created"]).total_seconds() > args.max_gap):
                runs.append(cur)
                cur = []
            cur.append(r)
        runs.append(cur)
    runs.sort(key=lambda run: run[0]["created"])
    for k, run in enumerate(runs, 1):
        for pos, r in enumerate(run):
            r["session_id"] = f"S{k}"
            r["position_in_session"] = pos
            r["session_start"] = run[0]["created"].isoformat(sep=" ")

    out_csv = ROOT / "reports" / "recording_sessions.csv"
    cols = ["file_path", "original_path", "sign_folder", "session_id", "position_in_session",
            "created", "exif_datetime", "camera_model", "body_serial", "signer_id", "evidence"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(recs, key=lambda r: (r["session_id"][1:].zfill(3), r["position_in_session"])):
            w.writerow({**{k: r.get(k, "") for k in cols}, "created": r["created"].isoformat(sep=" "),
                        "signer_id": "unknown",
                        "evidence": "MOV mvhd creation time + Canon udta camera body serial + sign order"})

    lines = ["# Recording sessions recovered from .MOV metadata", "",
             "Signer identities are NOT available in INCLUDE metadata, filenames or folder structure. "
             "`signer_id` remains **unknown**. Sessions below are recording sessions, a proxy for signer.", "",
             "| session | camera | body serial | start | end | clips | clips per sign (48..56) | 'Thank you' clips |",
             "|---|---|---|---|---|---|---|---|"]
    for k, run in enumerate(runs, 1):
        per = Counter(r["sign_id"] for r in run)
        ty = [Path(r["file_path"]).stem for r in run if r["sign_id"] == 55]
        lines.append(f"| S{k} | {run[0]['camera_model']} | {run[0]['body_serial']} | "
                     f"{run[0]['created']:%H:%M:%S} | {run[-1]['created']:%H:%M:%S} | {len(run)} | "
                     f"{' '.join(str(per.get(s, 0)) for s in range(48, 57))} | {', '.join(ty)} |")
    lines += ["", f"All clips dated {runs[0][0]['created']:%Y-%m-%d}. Rule: per camera, new session when the "
              f"sign number decreases or the gap exceeds {args.max_gap:.0f} s.",
              f"Clips without a camera serial: {sum(1 for r in recs if not r['body_serial'])}."]
    (ROOT / "reports" / "recording_sessions.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

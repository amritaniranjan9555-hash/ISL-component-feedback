#!/usr/bin/env python3
"""
Create an inventory (CSV + text summary) of the sign videos in the project.

What it does
------------
Recursively scans a video folder (default: preprocessed/Greetings) and, for
every video, records the sign name, path, duration, FPS, resolution and frame
count. Videos are only READ - nothing is modified, moved or deleted.

Expected layout:   <root>/<sign folder>/<video file>
                   e.g. preprocessed/Greetings/55. Thank you/MVI_0062.mp4

How metadata is read (two "backends")
-------------------------------------
* header (default): reads the small index ("moov" box) stored inside every
  MP4/MOV file. No frames are decoded, so it is fast, needs only the Python
  standard library, and works on the HPC login node (where OpenCV fails to
  load because libGL.so.1 is missing).
* opencv: asks OpenCV for the same values. Useful as a cross-check, but must
  be run on a compute node.

Usage (from the project folder)
-------------------------------
    python scripts/create_inventory.py
    python scripts/create_inventory.py --root extracted/Greetings \
        --output inventory_original.csv
    python scripts/create_inventory.py --backend opencv --output /tmp/check.csv

An existing output file is never overwritten unless --overwrite is given.
"""

import argparse
import csv
import os
import statistics
import struct
import sys
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}

CSV_COLUMNS = [
    "sign_id",          # number prefix of the sign folder, e.g. "55"
    "sign_name",        # e.g. "Thank you"
    "sign_folder",      # folder name as on disk, e.g. "55. Thank you"
    "category",         # e.g. "Greetings"
    "filename",
    "file_path",        # relative to the project folder
    "original_path",    # matching original video under extracted/, if found
    "duration_s",
    "fps",
    "width",
    "height",
    "frame_count",
    "rotation_deg",     # only reported by the header backend
    "file_size_bytes",
    "readable",         # True / False
    "error",            # reason if not readable
    "signer_id",        # intentionally left blank for manual annotation
]


# ---------------------------------------------------------------------------
# Backend 1: read MP4/MOV container headers (standard library only)
# ---------------------------------------------------------------------------
# An MP4/MOV file is a sequence of "boxes". Each box starts with an 8-byte
# header: 4 bytes size + 4 bytes type (e.g. b"moov"). The "moov" box holds an
# index describing every track, which is all we need here.

CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"}


def _iter_boxes(data, start=0, end=None):
    """Yield (box_type, content_start, content_end) for boxes in data[start:end]."""
    end = len(data) if end is None else end
    pos = start
    while pos + 8 <= end:
        size, box_type = struct.unpack(">I4s", data[pos:pos + 8])
        header = 8
        if size == 1:                       # 64-bit size follows
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            header = 16
        elif size == 0:                     # box runs to end of parent
            size = end - pos
        if size < header or pos + size > end:
            raise ValueError(f"corrupt box '{box_type!r}' at offset {pos}")
        yield box_type, pos + header, pos + size
        pos += size


def _find_child(data, start, end, wanted):
    for box_type, c_start, c_end in _iter_boxes(data, start, end):
        if box_type == wanted:
            return c_start, c_end
    return None


def _read_moov(path):
    """Return the raw bytes of the top-level 'moov' box (without its header).

    All top-level boxes are walked (only their 8-16 byte headers are read), so
    a file that was cut short - e.g. an interrupted copy - is reported as
    truncated even when its index is intact.
    """
    moov = None
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        pos = 0
        while pos + 8 <= file_size:
            f.seek(pos)
            header = f.read(16)
            if len(header) < 8:
                break
            size, box_type = struct.unpack(">I4s", header[:8])
            header_len = 8
            if size == 1:
                size = struct.unpack(">Q", header[8:16])[0]
                header_len = 16
            elif size == 0:
                size = file_size - pos
            if size < header_len:
                raise ValueError(f"corrupt top-level box at offset {pos}")
            if pos + size > file_size:
                raise ValueError(
                    f"file truncated: '{box_type.decode('latin-1')}' box needs "
                    f"{pos + size} bytes but file has {file_size}")
            if box_type == b"moov":
                f.seek(pos + header_len)
                moov = f.read(size - header_len)
            pos += size
    if moov is None:
        raise ValueError("no 'moov' box found (not a valid/complete MP4/MOV file)")
    return moov


def _timescale_duration(data, start):
    """Parse timescale and duration from an mvhd/mdhd box body."""
    version = data[start]
    if version == 1:
        timescale, duration = struct.unpack(">IQ", data[start + 20:start + 32])
    else:
        timescale, duration = struct.unpack(">II", data[start + 12:start + 20])
    return timescale, duration


def _rotation_from_tkhd(data, start):
    version = data[start]
    matrix_offset = start + (52 if version == 1 else 40)
    a, b = struct.unpack(">ii", data[matrix_offset:matrix_offset + 8])
    if a == 0 and b == 65536:
        return 90
    if a == 0 and b == -65536:
        return 270
    if a == -65536 and b == 0:
        return 180
    return 0


def probe_header(path):
    """Read video metadata from MP4/MOV headers without decoding frames."""
    moov = _read_moov(path)

    for box_type, t_start, t_end in _iter_boxes(moov):
        if box_type != b"trak":
            continue
        mdia = _find_child(moov, t_start, t_end, b"mdia")
        if mdia is None:
            continue
        hdlr = _find_child(moov, *mdia, b"hdlr")
        if hdlr is None or moov[hdlr[0] + 8:hdlr[0] + 12] != b"vide":
            continue                                    # not the video track

        mdhd = _find_child(moov, *mdia, b"mdhd")
        minf = _find_child(moov, *mdia, b"minf")
        stbl = _find_child(moov, *minf, b"stbl") if minf else None
        if mdhd is None or stbl is None:
            raise ValueError("video track is missing mdhd/stbl boxes")

        timescale, duration_units = _timescale_duration(moov, mdhd[0])
        if timescale == 0:
            raise ValueError("video track has timescale 0")
        duration = duration_units / timescale

        # Frame count = number of samples in the sample-size table.
        stsz = _find_child(moov, *stbl, b"stsz")
        stz2 = _find_child(moov, *stbl, b"stz2")
        if stsz:
            frame_count = struct.unpack(">I", moov[stsz[0] + 8:stsz[0] + 12])[0]
        elif stz2:
            frame_count = struct.unpack(">I", moov[stz2[0] + 8:stz2[0] + 12])[0]
        else:
            raise ValueError("no sample-size table (stsz) in video track")

        # Coded width/height from the first sample description entry.
        stsd = _find_child(moov, *stbl, b"stsd")
        if stsd is None:
            raise ValueError("no sample description (stsd) in video track")
        entry = stsd[0] + 8                 # skip version/flags + entry count
        width, height = struct.unpack(">HH", moov[entry + 32:entry + 36])

        tkhd = _find_child(moov, t_start, t_end, b"tkhd")
        rotation = _rotation_from_tkhd(moov, tkhd[0]) if tkhd else 0

        fps = frame_count / duration if duration > 0 else 0.0
        return {
            "duration_s": duration,
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "rotation_deg": rotation,
        }

    raise ValueError("no video track found")


# ---------------------------------------------------------------------------
# Backend 2: OpenCV (compute nodes only on this HPC)
# ---------------------------------------------------------------------------

def probe_opencv(path):
    import cv2  # imported lazily so the header backend works without OpenCV

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError(f"invalid metadata (fps={fps}, frames={frame_count})")
    return {
        "duration_s": frame_count / fps,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "rotation_deg": "",
    }


BACKENDS = {"header": probe_header, "opencv": probe_opencv}


# ---------------------------------------------------------------------------
# Inventory building
# ---------------------------------------------------------------------------

def split_sign_folder(folder_name):
    """'55. Thank you' -> ('55', 'Thank you'). Folders without a number prefix
    get an empty sign_id."""
    prefix, sep, rest = folder_name.partition(". ")
    if sep and prefix.isdigit():
        return prefix, rest.strip()
    return "", folder_name


def find_original(video_path, root, originals_root):
    """Find the original video with the same sign folder and file stem."""
    if originals_root is None:
        return ""
    rel_dir = video_path.parent.relative_to(root)
    candidate_dir = originals_root / rel_dir
    if not candidate_dir.is_dir():
        return ""
    for candidate in sorted(candidate_dir.iterdir()):
        if candidate.stem == video_path.stem and candidate.suffix.lower() in VIDEO_EXTENSIONS:
            return relative_to_project(candidate)
    return ""


def relative_to_project(path):
    try:
        return str(path.resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return str(path.resolve())


def build_inventory(root, originals_root, probe):
    videos = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    rows = []
    for path in videos:
        sign_folder = path.parent.name
        sign_id, sign_name = split_sign_folder(sign_folder)
        row = {col: "" for col in CSV_COLUMNS}
        row.update({
            "sign_id": sign_id,
            "sign_name": sign_name,
            "sign_folder": sign_folder,
            "category": root.name,
            "filename": path.name,
            "file_path": relative_to_project(path),
            "original_path": find_original(path, root, originals_root),
            "file_size_bytes": path.stat().st_size,
        })
        if path.parent.parent.resolve() != root.resolve():
            row["error"] = "unexpected folder depth (expected <root>/<sign>/<video>); "

        try:
            meta = probe(path)
            row.update({
                "duration_s": f"{meta['duration_s']:.3f}",
                "fps": f"{meta['fps']:.3f}",
                "width": meta["width"],
                "height": meta["height"],
                "frame_count": meta["frame_count"],
                "rotation_deg": meta["rotation_deg"],
                "readable": True,
            })
        except Exception as exc:  # one bad file must not stop the whole scan
            row["readable"] = False
            row["error"] += f"{type(exc).__name__}: {exc}"
        row["error"] = row["error"].strip().rstrip(";")
        rows.append(row)
    return rows


def make_summary(rows, root, backend):
    ok = [r for r in rows if r["readable"] is True]
    bad = [r for r in rows if r["readable"] is not True]
    lines = [
        "VIDEO INVENTORY SUMMARY",
        "=======================",
        f"Scanned folder : {relative_to_project(root)}",
        f"Backend        : {backend}",
        f"Total videos   : {len(rows)}",
        f"Readable       : {len(ok)}",
        f"Unreadable     : {len(bad)}",
        "",
        "Videos per sign:",
    ]
    per_sign = Counter(r["sign_folder"] for r in rows)
    def sign_order(folder):
        sign_id, name = split_sign_folder(folder)
        return (int(sign_id) if sign_id else float("inf"), name)

    for sign, count in sorted(per_sign.items(), key=lambda kv: sign_order(kv[0])):
        lines.append(f"  {sign:<28} {count}")

    if ok:
        fps_counts = Counter(f"{float(r['fps']):.2f}" for r in ok)
        res_counts = Counter(f"{r['width']}x{r['height']}" for r in ok)
        durations = [float(r["duration_s"]) for r in ok]
        frames = [int(r["frame_count"]) for r in ok]
        shortest = min(ok, key=lambda r: float(r["duration_s"]))
        longest = max(ok, key=lambda r: float(r["duration_s"]))

        lines += ["", "FPS distribution:"]
        lines += [f"  {k:>8} fps : {v}" for k, v in sorted(fps_counts.items())]
        lines += ["", "Resolution distribution (width x height):"]
        lines += [f"  {k:>10} : {v}" for k, v in res_counts.most_common()]
        rotated = [r for r in ok if r["rotation_deg"] not in ("", 0)]
        if rotated:
            lines.append(f"  NOTE: {len(rotated)} videos carry a rotation flag")
        lines += [
            "",
            "Duration (seconds):",
            f"  min     : {min(durations):.3f}  ({shortest['file_path']})",
            f"  max     : {max(durations):.3f}  ({longest['file_path']})",
            f"  mean    : {statistics.mean(durations):.3f}",
            f"  median  : {statistics.median(durations):.3f}",
            "",
            "Frame count:",
            f"  min {min(frames)}, max {max(frames)}, "
            f"mean {statistics.mean(frames):.1f}",
        ]

    if bad:
        lines += ["", "Unreadable videos:"]
        lines += [f"  {r['file_path']}: {r['error']}" for r in bad]

    stems = Counter(r["filename"] for r in rows)
    dupes = sorted(name for name, n in stems.items() if n > 1)
    if dupes:
        lines += [
            "",
            f"NOTE: {len(dupes)} filenames appear in more than one sign folder",
            "      (always identify a video by its full path, not its filename):",
            "      " + ", ".join(dupes[:10]) + (" ..." if len(dupes) > 10 else ""),
        ]
    lines += ["", "signer_id column is blank: fill it in manually."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Create a CSV inventory and summary of sign videos.")
    parser.add_argument("--root", default="preprocessed/Greetings",
                        help="folder to scan (default: preprocessed/Greetings)")
    parser.add_argument("--originals", default="extracted/Greetings",
                        help="folder holding original videos, used to fill "
                             "original_path ('' to skip)")
    parser.add_argument("--output", default="inventory.csv",
                        help="CSV output path (default: inventory.csv)")
    parser.add_argument("--summary", default=None,
                        help="summary text path (default: <output>_summary.txt)")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="header",
                        help="how to read metadata (default: header)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing existing output files")
    args = parser.parse_args()

    def resolve(p):
        p = Path(p)
        return p if p.is_absolute() else PROJECT_DIR / p

    root = resolve(args.root)
    originals_root = resolve(args.originals) if args.originals else None
    output = resolve(args.output)
    summary_path = resolve(args.summary) if args.summary else \
        output.with_name(output.stem + "_summary.txt")

    if not root.is_dir():
        sys.exit(f"ERROR: folder not found: {root}")
    if originals_root is not None and not originals_root.is_dir():
        print(f"WARNING: originals folder not found, skipping: {originals_root}")
        originals_root = None
    for path in (output, summary_path):
        if path.exists() and not args.overwrite:
            sys.exit(f"ERROR: {path} already exists. Use --overwrite to replace it.")

    rows = build_inventory(root, originals_root, BACKENDS[args.backend])
    if not rows:
        sys.exit(f"ERROR: no videos found under {root}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = make_summary(rows, root, args.backend)
    summary_path.write_text(summary)

    print(summary)
    print(f"Inventory written to: {output}")
    print(f"Summary written to  : {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
src="$ROOT/extracted/Greetings"
dst="$ROOT/preprocessed/Greetings"
ffmpeg_bin="${FFMPEG:-ffmpeg}"

mkdir -p "$dst"

# Recreate the category folders in the output directory.
find "$src" -type d -print0 |
while IFS= read -r -d '' dir; do
  rel="${dir#"$src"/}"
  mkdir -p "$dst/$rel"
done

count=0
failures=0

# Find every MOV recursively and write an MP4 into the matching category folder.
while IFS= read -r -d '' file; do
  rel="${file#"$src"/}"
  out="$dst/${rel%.*}.mp4"

  if "$ffmpeg_bin" -hide_banner -loglevel error -y \
    -i "$file" \
    -map 0:v:0 -map '0:a?' \
    -vf "fps=15,scale=640:480:force_original_aspect_ratio=decrease:force_divisible_by=2" \
    -fps_mode cfr \
    -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p \
    -c:a aac -b:a 96k \
    -movflags +faststart -map_metadata 0 \
    "$out"; then
    count=$((count + 1))
  else
    failures=$((failures + 1))
    rm -f "$out"
    printf '%s\n' "$file" >> "$dst/failed_files.txt"
  fi

  if (( (count + failures) % 10 == 0 )); then
    echo "Processed $((count + failures)) videos"
  fi
done < <(find "$src" -type f -iname '*.MOV' -print0)

echo "Succeeded: $count; failed: $failures"

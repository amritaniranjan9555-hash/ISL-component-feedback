# Landmark validation summary

- Inventory entries: 190
- Landmark files found: 190
- PASS: 190   FAIL: 0   MISSING: 0
- Output path collisions: 0
- Videos with warnings: 0

## Checks per file
keys present; array shapes; frame count = metadata = inventory; width/height/fps = inventory; frame_indices = 0..T-1; timestamps start at 0, strictly increasing, spacing 1000/fps; source_path and sign labels = inventory; sign folder = parent of source path; NaN exactly where masks say missing (image + world); no inf; pose/hand coordinates in plausible ranges; no duplicate-hand frames (gap < 0.6 palm lengths).

## Pre-tested files (must be skipped, not overwritten, by job 12859)
- preprocessed/Greetings/55. Thank you/MVI_0006.mp4: created_utc=2026-11-12T18:58:26+00:00 -> created BEFORE job start (skipped, OK)
- preprocessed/Greetings/55. Thank you/MVI_0007.mp4: created_utc=2026-11-12T18:58:27+00:00 -> created BEFORE job start (skipped, OK)
- preprocessed/Greetings/55. Thank you/MVI_0008.mp4: created_utc=2026-11-12T18:58:28+00:00 -> created BEFORE job start (skipped, OK)
- preprocessed/Greetings/55. Thank you/MVI_0058.mp4: created_utc=2026-11-12T18:58:29+00:00 -> created BEFORE job start (skipped, OK)
- preprocessed/Greetings/55. Thank you/MVI_0059.mp4: created_utc=2026-11-12T18:58:30+00:00 -> created BEFORE job start (skipped, OK)

## Detection rates (mean per video)

| Sign | n | pose | left | right | both | any |
|---|---|---|---|---|---|---|
| 48. Hello | 21 | 1.00 | 0.94 | 0.69 | 0.65 | 0.98 |
| 49. How are you | 21 | 1.00 | 0.71 | 0.65 | 0.52 | 0.84 |
| 50. Alright | 21 | 1.00 | 0.69 | 0.72 | 0.59 | 0.81 |
| 51. Good Morning | 21 | 1.00 | 0.85 | 0.73 | 0.66 | 0.92 |
| 52. Good afternoon | 22 | 1.00 | 0.84 | 0.78 | 0.66 | 0.96 |
| 53. Good evening | 21 | 1.00 | 0.86 | 0.74 | 0.64 | 0.95 |
| 54. Good night | 21 | 1.00 | 0.85 | 0.63 | 0.57 | 0.90 |
| 55. Thank you | 21 | 1.00 | 0.66 | 0.75 | 0.61 | 0.80 |
| 56. Pleased | 21 | 1.00 | 0.85 | 0.68 | 0.60 | 0.93 |
| **All** | 190 | 1.00 | 0.80 | 0.71 | 0.61 | 0.90 |

- Videos where the left hand is never detected: 13
- Videos where the right hand is never detected: 0
- Frames with a hand nearer the other pose wrist (fixed later by cleaning): 7
- Frames with two hands 0.6-1.0 palm lengths apart (possible duplicates): 4
- MediaPipe handedness label disagreed with pose-wrist assignment: 314 frames

## Problems

None.

## Warnings (count of videos)

None.

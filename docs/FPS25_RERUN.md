# 25 fps re-run (started 2026-11-22)

**Why:**
- The original recordings are **25 fps** (`extracted/*.MOV`, 1920×1080), but the pipeline analysed them at **15 fps**, 640×360.
- At 15 fps the main movement of these signs lasts a median of only 5 frames (docs/HYBRID_DTW_TCN.md section 2).
- That is the main suspected reason movement cannot be judged across people.

**Constraints:**
- No new recordings.
- Same clips, sessions, folds, gates and code. Only the frame rate changes.

## What changes, and nothing else

| item | 15 fps (current) | 25 fps (re-run) |
|---|---|---|
| frames | ffmpeg fps=15 (nearest frame) | **every original frame** |
| size | fit 640×480 → 640×360, bicubic | same |
| encoder | ffmpeg libx264 crf 18 | OpenCV mp4v (no ffmpeg on the cluster): small codec difference |
| data folders | `preprocessed/`, `landmarks/`, `features/`, `features_v2/`, `dl2_data/` | `preprocessed_25fps/`, `landmarks_25fps/`, `features_25fps/`, `features_v2_25fps/`, `dl2_data_25fps/` |
| clip keys, folds, sessions | `preprocessed/...` keys, `configs/folds_*.json` | **identical** (`ISL_DATA_VARIANT=25fps` switches only the derived-data folders) |

### Settings kept at the same duration (scaled by fps / 15; identity at 15 fps, so 15 fps results are unchanged)

| setting | 15 fps | 25 fps |
|---|---|---|
| longest interpolated gap (`cleaning.max_gap_frames`) | 5 frames = 0.33 s | 8 frames |
| smoothing window (`cleaning.smooth_window`) | 5 frames | 9 frames (odd) |
| shortest hold (`segmentation.min_hold_frames`) | 2 frames = 0.13 s | 3 frames |
| hand quality: valid frames in the active range (`min_active_valid_frames`) | 8 frames = 0.53 s | 13 frames |

### Deliberately kept in frames

- **Movement measure v3 minimum segment** (`MIN_REF_FRAMES` = `MIN_ATT_FRAMES` = 5):
  - this is a sampling-reliability limit, not a duration;
  - more clips becoming measurable at 25 fps is the effect being tested.

## Stage A: does 25 fps help movement? (fixed before any 25 fps result)

**Steps:**
1. Convert to 25 fps.
2. Extract landmarks with the unchanged script.
3. Rebuild v1 features and the synthetic errors (`ISL_DATA_VARIANT=25fps`).
4. Run the movement checks.

**Checks:**

| | measure | 15 fps baseline |
|---|---|---|
| A1 | source clips with a measurable main movement (v3, ≥ 5 frames) | 97 / 173 |
| A2 | movement measure v3 acceptance (C1 ≥ 0.95, C2 ≥ 0.80, loso6 and merged5) | pass / pass |
| A3 | **validation sessions only:** AUROC of the DTW movement score (median over other-session references), real correct vs severity-≥2 movement errors, all types pooled (`tools/movement_dtw_val_diagnostic.py`, "combined / all_errors") | **0.62** |

**Go to Stage B** (full re-run: natural samples, TCN training, comparison, evaluation, app bundle) only if both hold:
- **A2 passes**;
- **A3 ≥ 0.67** (+0.05) **or** A1 ≥ 123/173 (+15 percentage points measurable).

**Otherwise:** stop. The result is reported as "25 fps does not fix movement on this data", and the 15 fps system stays.

**Stage B rule:** at 25 fps the TCN's receptive field (29 frames) covers 1.2 s instead of 1.9 s. Stage B keeps the architecture unchanged and states this.

## Results (Stage A, 2026-11-22; jobs 15546 and 15551)

- **Conversion:** all 190 videos converted at 25 fps (0 failures).
- **Landmarks:** extracted for all 190 in 6.4 min.
- **v1 features:** 190/190 written.
- **Synthetic errors:** regenerated. The nondominant-spread errors for one-handed signs are the same 66 as in the 15 fps run, so they are expected.
- **Usable clips:** 174 source clips are usable at 25 fps (173 at 15 fps).

| check | 15 fps | 25 fps | needed | result |
|---|---|---|---|---|
| A1 measurable source clips | 97 / 173 (56%) | **163 / 174 (94%)** | ≥ 123 / 173 | pass |
| A2 loso6 C1 / C2 | 0.969 / 0.985 | 0.958 / 0.954 | ≥ 0.95 / ≥ 0.80 | pass |
| A2 merged5 C1 / C2 | 0.968 / 0.984 | **0.944** / 0.945 | ≥ 0.95 / ≥ 0.80 | **fail** (C1 0.6 points short) |
| A3 validation AUROC, combined score, all error types | 0.621 | 0.645 | ≥ 0.67 | fail (+0.024) |

**Decision by the pre-declared rule: no-go.** A2 fails on merged5, so Stage B is not run.

### What this shows

- **25 fps solves the *measurability* problem.** Almost every clip now has a main movement of ≥ 5 frames (94% vs 56%).
- **It does not solve the *cross-person* problem.**
  - Comparing a new signer's movement with other people's reference clips separates errors from correct signing almost as poorly as at 15 fps (AUROC 0.645 vs 0.621).
  - The extent of a correct movement of a new signer still differs from other signers by a median of 2.3 natural-spread units at both frame rates.
- **Conclusion:** the limit for movement feedback on this dataset is **person-to-person variation of movement with only 6 recording sessions**, not the frame rate.
  - More signers, or a per-learner reference (the learner's own earlier attempts), would be needed.
- **The 15 fps system (app: tcn_v4 + DTW speed check) stays.**

### Files

- `reports/movement_dtw_v3_{loso6,merged5}_25fps.json`
- `reports/movement_dtw_val_diagnostic_{15fps,25fps}.json`
- `reports/features_v2_summary_25fps.json`
- `reports/feature_summary_25fps.csv`
- The 25 fps data stays in `*_25fps/` (git-ignored) in case more signers are added later.

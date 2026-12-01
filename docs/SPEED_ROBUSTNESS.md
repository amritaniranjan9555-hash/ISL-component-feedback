# Speed robustness: Experiment 0 (diagnostic only)

**This was not an intervention.** The app, bundle, thresholds, TCN heads and feedback policy are unchanged, and nothing here claims an improvement.

| Item | Location |
|---|---|
| Code | `isl/speed_variants.py`, `scripts/speed_experiment.py` |
| Config | `configs/speed_experiment.json` |
| Tests | `tests/test_speed_variants.py`, `tests/test_speed_experiment.py` |
| Results | `reports/speed/exp0_results.json`, `exp0_summary.md` (all tables with CIs), `exp0_log.txt` |

## Setup
- **Data**, verified against the repository at run time:
  - fold 5 (`loso6`) `role == "val"` = all 36 clips of session S1, 4 per sign, 12 of them two-handed;
  - 890 clear single handshape and orientation synthetic errors of those clips, regenerated from their stored specs;
  - 288 wrong-sign presentations (each clip presented as the 8 other signs).
- **Test session never opened:** every clip goes through a role guard that refuses anything outside train/val. The guard rejects S6's 27 clips (tested). The log confirms that only `val` clips were opened.
- **Variants:** time maps with **linear interpolation**. Validity requires both neighbouring frames, so invalid frames never become valid. The identity map reproduces the original features exactly (tested on a real clip).
  - uniform ×0.5 / 0.67 / 0.8 / 1.25 / 1.5 / 2;
  - longer and shorter holds; slow start;
  - 3 smooth random warps (±30%, seeds 11 / 22 / 33);
  - a 0.5 s pause mid-hold; 1 s extra rest at both ends.
  - **Duplication controls** (nearest frame, as used in training augmentation and the earlier probe): ×0.5 / 1.5 / 2.
- **Methods:**

  | ID | What |
  |---|---|
  | A0 | Current model |
  | A1 | Sign check with velocities rescaled by the **known** time map. An oracle, **diagnostic only, not a method.** |
  | A2 | Sign check with the movement streams masked |
  | A3 | Sign check on the clip cropped to the signing window ± 5 frames |
  | H1 | Current hints, unconditional firing (both analysed hands) |

- **Thresholds:** the bundle's, fitted on S1 at natural speed. **Not refitted.** Gate rates at fixed thresholds are therefore partly in-sample at ×1.00, and A1–A3 gate rates are not meaningful. Threshold-free score changes and AUROC are the primary measures.
- **Uncertainty:** 95% bootstrap CIs over clips, paired vs ×1.00. **All 36 clips come from one session (S1, probably one signer)**, so the CIs reflect within-session variability only. One clip = 2.8%; for the non-dominant hand (12 clips), one clip = 8.3%.
- **Reproducibility:** two independent runs gave identical results (SHA-256 excluding latency `d7c3931fb8fea495…`). 6 minutes per run on 4 CPUs.

## Findings

### 1. The sign check's sensitivity to slow signing persists. It is not a duplication artefact.

| Variant | Sign gate on correct clips | Own-sign score change vs ×1.00 (A0) |
|---|---|---|
| ×1.00 | 5.6% [0, 13.9] | — |
| ×1.25 | 11.1% | −0.59 [−0.76, −0.44] |
| ×1.5 | 13.9% [2.8, 25.0] | −1.10 [−1.38, −0.84] |
| ×2 | **25.0% [11.1, 38.9]** | −1.91 [−2.35, −1.50] |
| slow start | 13.9% | −0.86 |
| **+1 s rest at both ends** | **44.4% [27.8, 61.1]** | **−3.38 [−3.98, −2.76]** |
| duplication ×1.5 / ×2 | 13.9% / 27.8% | −1.04 / −1.98 |

- **Faster signing raises the score:** +0.37 to +0.52 between ×0.67 and ×0.8.
- **Interpolated and duplicated slow variants give nearly the same results.**
- **Wrong signs are still caught** (98–100%), and the own-sign vs other-sign AUROC stays at about 1.00 for every variant. **The ranking is intact; the scores shift against a fixed threshold.**

**What causes it** (threshold-free diagnostics):

| Variant | A0 current | A1 velocity oracle | A3 rest trimmed | A2 movement masked |
|---|---|---|---|---|
| ×2 | −1.91 | −0.86 | −1.49 | −1.10, but AUROC drops to 0.92 |
| slow start | −0.86 | **+0.03** | −0.84 | −0.30 |
| shorter holds | −0.46 | −0.18 | −0.50 | −0.42 |
| +1 s rest at both ends | −3.38 | −3.35 | **−0.20** | −2.96 |

- **Velocity size** explains about half of the uniform slow-down effect and all of the slow-start effect (A1).
- **Averaging over rest frames** explains almost all of the extra-rest effect (A3) and about 20% of the uniform slow-down.
- Masking movement (A2) reduces the drift but **weakens sign discrimination** (AUROC 0.92), so it is not a candidate.
- **Extra rest is the largest single effect.** Real uploads will usually contain more rest than the tightly trimmed dataset clips, so this is probably relevant to real use, e.g. the gated `MVI_5177.MOV` upload. That link is not verified.

### 2. Component decisions are fairly stable, and genuine differences are not hidden

| Measure | ×1.00 | Under speed changes |
|---|---|---|
| Correct clips with any false flag | 8.3% | 10.0% (mean over the realistic set); 13.9–16.7% at ×0.5 / ×2 and some uneven variants |
| Dominant handshape decisions that change | — | ≤ 5.6% in the realistic set; 8.3% at ×0.5 |
| Non-dominant false flags (12 clips) | 0% | 1 clip (8.3%) in many variants; 3 clips (25%) handshape at ×2 |
| Synthetic-error recall, dominant handshape | 86.0% | 84.6–87.8% |
| Synthetic-error recall, orientation (both hands) | — | 97.7–99.6% |
| Synthetic-error recall, non-dominant handshape | 98.3% | 97.4–99.2%, except **93.3% at ×0.5** (−5 points; 12 clips) |

### 3. Hint sensitivity to uneven timing persists

| Variant | Hints firing on correct clips (both hands, unconditional) |
|---|---|
| ×1.00 | 19.4% [8.3, 33.3] |
| longer holds | 27.8% |
| shorter holds | 30.6% |
| mid-sign pause | 27.8% |
| smooth warp (seed 33) | 27.8% |
| slow start | 5.6% |

- In the app, hints appear only when the TCN flags handshape, so learner exposure is lower than these unconditional rates.
- On flagged clear handshape errors, the hint quality is stable: a correct-direction hint 68–73%, wrong direction ≤ 0.4%.

### 4. Latency
About 2 ms for features and 22 ms for one model pass presenting the clip as all 9 signs. MediaPipe extraction (about 2 s per clip) dominates.

## Limitations
- **One session (S1)** and 36 clips (12 two-handed). The CIs are wide and say nothing about other signers.
- **Landmark-level simulation only.**
  - The time warps don't re-run MediaPipe, so tracking stays 100% usable by construction.
  - Motion blur and video-level effects are **not measured**; the video-level check (`scripts/speed_video_check.py` in the plan) was not part of Experiment 0.
  - Interpolated landmarks are smoother than real slow signing.
- **S1 is the calibration set,** so threshold-based rates at ×1.00 are in-sample.
- **Synthetic errors are not learner errors** (as everywhere in this project).

## What this suggests for Experiment 1 (not started; needs approval)
- **Sign check:**
  - trimming rest frames (the A3 mechanism, which is deployable because it uses segmentation, not an oracle);
  - tempo normalisation (A4);
  - DTW typicality as a second opinion (A6).
  - Each needs a threshold that isn't fitted on S1 alone, and must be judged by the approved decision rule, including the mismatch-detection guard.
- **Hints:** hold-only (H2) and DTW matched-phase (H3/H4) measurements, judged by the approved decision rule, then re-validated with the Phase C gates.
- **Video-level re-encoding check,** to measure tracking effects.

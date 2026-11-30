# Hybrid DTW + TCN (TA suggestion, 2026-11-21)

**Idea:** use DTW where timing matters (speed, movement) and the TCN where the hand's form matters (handshape, location, orientation).

**Constraints set by the user (2026-11-21):**
- No new recordings. All results come from the existing INCLUDE sessions S1–S6.
- Real-time is out of scope for now.

## 0. Honesty notes (read first)

- **Dataset test sessions:** the TCN results on these sessions have already been seen 5 times (docs/TCN_EVALUATION_REPORT.md). Anything evaluated on them here is **exploratory, not held-out**.
- **Movement:** it was never evaluated on them before, so the movement scorer's test numbers in section 3 are its first look at those sessions.
- **How the movement measure v3 was designed (section 2):** it took **9 iterations**. Each iteration was checked against the C1/C2 acceptance criteria on all 173 source clips (loso6 spreads), and the criteria were never changed. Its acceptance numbers are therefore optimistic.
  - Iteration 7 was declared final and passed on loso6 but missed C1 on merged5 by 0.1 points.
  - Iteration 8 was triggered by a **unit test**, not by the acceptance numbers: when the attempt is slower, extra hold frames get mapped into the segment. The fix re-times the attempt onto the reference timeline.
  - Iteration 9 restores the detection of repeated movements, which re-timing had averaged away (4/97). Path length is now taken from the attempt's own frames.
  - **v3 is frozen at iteration 9.**
- **Gates:** same as before, never relaxed.

## 1. Design

```
attempt video -> landmarks -> features_v2
  |
  +-- MOVEMENT (DTW, no learning) ............ isl/movement_dtw.py
  |     align the attempt to each training reference of the sign
  |     (DTW on handshape + location + orientation, NOT on movement or speed),
  |     map the reference's main-movement segment onto the attempt,
  |     compare speed-free descriptors (extent, path length, DTW shape),
  |     score = median over references, in units of natural spread
  |
  +-- HANDSHAPE / LOCATION / ORIENTATION (TCN)
        step 1 (section 4): input re-timed onto the sign template by DTW,
        so the network no longer sees speed differences
```

## 2. Movement measure v3: acceptance check (pre-declared C1/C2 from TCN_DESIGN §5)

- **C1:** ≥ 95% of correct time-warped samples score < 2.
- **C2:** ≥ 80% of amplitude ×0.2 / ×2.2 samples score ≥ 2.
- **Script:** `scripts/validate_movement_dtw.py`.

| measure | scheme | measurable source clips | C1 (≥ 0.95) | C2 (≥ 0.80) | accepted |
|---|---|---|---|---|---|
| v2 (old) | loso6 | ~165/173 | 0.46 | 0.68 | no |
| **v3** (iteration 9, frozen) | loso6 | 97/173 | **0.969** | **0.985** | **yes** |
| **v3** (iteration 9, frozen) | merged5 | 94/173 | **0.968** | **0.984** | **yes** |

Clear (≥ 2) rate per error type, loso6, measurable clips:

| type | severity 1 | severity 2 | severity 3 |
|---|---|---|---|
| amplitude ×0.6 / ×0.4 / ×0.2 | 76/97 | 95/97 | 96/97 |
| amplitude ×1.5 / ×1.8 / ×2.2 | 71/97 | 79/97 | 95/97 |
| direction rotated | 61/97 | 82/97 | 91/97 |
| truncated | 51/97 | 90/97 | 96/97 |
| repeated | | 93/97 | |

Correct time-warped clips flagged: ×0.75: 4/97, with 34 not measurable; ×1.33: 1/97.

**Findings:**
- **Why v2 failed: speed.**
  - v2 re-cut the movement segment with speed thresholds and used the segment's duration.
  - About 50% of correct clips that were only slowed down or sped up came out as errors.
- **v3 is not affected by speed.**
  - The DTW shape term stays < 2 for 99–100% of time-warped clips.
  - Flagging of 1.33× slowed clips: 1/97.
  - The attempt is re-timed onto the reference's timeline before extent and shape are compared. This is the "DTW handles speed" step.
- **Limit: the main movement is very short.**
  - At 15 fps it lasts a median of 5 frames (~0.33 s).
  - With fewer than 5 frames, "faster" and "smaller" cannot be told apart, so v3 reports **not measurable** (never "correct").
  - Measurable clips: 97/173.
  - **Pleased:** 0/18 measurable (it has no held segment).
  - **Good night:** 4/18 measurable.
  - Of the ×0.75 (faster) correct variants, 34/97 become not measurable. In the app this becomes the advice "sign a little slower so the movement can be checked".

## 3. Movement scorer evaluation protocol (fixed before running)

**Script:** `scripts/evaluate_movement_dtw.py`. Per fold (loso6 primary, merged5 secondary):

**Fitting (no test data):**
- **References, alignment scale and natural spreads:** training sessions only.
- **Threshold τ:** one global value per fold, chosen so that ≤ 5% of the **validation** session's real correct clips are flagged.

**Test (the test session, once):**

| quantity | definition | gate |
|---|---|---|
| False alarms, real correct | flagged / measurable real correct test clips | ≤ 10% |
| False alarms, speed | flagged / measurable ×0.75 and ×1.33 correct variants | ≤ 10% |
| Recall | flagged / clear movement errors with severity ≥ 2 (clear = v3 effect vs own source ≥ 2) | ≥ 0.60 |
| Precision | flagged clear movement errors / all flagged items | ≥ 0.80 |

- **Items included in precision:** real, time-warped, clear movement errors, and handshape/location/orientation errors. The last group should not trigger movement.
- **Reported only (no gate):** AUROC, ambiguous errors flagged, not-measurable share, false alarms per session.
- **Confidence intervals:** bootstrap over source clips.

### 3.1 Results (jobs 15486; `reports/movement_dtw/eval_<scheme>.json`)

| gate | loso6 | merged5 |
|---|---|---|
| False alarms, real correct (≤ 10%) | **7.7%** [3.8–12.2], pass | **9.2%** [4.9–14.1], pass |
| False alarms, ×0.75 / ×1.33 correct (≤ 10%) | **8.7%** [5.0–12.8], pass | **9.5%** [5.8–13.8], pass |
| Recall, severity ≥ 2 (≥ 0.60) | 0.16 [0.10–0.22], **fail** | 0.17 [0.11–0.23], **fail** |
| Precision (≥ 0.80) | 0.21 [0.14–0.29], **fail** | 0.20 [0.14–0.27], **fail** |
| AUROC, real correct vs clear errors | 0.67 | 0.66 |

- **Thresholds were very high:** τ = 5.6–20 natural-spread units across folds.
- **Validation-only diagnostic** (`tools/movement_dtw_val_diagnostic.py`, loso6 validation sessions; same-sign references from the other sessions):
  - correct clips of a new signer already differ from other people's references by a median of 2.3 extent units (90th percentile 7.8);
  - ×0.4 / ×0.2 movements reach a median of only 3.9;
  - AUROC per descriptor is 0.51–0.68.
- **Conclusion:**
  - The v3 measure works **against the same person's clip** (section 2).
  - Comparing a learner's movement directly with **other people's** clips does not work on this data: movement varies too much from person to person, and the segment is only ~5 frames.
  - **The rule-based DTW movement scorer is not used for feedback.**

## 4. tcn_v4: DTW re-timing + movement head trained on v3 labels (fixed before training)

**Why:** the TCN already learns to tolerate person-to-person variation for the other components (AUROC 0.88–0.97 on unseen sessions). Movement can now be trained the same way, because its labels have an accepted measure (section 2). The original design reserved this extension point: `MOVEMENT_MODES`.

**Disclosure:** this decision was made after seeing the section 3.1 test numbers of the rule-based scorer. The v4 movement head will be evaluated on the same test sessions (movement's second look; the other components' sixth).

### Changes vs tcn_v3 (`configs/tcn_v4.json`)

1. **DTW re-timing** (`isl/model/retime.py`):
   - every sample is aligned to its sign's template (the medoid of the fold's real training clips) on dominant handshape + location + orientation, then resampled onto the template timeline;
   - a clip presented as another sign is re-timed to **that** sign's template, so the length cannot reveal the sign;
   - speed augmentation is switched off (`speed_range` [1, 1]), since re-timing removes speed. Time-warped correct samples are still in the data.
2. **`movement_mode: "v3"`:**
   - a dominant movement perturbation is a clear error when its v3 effect against its own source is ≥ 2 (scale and spreads from the fold's training clips); below that it is ambiguous (weight 0); if not measurable, it is excluded;
   - every other sample, including natural-variation samples, is a movement negative.

Everything else is unchanged from tcn_v3: architecture, signer-shift augmentation, natural samples, Platt calibration, threshold rule, gates.

### Selection rule (same as v2→v3, `scripts/compare_val_tcn.py --configs tcn_v3 tcn_v4`, validation sessions only)

- **Adopt v4** if both hold:
  - its fold-mean real-correct AUROC (a) over the **6 previously assessed targets** is higher than v3's;
  - its fold-mean validation AUROC (b) over the same 6 targets + sign match is not lower by more than 0.005.
- **Otherwise v3 stays** as the model for handshape, location and orientation.

### Movement head (reported whichever model is chosen above)

- Same gates as the other components: G1 false alarms on real correct ≤ 10%, precision ≥ 0.80, recall (severity ≥ 2) ≥ 0.60, attribution, ECE ≤ 0.10.
- Also reported: false alarms on ×0.75 / ×1.33 correct samples.
- It may be shown to learners only if it passes all gates. Even then, it is labelled "validated on synthetic errors only".

## 5. Results (2026-11-22)

### 5.1 Selection (validation only, `reports/tcn/val_comparison_tcn_v3_vs_tcn_v4.json`)

| | (a) real-correct AUROC, 6 targets | (b) validation AUROC | folds where v4 (a) is higher |
|---|---|---|---|
| tcn_v3 | **0.9754** | **0.9729** | |
| tcn_v4 | 0.9737 | 0.9716 | 6 / 11 |

**tcn_v3 stays** for handshape, location and orientation (pre-declared rule). DTW re-timing brought no net gain for these components.

### 5.2 tcn_v4 test evaluation (job 15515; movement head's first look, other components' sixth)

- **Earlier failed run:** job 15504 crashed in the artefact-control step before any metric was computed. The fix: descriptors use the original timeline.
- **Stale footer:** the line "Not assessed: dominant.movement" in `reports/tcn/tcn_v4_ensplatt_*_report.md` is wrong for v4. Movement is assessed in the table above it.

| dominant.movement | loso6 | merged5 | gate |
|---|---|---|---|
| false alarms, real correct | **2.3%** | **5.2%** | ≤ 10% pass |
| precision | 0.53 | 0.35 | ≥ 0.80 **fail** |
| recall, severity ≥ 2 | 0.19 | 0.21 | ≥ 0.60 **fail** |
| ECE | 0.014 | 0.045 | ≤ 0.10 pass |
| AUROC | 0.735 | 0.720 | |

**Movement:**
- The TCN head ranks movement errors a little better than the rule-based DTW scorer (AUROC 0.735 vs 0.67).
- It still misses most of them, so it stays **not assessable** for learners.
- Same root cause as in section 3.1: at 15 fps the main movement lasts about 5 frames, and movement varies a lot from person to person.

**Other components on v4** (for completeness; v3 is the chosen model):
- Any flag on a real correct clip: 39.9% (v3: 38.7%).
- ECE is now ≤ 0.06 everywhere.
- Precision still fails everywhere.

### 5.3 Speed robustness on the test sessions (`tools/speed_robustness_tcn.py`, existing outputs only, no new model runs)

Share of real correct clips with ≥ 1 false flag, loso6:

| | original | ×0.75 faster | ×1.33 slower |
|---|---|---|---|
| tcn_v3 | 38.7% | 40.5% | 41.6% |
| tcn_v4 | 39.9% | 38.2% | 44.5% |

Neither model reacts strongly to speed. **The low TCN precision is not a speed problem; it is a person-to-person problem.** That needs more signers, or a different idea.

### 5.4 What this means

| question | answer |
|---|---|
| Can DTW handle speed? | **Yes.** Speed-free movement measure accepted (C1 0.969, C2 0.985); re-timed TCN inputs; time-warped clips not flagged more often. |
| Does DTW-first fix the low TCN metrics? | **No.** They come from unseen signers' normal variation, not from speed. |
| Is movement now assessable? | **No.** Its labels are now valid, but neither DTW (recall 0.16) nor the TCN (recall 0.19) detects movement errors across people. |

### 5.5 Next lever that needs no new recordings: frame rate and resolution

- **What the pipeline does now:** it downsamples every video to **15 fps, 640×360** (`isl/video_io.py`, `TARGET_FPS`).
- **What the originals are:** `extracted/*.MOV` are **25 fps, 1920 px wide**.
- **Expected gain:** at 25 fps the main movement would be about 8 frames instead of 5, so more clips are measurable and the movement and handshape signals are less noisy.
- **Cost:** re-extracting landmarks and rebuilding features v2, synthetic errors, the folds' data and the models. That is a full re-run (≈ 1–2 days of cluster time) with all decisions kept.

## 6. App switched to tcn_v4 + DTW speed check (2026-11-22, user decision)

**Deviation, stated openly:**
- tcn_v4 did **not** win the pre-declared selection rule (section 5.1; validation AUROC 0.9737 vs 0.9754, within fold noise).
- The user chose to deploy it after the speed comparison below. That comparison is validation-only and used no test data.
- Model selection for the report still follows section 5.1. The app deployment is a separate, documented choice.

### Evidence (Experiment 0 repeated with the v4 bundle)

- **Data:** fold 5 validation session S1, 36 correct clips. One clip = 2.8%.
- **Files:** `reports/speed/exp0_summary.md` (v3) and `reports/speed/v4/exp0_summary.md` (v4).

| variant | sign check rejects a correct clip: v3 → v4 | any false flag: v3 → v4 |
|---|---|---|
| normal speed | 5.6% → 5.6% | 8.3% → 5.6% |
| **+1 s rest at both ends** | **44.4% → 5.6%** | 8.3% → 11.1% |
| longer holds | 8.3% → 2.8% | 13.9% → 5.6% |
| ×0.5 (2× faster) | 5.6% → 13.9% | 13.9% → 5.6% |
| ×2.0 (2× slower) | 25.0% → 27.8% | 16.7% → 19.4% |

- **Recall on clear synthetic errors at normal speed:** dominant handshape 86.0% → 89.1%; dominant orientation 99.0% → 97.0%.
- **App uploads, v3 → v4** (`reports/speed/v4/uploads_v3_vs_v4.json`; no ground truth):
  - dataset clips: no flags with either model;
  - phone videos: 2 of 9 flags removed (H1 orientation, H2 handshape); the others stay, also at normal speed (tempo 1.06). So the phone-video flags are a camera/domain problem, not a speed problem.

### DTW speed check (`isl/tempo.py`, `isl/feedback_policy.speed_result`)

- **Measure:**
  - the attempt is aligned with DTW to the claimed sign's template;
  - the template's signing window is mapped onto the attempt;
  - tempo = attempt window length / template window length.
- **Range:** `configs/app.json` policy `speed.range` = [0.67, 1.5].
  - Faster than 0.67: very fast signing leaves the main movement only 2–3 frames at 15 fps.
  - Slower than 1.5: at ×2.0 the sign check rejects 25–28% of correct clips with both models.
- **Outside the range:** the learner is told how fast they signed compared with the reference and asked to sign at a normal pace. The component results are hidden behind "show anyway", like the sign-check gate.
- **Example:** the WhatsApp Hello upload: tempo 0.65; 0.7 s vs reference 1.1 s; hidden with the message.

### Unchanged

- Location and movement are still not shown.
- The v4 movement head is calibrated in the bundle but **not displayed**: it fails recall and precision (section 5.2).
- Hints are the same 9 validated descriptor hints. They do not depend on the model.

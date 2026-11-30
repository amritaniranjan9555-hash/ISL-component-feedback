# TCN feedback model: proposed design (M5)

Status: **proposal, not implemented**. Written 2026-11-20 after inspecting the code and the 11,354 synthetic samples. All numbers below were measured on `dl2_data/synth_v2` with the `loso6` folds. Each sample was judged with the spreads of the fold in which its source clip is a test clip.

---

## 1. What we have (inspected)

| Piece | Where | Reused as |
|---|---|---|
| Preprocessing (15 fps, 640×360), MediaPipe, cleaning, body frame | `isl/video_io.py`, `isl/extraction.py`, `isl/cleaning.py`, `isl/pipeline.py` | Unchanged. The same code runs at upload time. |
| Features v2: 93 values + 9 masks per frame, ordered by hand role | `isl/features_v2.py`, `features_v2/` | Model input |
| Folds `loso6` and `merged5` (session = signer proxy); `fit_scaler` | `isl/folds.py`, `configs/folds_*.json` | Splits; scaler fitted per fold |
| Synthetic bundles: per sample X, M, labels[8], severity[8], modified frames[T, 8], directions, raw effects | `isl/synthesis_v2.py` (`load_bundle`, `label_status`), `dl2_data/synth_v2/` | Training targets |
| Per-fold natural-variation spreads | `dl2_data/synth_v2/spreads_<scheme>.json` | Marks which labels are ambiguous |
| DTW with masks and band | `isl/dtw.py` | Alignment for the measurement step only (section 4), not inside the network |

**Dataset facts:**
- 173 source clips. Sessions: S1 36, S2 37, S3 34, S4 27, S5 27, S6 **12**.
- 11,354 samples: 9,797 single-error, 1,038 multi-error and only **519 correct** (3 per clip).
- Length: 19–86 frames, median 38 (2.5 s at 15 fps).

**Labels per target (role.component), clear vs ambiguous:**

| target | clear | ambiguous | note |
|---|---|---|---|
| dominant.handshape | 3,025 | 217 | |
| dominant.location | 2,049 | 633 | mild (0.25 sw) shifts are clear in only 245/692 |
| dominant.orientation | 1,663 | 486 | mild (35°) rotations are clear in only 212/519 |
| dominant.movement | **422** | **2,396** | see section 5 |
| nondominant.handshape | 529 | 21 | two-handed signs only |
| nondominant.location | 374 | 66 | |
| nondominant.orientation | 314 | 16 | |
| nondominant.movement | 0 | 0 | not generated; the model will report it as **not assessable** |

---

## 2. How the synthetic data becomes training targets

For each sample and each of the 8 targets:

| Synthetic information | Training target | Used when |
|---|---|---|
| Component label (0/1) | Clip-level "this hand × component is wrong" (BCE) | Label 0, or label 1 with status **clear**. **Ambiguous and unmeasured labels get weight 0** (section 5). |
| Changed-frame mask `modified[T, 8]` | Per-frame "wrong here" (BCE), on the attempt's own timeline | Clear positives, plus all frames of negatives |
| Severity (1–3) | Ordinal head (two cumulative logits: ≥2, ≥3) | Clear positives only |
| Direction record (`directions`) | Error-type head per component, e.g. location: lower / higher / outward / inward; handshape: more bent / straighter / spread / thumb tucked / index bent; orientation: forearm + / forearm − / wrist flexed; movement: smaller / larger / rotated / cut short / repeated | Clear single- and multi-error samples |
| Raw effects + per-fold spreads | Decide clear or ambiguous (via `label_status`, 2× rule) | Computed per fold at load time and never stored |
| Correct samples (untouched, time-warped) | All 8 targets = 0 | Always |
| Real clips of **other** signs, presented as the target sign | Sign-match head = "not this sign" | Training clips of the other 8 signs |

**Magnitude and direction shown to the learner are measured, not predicted (section 4).** The learned error-type head is used as a cross-check on that measurement.

---

## 3. Architecture: sign-conditioned, component-factorised TCN

```
X (T×93), M (T×9), target sign s
  │  z-score with the fold's scaler (fitted on TRAINING-session correct clips only); NaN → 0
  ▼
8 streams = {dominant, nondominant} × {handshape 29, location 7(+hand distance), movement 4, orientation 6}
  │  each stream: [features | mask bit] → Linear → 32 channels  (weights shared per component across hands,
  │                                                              + a learned hand-role embedding)
  ▼
per-component temporal encoder, shared across hands:
  3 residual blocks, each 2 × Conv1d(k=3, dilation 1 / 2 / 4), non-causal (offline video), GELU, dropout 0.2
  FiLM conditioning on the sign embedding (16-d) in every block   → receptive field 29 frames ≈ 2 s
  masked frames: input zeroed + mask bit; excluded from all pooling
  ▼
tokens h[stream, t] (8 × T × 32)  ─────────────────────────────┐
  │                                                              │ (concatenate the 8 streams, mean-pool)
  ▼ per stream, using only its own tokens (no mixing → clean attribution) ▼
  ├─ frame head:   p_wrong[stream, t]                            sign-match head: p(attempt is sign s)
  ├─ clip head:    masked attention pooling → p_error[stream]
  ├─ severity:     2 ordinal logits
  └─ error type:   softmax over that component's types
```

- **Size:** about 0.1 M parameters. Training on CPU (`~/envs/isl_dl`) takes minutes per fold; no GPU is needed.
- **Why component-factorised:**
  - A handshape head can only see handshape tokens, so a handshape flag cannot be caused by a location change.
  - Sharing weights across hands lets the non-dominant hand (few error samples) learn from dominant-hand data.
- **Why sign-conditioned:** an error is a deviation from the target sign's correct form. FiLM lets the same filters measure "too bent for *this* sign".

### Change from the approved blueprint (section D/E of PIPELINE.md)
I propose to **remove the learned prototypes with DTW inside the network**.
- With about 100 training clips per fold, learning prototypes together with a non-differentiable hard-DTW path adds a fragile training stage.
- Its two jobs are covered more simply:
  - "Is this the right sign?" → sign-match head.
  - "Where and in which direction?" → frame head, plus the non-learned measurement step below.
- **Ablation:** the same TCN with extra input channels = attempt minus the per-sign template after DTW alignment. This tests whether an explicit reference helps.

## 4. From predictions to component and hand feedback

1. **Input quality.** A stream whose mask is valid on < 50% of its active frames is **not assessable** (no prediction shown).
2. **Sign match.** If p(sign) < threshold, the result is "this does not look like *<sign>*", with no component feedback.
3. **Per hand × component:**
   - p_error ≥ upper threshold → **error**
   - p_error ≤ lower threshold → **OK**
   - in between → **uncertain**
   - The thresholds are calibrated on the validation session (section 6).
4. **When.** Frames where p_wrong is high → timestamps → phase (start / main movement / final hold, from the existing segmentation).
5. **Direction and magnitude (measured).**
   - Align the attempt to the per-sign template (mean of the fold's training clips) with **one shared DTW path** (existing `isl/dtw.py`).
   - At the flagged frames, compute signed deviations in interpretable units: location Δx, Δy in shoulder widths; finger flexion in degrees; palm-normal angle in degrees; movement extent ratio and direction angle.
   - Divide each deviation by that sign's natural spread.
6. **Evidence level:**
   - **supported**: measured deviation > 2× natural spread **and** it agrees with the error-type head
   - **direction_only**: it agrees, but the deviation is not above 2×
   - **differs_only**: the head and the measurement disagree. Then we only say "your *handshape* differs from the reference" without a direction.

Steps 5–6 are the feedback engine (M8). M5 delivers steps 1–4 and the evaluation.

## 5. Ambiguous movement and location errors

**Rule:** a labelled target whose measured effect is < 2× natural variation is **not** trained as an error and **not** trained as correct; its loss weight is 0. Its other 7 targets are still used normally.

| perturbation | clear (all 9 signs) |
|---|---|
| movement amplitude ×0.2 (severity 3) | 11 / 172 |
| movement amplitude ×2.2 | 28 / 172 |
| movement direction 180° | 88 / 172 |
| movement truncated to 20% | 16 / 172 |
| movement repeated | 21 / 171 |

**These results show that the measure, not the perturbation, is at fault for movement.**
- Shrinking a movement to 20% of its size is an obvious error, yet the current measure calls it ambiguous in 161/172 cases.
- The current measure also scores **5% of correct time-warped clips above 2**: it is the old v1 measure, DTW on the centred core trajectory divided by the median *cross-session* DTW.
- With it, the movement head would train on only 422 positives, mostly 180° rotations.

**Step 0 of M5 (before any training):**
- Add a movement-specific effect measure. It sits alongside the old one; nothing existing changes.
- It is computed from the stored v2 features on the main movement segment:
  - path extent (major-axis length)
  - net displacement direction
  - path length
  - movement duration
- Each value is divided by its MAD across that sign's training clips, which is the same method already used for handshape.

**Acceptance checks, fixed before looking at the model:**
- ≥ 95% of correct time-warped clips have an effect < 2.
- ≥ 80% of the amplitude ×0.2 and ×2.2 samples are clear.

If the checks fail, movement stays at weight 0 for ambiguous labels, and the movement head is shown as **"not yet validated"** to learners.

**Location:**
- Mild shifts (0.25 shoulder widths) are mostly within natural signer variation. That is probably real: signers place their hands differently.
- Mild location errors therefore stay excluded. The system will not claim to detect hand-placement errors smaller than natural variation, and the docs will say so.

Ambiguous samples are still **evaluated** (reported separately) so we know how the model behaves on them.

## 6. Training, validation, test: no leakage

The protocol is per fold of `loso6` (6 folds). `merged5` is repeated as a sensitivity check, because S1/S2 may be the same person.

| Set | Contents | Used for |
|---|---|---|
| **Train** | Synthetic samples whose **source clip** is in the 4 training sessions; real training clips of other signs (sign-match negatives) | Gradient updates |
| **Validation** | Samples from the validation session (the next session in the cycle) | Early stopping, temperature calibration, the error/uncertain/OK thresholds |
| **Test** | Samples from the test session | Reported **once**, after everything is fixed |

**Fitted on training clips only:**
- feature scaler (`fit_scaler`, correct clips only)
- natural-variation spreads (already per fold)
- per-sign templates and statistics for the measurement step
- class weights

**Other rules:**
- **Augmentation is applied only during training.** It uses small perturbations below the 2× rule, so labels stay valid:
  - jitter ±0.05 sw
  - speed 0.85–1.2
  - random frame and mask dropout
- **Hyperparameters** are chosen by the mean *validation* score across folds. A fold's test session never influences its own model.
- **Sampling:** correct samples are oversampled to about 25% of each batch. With only 519 correct samples, the model would otherwise learn that something is always wrong.
- **Leakage tests (automated):**
  - no test-session source clip appears in the train or validation loaders
  - the scaler, spreads and templates are computed from training-session clips only
- **Seeds:** 3 per fold. Results are reported as mean ± SD over folds and seeds.
- **Small folds:** S6 has 12 source clips, so the fold with S6 as validation has noisy thresholds. If a target has < 20 clear validation positives, its threshold comes from an inner split of the training sessions, and the fallback is reported.

## 7. Evaluation, and when feedback may be shown

### Test sets
| Test set | What it is | What it tells us |
|---|---|---|
| **T1** | Real, untouched clips of the test session | **False alarms on correct signing by an unseen signer.** The most important real-data number. |
| **T1b** | Real clips of another sign, labelled as the target sign | Does the model compare against the sign, or detect perturbation artefacts? E.g. Good morning vs Good night must flag the components that really differ. |
| **T2-clear / T2-ambiguous** | Synthetic test-session samples, reported separately | Detection, attribution and localisation, under known labels |
| **T3** | Team recordings (`docs/RECORDING_PROTOCOL.md`), never used for training or tuning | **The only evidence of real-error detection** |

### Metrics per hand × component
- AUROC and AUPRC
- At the chosen threshold: recall, precision, and false-alarm rate on T1
- Attribution confusion matrix: true component vs flagged component and hand, with coupled components shown separately
- Localisation: is the peak frame inside the changed frames
- Severity: Spearman correlation
- Error-type accuracy
- Calibration: ECE and reliability diagram
- Per-sign and per-session breakdowns
- Confidence intervals by **bootstrap over source clips**, not samples (the 58–82 samples of one clip are correlated)

**Reference point:** a no-learning baseline (per-sign z-scores against training statistics), so the TCN must show added value. The DTW baseline (M4) is added later.

### Reliability gate, applied per hand × component
**Proposed values for the team to confirm, fixed before testing:**

| Gate | Requirement |
|---|---|
| G1 | False-alarm rate on T1 (real correct clips) ≤ 10% |
| G2 | On T2-clear: precision ≥ 0.80 and recall ≥ 0.60 for severity ≥ 2 |
| G3 | ≥ 80% of detected single errors are attributed to the correct component **and** hand |
| G4 | Calibration error (ECE) ≤ 0.10 |
| G5 | On T3 (when recorded): recall reported with a 95% CI. If it is far below T2 (CI excludes the T2 value), the component is downgraded. |

**How gate results reach the learner:**
- A component that passes G1–G4 shows feedback marked **"validated on synthetic errors only"** until G5 is available.
- A component that fails shows **"not assessable yet"** in the dashboard, with no guess.

**Limitations to state in every report:**
- Synthetic perturbations are not learner errors.
- Session is only a proxy for signer.
- S6 is small.
- Team recordings come from non-native signers.
- With about 4 people × 75 clips, T3 confidence intervals will be wide.

## 8. Implementation plan (after approval), each step tested before the next

| Step | Deliverable | Test |
|---|---|---|
| 5.0 | Movement effect measure (new function) + acceptance check | Unit tests; checks from section 5 |
| 5.1 | `isl/model/data.py`: fold dataset, per-fold label status, loss weights, scaler, sampler | Leakage tests; ambiguous ⇒ weight 0; mask handling |
| 5.2 | `isl/model/tcn.py`, `heads.py`, `losses.py` | Shapes; masked frames do not change outputs; overfits one batch |
| 5.3 | `scripts/train_tcn.py`, `configs/tcn_v1.json`, checkpoints (git-ignored) | One fold, one seed; sanity check on validation |
| 5.4 | All folds × 3 seeds, `loso6` and `merged5` | |
| 5.5 | `scripts/evaluate_tcn.py` → `reports/tcn_eval_*.json/.md` with gate results | T1, T1b, T2-clear, T2-ambiguous |

Nothing existing is modified, apart from adding functions next to existing ones.

---

## Results log

### 2026-11-20 — Sign-match head: training and evaluation (clarification approved with the design)
- **Positives:**
  - real correct clips of the target sign;
  - **single**-error synthetic samples of that sign.
- **Negatives:** clips of the other 8 signs presented as the target, **both** their real clips and their synthetic perturbed samples. This way "perturbed or not" occurs in both classes.
- **Excluded:** multi-error samples get weight 0 in this loss.
- **Evaluation (test session only):**
  - AUROC;
  - rejection rate of real correct clips (counts towards G1);
  - a 9×9 sign-confusion table;
  - an **artefact control**: within each class, perturbed vs unperturbed scores should give AUROC ≈ 0.5.
- **Component heads:** real other-sign clips presented as the target should be flagged on the components that really differ between the two signs. Which components differ is decided from training statistics, not from the model.

### 2026-11-20 — Step 5.0: movement measure v2 — **FAILED** the pre-declared criteria
- **Implementation:**
  - `isl/movement_measure.py`: extent, net direction, path length and duration of the main movement segment, each divided by that sign's natural spread over the fold's training clips.
  - `scripts/validate_movement_measure.py` runs the check; results are in `reports/movement_measure_v2_loso6.json`.
- **Procedure:** each sample is judged once, with the spreads of the fold where its source clip is a test clip. CIs are bootstrapped over the 173 source clips.

| criterion | result | 95% CI | n | required | |
|---|---|---|---|---|---|
| C1: correct time-warped samples with effect < 2 | **0.46** | 0.40–0.53 | 327 | ≥ 0.95 | fail |
| C2: amplitude ×0.2 / ×2.2 samples with effect ≥ 2 | **0.68** | 0.63–0.73 | 346 | ≥ 0.80 | fail |

**Share of correct time-warped samples below 2, per descriptor:** extent 0.75, path length 0.74, duration 0.61, direction 0.83.

**Specificity is good:** handshape and orientation errors never trigger the measure (0 clear). Location shifts trigger it in 25–60% of samples, which is the known location→movement coupling.

**Diagnosis (measured, nothing changed afterwards):**
1. **Segment instability.**
   - The main-movement segment comes from hold detection with a fixed speed threshold.
   - Re-timing a correct clip changes the segment beyond the warp factor in 46% of time-warped clips.
   - As a result, extent changes by more than ±20–25% in 38% of them.
2. **Duration conflicts with C1 by construction.** In Good night, Thank you and Pleased the duration spread is at its floor (5%), so a 25–33% tempo change, which counts as correct, scores about 6 spreads.

**Consequence, as agreed in advance:**
- **Movement feedback is "not yet validated".**
- No movement direction or magnitude claims are made to learners.
- Neither the v1 nor the v2 measure can currently decide which movement labels are ambiguous.
- How the movement head is trained, if at all, is an open decision; see PROGRESS.md.

### 2026-11-21: Steps 5.1–5.5 completed
- **Full results:** `docs/TCN_EVALUATION_REPORT.md`. No component passes the gates.
- **Decisions made on validation data only, before the test evaluation:**
  - checkpoint selection on mean validation AUROC (validation loss rose from overconfidence);
  - targets with < 20 clear validation errors are excluded from that fold's test metrics instead of using inner-split thresholds;
  - the severity-aware margin loss was dropped together with the prototypes.

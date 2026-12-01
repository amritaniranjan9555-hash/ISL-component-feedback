# PIPELINE.md: ISL component-wise feedback system, audit and blueprint

> ## Scope update v2 (2026-11-20, approved by the team): this section overrides the rest of the file where they conflict
> - **Input:** **prerecorded video upload only.** No webcam, no live capture, no latency target. `I0`, `I6` and Milestone 10 (webcam demo) are dropped. Upload handling covers phone rotation, variable frame rate and an optional "this video is mirrored" flag.
> - **OpenHands is deferred** (Milestone 5 postponed).
> - **Frontend:** plain HTML/CSS/JavaScript served by a FastAPI backend that runs on a compute node and is reached through VS Code port forwarding.
> - **Real recordings:** the team records correct and deliberately wrong signs following `docs/RECORDING_PROTOCOL.md`. They are used **for testing only**, never for training or threshold tuning. Synthetic errors are **not** accepted as proof of real-world feedback quality.
> - **Environments:** `~/envs/isl_mp39` (unchanged, legacy); `~/envs/isl_dl` (new: PyTorch, FastAPI; same MediaPipe, OpenCV and NumPy pins).
> - **Version control:** git; baseline snapshot on `main`; work on branch `phase2`.
>
> ### System architecture (upload version)
> ```
>  Browser (web/: index.html, app.js, style.css)
>    │ 1. GET /api/signs ──────────────► list of 9 signs + what is available per sign
>    │ 2. POST /api/analyze (video, sign, mirrored?) ──┐
>    │                                                  ▼
>    │                         FastAPI (app/main.py) on a compute node
>    │                           ├─ save upload (app_data/uploads/<id>/)
>    │                           ├─ isl.video_io.prepare_video   (rotation, fps → 15, fit 640×480 box, optional un-mirror)
>    │                           ├─ isl.extraction.extract_to_npz (same MediaPipe code as the dataset)
>    │                           ├─ isl.pipeline (+ features v2)   (same cleaning / features / segmentation)
>    │                           ├─ quality check per hand
>    │                           ├─ analysis engine: Baseline A (DTW) and/or the TCN model (selectable)
>    │                           └─ isl.feedback → structured JSON (schema, section H)
>    │ 3. ◄── JSON feedback + learner landmarks (for overlays) + id
>    │ 4. GET /api/uploads/<id>/video, GET /api/reference/<sign>/video, GET /api/reference/<sign>/landmarks
>    ▼
>  Dashboard: summary · 4 component cards × hand · confidence/"not assessable" · timestamps
>             side-by-side learner/reference video · landmark overlay drawn on <canvas> (no re-encoding)
> ```
>
> ### Module layout (new parts)
> | Path | Purpose |
> |---|---|
> | `isl/features_v2.py` | features v2 (movement `vx, vy, vz, speed`) on top of the unchanged v1 code |
> | `isl/folds.py` | leave-one-session-out folds; per-fold scalers |
> | `isl/model/` | TCN encoder, prototypes, heads, dataset/loader, training loop |
> | `configs/` | fold definitions, training configs (seeds, hyperparameters) |
> | `app/` | FastAPI backend (API + analysis service) |
> | `web/` | static frontend |
> | `learner_recordings/` | team recordings + log (git-ignored) |
>
> ### Milestone order (v2)
> M2 front end and features v2 + folds → M3 synthetic errors (9 signs, per fold) → M4 Baseline A (shared alignment, 9 signs) → M6–7 TCN + training/calibration → M8 feedback engine → M9 API + frontend → M10 evaluation: T1/T2 on dataset folds, T3 on team recordings, with limitations.
>
>
> ### M5 status (2026-11-21): TCN trained and evaluated. NO component passes the feedback gates.
> - **Design:** `docs/TCN_DESIGN.md`. **Full results:** `docs/TCN_EVALUATION_REPORT.md`.
> - **Code:** `isl/model/` (`data.py`, `tcn.py`, `losses.py`, `train.py`, `evaluate.py`); `scripts/{train,evaluate,report,check}_tcn*.py`; `configs/tcn_v1.json`.
> - **Runs:** 33 = `loso6` (6 folds) + `merged5` (5 folds), × 3 seeds. Test evaluation was run once.
> - **Results:**
>   - Ranking is good on unseen sessions: AUROC 0.88–0.97 per hand × component; sign match 0.96–0.98.
>   - False alarms on real correct clips are 6–14% per component (gate ≤ 10%), and about 40% of correct clips get at least one false flag.
>   - Precision 24–75% (gate ≥ 0.80); the failures are mostly the same clip-level false alarms repeated across synthetic copies.
>   - ECE 0.11–0.25 (gate ≤ 0.10; temperature-only calibration cannot correct the logit shift).
>   - Attribution 82% on `loso6` (pass), 77% on `merged5` (fail).
> - **Not assessed:** movement (its measure failed the step 5.0 check). Real learner errors (T3) are not recorded yet.
> - **Consequence:** every component shows "not assessable yet". The next work is reducing false alarms on new signers; see the report, section 8.
> - **Second attempt, `tcn_v2` (report §9):**
>   - Changes: natural-variation correct samples (< 1× spread, training only), 3-seed averaging, Platt calibration; chosen by a validation-only rule committed in advance.
>   - Result: ECE passes for the 3 non-dominant targets, and recall rose to 68–95%.
>   - Still failing: false alarms on correct clips (≈ 43% get at least one flag) and precision. **Still no component passes.**
>   - Thresholds are now searched on the calibrated logit scale (fixes ties at p = 1.0; v1 results unchanged).
>   - Test sessions have now been seen three times. Further fixes need new real data: more signers' correct clips, and T3 error clips.
> - **Third attempt, `tcn_v3` (report §10):**
>   - Change: signer-shift augmentation (person-level feature offsets from training sessions only), chosen on validation (better on all 11 folds).
>   - Bug fixed: the Platt fit diverged on nearly separable validation data, with some negative slopes. It now uses robust Platt; v2 and v3 were re-evaluated.
>   - `loso6` result: ECE passes for all 6 targets; attribution 88%; recall passes.
>   - Still failing: precision for every target (90–100% of its false positives are clips whose correct version is falsely flagged) and location false alarms.
>   - Dominant handshape passes every gate only on `merged5`.
>   - Exploratory: 5th look at the test sessions.
> - **Current best model:** `tcn_v3`, evaluated as the 3-seed average with Platt calibration (`configs/tcn_v3.json`).
> - **Prototype (2026-11-21): `docs/APP_ARCHITECTURE.md`.**
>   - Phase 0 is done: the `loso6` fold-5 bundle, `isl/model/infer.py`, `isl/feedback_policy.py`, `app/` core and the CLI `scripts/analyze_video.py`.
>   - Location and movement are always "not assessable"; handshape and orientation are experimental only.
> ---

Version 1, written 2026-11-20 (Phase 1). Every fact below was checked against the code and data in the repo root on that date. Items marked **(assumption)** or **(to verify)** are not yet proven. Update this file whenever a milestone changes the pipeline.

Status words used in this file: **works** (implemented and tested), **partial** (implemented but incomplete or tested on "Thank you" only), **missing** (not implemented), **broken** (implemented but conflicts with a project decision).

---

## A. Current project status

### What is implemented and works (verified)

| Item | Evidence |
|---|---|
| 190 videos, 9 signs; preprocessing to 15 fps, **640×360** (not 640×480) | `inventory.csv`, `inventory_summary.txt` |
| MediaPipe Pose + Hands landmarks for all 190 videos (NaN + masks; left/right assigned by nearest pose wrist; duplicate hands removed) | `reports/landmark_validation_summary.md`: 190 PASS. Re-extraction is bit-identical. |
| Cleaning: elbow-reach and duplicate rejection, gap fill ≤ 5 frames, Savitzky–Golay smoothing, body frame (shoulder midpoint, shoulder-width unit) | `isl/cleaning.py`, 13 tests |
| 51 features per hand per frame (29 / 7 / 9 / 6) for all 190 videos | `isl/features.py`, `features/`, identical dimensions everywhere |
| Rest / hold / move / missing segmentation for all 190 videos | `isl/segmentation.py` |
| DTW core (band, masks, path normalisation); per-component comparison | `isl/dtw.py`, `isl/compare.py`, 16 DTW tests |
| Reference bank, scoring, feedback, HTML report, video/webcam input code | **"Thank you" only**: `reference_bank/55_thank_you/` |
| Recording sessions S1–S6 recovered from .MOV metadata | `reports/recording_sessions.csv` |
| Synthetic error generator, DTW-aligned pairs, baseline evaluation on synthetic errors | full catalogue for "Thank you"; reduced set (one source per session, severity 2–3) for the other 8 signs |
| Tests | 92/92 pass on a compute node (software checks, **not** model accuracy) |

### What is incomplete, broken or needs redesign

| # | Problem | Kind | Consequence |
|---|---|---|---|
| 1 | **The DTW baseline aligns each component separately** (`compare_hand` runs one DTW per component). This contradicts the decision "one shared temporal alignment". A shared-path distance (`aligned_to_movement`) is computed but not used for scoring. | broken (methodology) | Baseline A must be changed to score along one shared path |
| 2 | A reference bank, variability statistics and feedback exist for "Thank you" only | partial | Need banks per sign, per fold |
| 3 | No learned model, no PyTorch environment, no model code. No Siamese or neural experiment exists anywhere in the repository. | missing | Milestones 6–7 start from scratch |
| 4 | Movement features: `x, y` are identical to location's `palm_x, palm_y` (380/380 hand-sequences); `dx` correlates 0.95 with `vx`; `dir_x/dir_y` are NaN on 50% of valid frames; there is no depth | needs redesign | Location counted twice; weak movement labels |
| 5 | Synthetic movement labels are mostly "ambiguous" (74/95 severe movement errors within 2× natural variation); 4/38 time-warped *correct* examples show a spurious movement effect | partial | Movement training labels are unreliable |
| 6 | The synthetic generator changes the primary hand only; it lacks "shift elbow with hand", path reversal and dropped repetition; only one hand per sample | partial | Two-handed signs (3 of 9) under-covered |
| 7 | Bands (median / Tukey fence) are per sign from about 19 references; close vs within is unstable across processing paths (15/24 agreement; 24/24 with 2 bands) | partial | Use pooled, normalised calibration instead |
| 8 | No streaming live inference; latency never measured; webcam code tested only with a video file as the "camera" | missing | Requirement 1 unproven |
| 9 | No git repository, no configuration files, no seeds or configs for training | missing | Phase 2 needs `git init` (with your approval) |
| 10 | Component order differs between modules (`isl/compare.py` vs `isl/synthetic.py`) | risk | Always index by name; a loader must use one order |
| 11 | Signer IDs unknown. Sessions are a proxy, and S1/S2 may be one person. S6 has 0 usable clips for "How are you" and "Good night". | data limit | Leave-one-session-out, reported with caveats |
| 12 | No OpenHands environment, checkpoint or INCLUDE official split file in the repository | missing | Milestone 5 |

---

## B. Dataset audit (verified 2026-11-20)

- **190 videos, 9 signs**, originals 1920×1080 at 25.0 fps (MOV), 2.8 GB; preprocessed copies are 640×360 at 15.0 fps (MP4).
- **2 cameras** (Canon EOS 1200D, EOS 600D), **6 recording sessions** (S1–S6), all on 2019-03-11. Each session is one person signing all 9 greetings in order, 3–4 repetitions each.
- **Signer identities: not available** in INCLUDE metadata, filenames or folders. `signer_id = unknown` everywhere.
- No left-dominant signer was found: the right hand is primary for all 9 signs.

| Sign | Videos | Frames (15 fps) | Two-handed | Usable refs* | Usable per session | Hand detection L / R | Holds per clip (primary) | Clips with no hold | Ref. bank |
|---|---|---|---|---|---|---|---|---|---|
| Hello | 21 | 28–50 | no | 19 | S1:4 S2:4 S3:3 S4:3 S5:3 S6:2 | 0.94 / 0.69 | 1.1 | 4 | – |
| How are you | 21 | 36–60 | **yes** | 18 | S1:4 S2:4 S3:4 S4:3 S5:3 S6:0 | 0.71 / 0.65 | 1.3 | 2 | – |
| Alright | 21 | 31–52 | **yes** | 19 | S1:4 S2:4 S3:4 S4:3 S5:3 S6:1 | 0.69 / 0.72 | 1.3 | 0 | – |
| Good Morning | 21 | 25–54 | no | 19 | S1:4 S2:4 S3:4 S4:3 S5:3 S6:1 | 0.85 / 0.73 | 1.1 | 4 | – |
| Good afternoon | 22 | 28–55 | no | 22 | S1:4 S2:5 S3:4 S4:3 S5:3 S6:3 | 0.84 / 0.78 | 1.0 | 6 | – |
| Good evening | 21 | 32–57 | no | 21 | S1:4 S2:4 S3:4 S4:3 S5:3 S6:3 | 0.86 / 0.74 | 1.0 | 5 | – |
| Good night | 21 | 33–56 | no | 18 | S1:4 S2:4 S3:4 S4:3 S5:3 S6:0 | 0.85 / 0.63 | 0.7 | 6 | – |
| Thank you | 21 | 31–52 | **yes** | 19 | S1:4 S2:4 S3:4 S4:3 S5:3 S6:1 | 0.66 / 0.75 | 1.2 | 3 | yes |
| Pleased | 21 | 26–52 | no | 18 | S1:4 S2:4 S3:3 S4:3 S5:3 S6:1 | 0.85 / 0.68 | 0.8 | 3 | – |

\*Usable = primary hand visible in ≥ 50% of the signing span, with ≥ 8 valid frames, and pose valid in ≥ 90% of frames. These are the existing bank criteria.

**Preprocessing outputs:** `preprocessed/` (190), `landmarks/` (190 + 1 legacy file), `features/` (190), `features/handshape_scaler.json` (computed over all 190 videos, so for training it must be **re-fitted per fold**).

**Resolution check (your 3.1).** One clip per sign, each converted by the same OpenCV path at both sizes, with MediaPipe on each:

| Measure (median over clips) | 640×360 | 1280×720 | 1280 better in |
|---|---|---|---|
| Right-hand detection in the active range | 0.650 | 0.667 | 5/9 |
| Right-hand finger-angle jitter during holds (°) | 2.92 | 4.01 | 2/7 |
| Right-hand fingertip jitter (÷ palm length) | 0.132 | 0.135 | 5/7 |
| Left-hand finger-angle jitter (°) | 3.47 | 3.01 | 6/8 |
| Palm size (px) | 21.7 | 43.4 | 9/9 |

**Decision:** keep 640×360. Doubling the resolution doubles the hand size but gives no consistent improvement in detection or handshape stability. Hands are lost mostly during fast movement (motion blur), which resolution doesn't fix. Evidence is limited (9 clips, 0–8 hold-frame pairs per clip), so this is revisited if handshape is the weak component in Milestone 9.

**Pose and Hands on the same frame:** `scripts/batch_extract_landmarks.py::extract_video` passes the same `mp.Image` and the same `timestamp_ms` to both landmarkers (verified in code).

**Hand side:** in raw data, 7 frames out of about 11,600 detections have a hand nearer the opposite pose wrist. After cleaning, 5 frames are rejected (4 duplicates, 1 unreachable).

---

## C. Codebase audit (summary)

| Module | Role | Verdict |
|---|---|---|
| `scripts/batch_extract_landmarks.py` | MediaPipe extraction, wrist-based hand assignment, duplicate removal | keep |
| `isl/cleaning.py` | rejection, gap fill (≤ 5), Savitzky–Golay (window 5, order 2); body coordinates `((p − o)·x̂, (p − o)·ŷ) / median shoulder width`; hand world landmarks rotated to body axes | keep. Add a learner-side **mirror/dominance** step (`mirror_clean` exists but is unused). |
| `isl/features.py` | handshape 29 (3-D, rotation/scale invariant), location 7, movement 9, orientation 6 | keep v1; **add v2 alongside** (section E.2) |
| `isl/segmentation.py` | rest (palm y < −1.3 sw), hold (< 0.6 sw/s for ≥ 2 frames), move, missing; active range | keep. Thresholds were tuned on "Thank you"; **verify per sign** (6 Good-afternoon / Good-night clips have no hold). |
| `isl/dtw.py` | own DTW (no external package): Euclidean / standardised-RMS / angular local metrics, symmetric Sakoe–Chiba band on normalised time (window 0.25), cost ÷ path length, masks, `cost_along_path` | keep |
| `isl/compare.py` | 4 independent DTWs per hand + "aligned_to_movement" distances | **modify:** one shared path per attempt–reference pair |
| `isl/scoring.py`, `isl/assess.py` | median over references; Tukey bands per sign; unreliable/unavailable statuses | modify: pooled, normalised calibration; three separate outputs |
| `isl/descriptors.py`, `isl/feedback.py` | hint sentences from descriptor fences | modify: signed deviations at aligned steps → JSON schema (section H) |
| `isl/synthetic.py`, `isl/dl2_data.py` | perturbations, effect/ambiguity, aligned pairs, fold split | extend (section E.4) |
| `isl/video_io.py`, `scripts/isl_feedback.py`, `scripts/record_attempt.py` | file and webcam input, CLI | extend to streaming and latency timing |
| `tests/` | 92 tests | keep and extend |

**Environment:** `~/envs/isl_mp39` (Python 3.9, MediaPipe 0.10.21, NumPy, SciPy, OpenCV; **no PyTorch**). The HPC has GPU partitions `h200` (2× H200) and `rtx` (MIG slices of 24–48 GB), so Colab is not needed. OpenCV and MediaPipe only load on compute nodes.

---

## D. Proposed system (learned model as the main system)

### D.1 Idea in one paragraph
A small **shared temporal encoder** turns every frame of a clip into **component tokens** (handshape, location, movement, orientation × dominant and non-dominant hand). For each sign the model keeps **K = 2 learned prototype sequences** of these tokens (variant slots), learned from correct training clips only. An attempt is aligned **once** to the target sign's closest prototype, using the movement token stream (shared alignment). Small heads compare the aligned tokens to give:
1. target match (pass / mismatch / uncertain)
2. per hand × component error probability, severity, and the frames affected

**Direction and amount are not guessed by the network.** They are measured as signed deviations in interpretable feature space (shoulder widths, degrees, ratios) between the attempt and the training clips of that sign, at the aligned steps the network flagged. Every correction is therefore backed by a measured number.

### D.2 Training pipeline
```
INCLUDE Greetings .MOV (190)
  └─► preprocess 15 fps / 640×360 ─► MediaPipe Pose+Hands ─► cleaning + body frame
        └─► features v2 (per frame: 2 hands × [handshape 29 | location 7 | movement 4 | orientation 6] + hand distance, + 9 masks)
              └─► SPLIT by recording session (leave-one-session-out, before any augmentation)
                    ├─ train sessions ─► fit scalers, natural-variation stats, prototype init (per sign)
                    │                └─► error-synthesis engine (labels: hand, component, direction, magnitude, frames)
                    │                      └─► training batches: correct clips + perturbed clips (+ other-sign clips as mismatches)
                    │                             └─► ENCODER (component-factorised TCN) ─► tokens
                    │                                   ├─ prototype assignment + shared DTW alignment (no gradient through the path)
                    │                                   └─ heads: sign/match, p_error[hand×comp], severity, per-step error
                    │                                         losses: prototype CE + component BCE + per-step BCE
                    │                                                 + severity-aware margin + severity regression
                    ├─ validation session (inside the training folds) ─► early stopping, pooled thresholds (grouped CV)
                    └─ test session (never seen) ─► T1 correct clips, T2 synthetic errors (+ T3 real errors when recorded)
```

### D.3 Inference pipeline (live)
```
webcam frames (not mirrored) ─► MediaPipe per frame WHILE recording (streaming) ─► end of sign detected (return to rest)
  └─► cleaning + features v2 (same code as training) ─► input-quality check per hand (reliable / unreliable / unavailable)
        └─► encoder ─► align to the target sign's K prototypes (pick the closer) ─► heads
              ├─ target match: pass / mismatch / uncertain (+ calibrated confidence)
              ├─ per hand × component: p_error, severity, flagged frames ─► phase (start / movement / final hold)
              └─ measured signed deviation at flagged frames vs stored per-sign training statistics
                    └─► evidence = supported / direction_only / differs_only ─► ONE main correction (JSON + sentence)
```
No dataset search happens at inference: the prototypes and per-sign statistics are a few kilobytes stored with the model.

### D.4 How each mentor requirement is met
| Requirement | How |
|---|---|
| 1. ≤ 1 s on a laptop CPU | MediaPipe runs during recording. After the sign ends: cleaning and features (ms), a TCN with about 0.2 M parameters on ≤ 60 frames, and DTW against 2 prototypes of about 24 steps. The median and 95th percentile **will be measured** on your laptop (Milestone 10); not claimed before then. |
| 2. Learned model is the main system | Encoder, prototypes and heads are trained end to end; DTW is used only as an alignment operator, and Baseline A stays the benchmark |
| 3. One integrated model for 9 signs | One shared encoder; per-sign prototypes are rows of one parameter tensor; one set of heads |
| 4. Precise feedback | Hand × component heads + flagged frames + measured signed deviations; the evidence level limits the wording |
| 5. External comparison | OpenHands SL-GCN INCLUDE checkpoint, separate environment, only clips outside its training split (Milestone 5) |
| 6. Explainability | Section F answers the five questions using concrete quantities |

---

## E. Architecture decision

### E.1 Options compared
| Option | For | Against (for about 190 clips / 9 signs) | Decision |
|---|---|---|---|
| **Component-factorised TCN** (dilated 1-D conv) | Few parameters; stable on small data; masks are easy (missing tokens); fast on CPU; component streams stay separate, so errors are attributable | Limited receptive field (about 1–2 s with 3–4 layers is enough for 2–4 s signs) | **Recommended** |
| Transformer over body-part tokens | Flexible; attention can show which tokens matter | Data-hungry; overfits with about 150 training clips per fold; attention weights are not a reliable explanation | Ablation only, if time allows |
| ST-GCN over raw joints | Standard for sign recognition (OpenHands uses SL-GCN) | Works on raw joints and loses our invariant engineered features; heavier; components are mixed in joint channels | Used only as the **external baseline** (OpenHands) |
| GRU/LSTM | Simple | Sequential; no advantage over TCN here | No |
| Plain Siamese pair network | Simple contrastive training | See E.3 | Rejected as the main design |
| MLP on DTW-aligned features (no temporal encoder) | Smallest possible learned model | No temporal context for localisation | **Ablation** ("simpler encoder" remedy) |

### E.2 Input representation: features v2 (new files alongside v1; v1 untouched)
- **Movement 9 → 4: `vx, vy, vz, speed`.**
  - Drop `x, y`: they are identical to location's palm x, y in 380/380 sequences, so location errors would be counted twice.
  - Drop `dx, dy`: correlation 0.95 with `vx, vy` at a fixed 15 fps.
  - Drop `dir_x, dir_y`: NaN on 50% of valid frames, and recoverable from `vx, vy`.
  - Add **`vz`**: wrist depth velocity from pose world landmarks. Depth carries part of the forward motion (median 0.16 shoulder widths in the "Thank you" core vs 0.44 in the image plane). It is noisy, so it is kept only if it survives the Milestone 2 check.
- **Handshape 29, location 7 and orientation 6 are unchanged.**
- **Total per side:** 2 × 46 + 1 = 93 values + 9 masks, by hand role (dominant, non-dominant).
- **Dominance:** keep the sign-level primary hand (right for all 9 signs). For learners, a per-attempt dominance check, plus `mirror_clean` when a learner signs left-handed (`mirror_clean` exists but is unused).

### E.3 Why not a plain Siamese network, and what replaces it
| Weakness of a plain Siamese (attempt, reference) network | How the proposed design addresses it |
|---|---|
| Needs a stored reference and a search over references at inference (latency, depends on the chosen reference) | Learned **per-sign prototypes** (K = 2 variant slots) are compact and fixed; no search |
| The score depends on which reference was paired; signer style is confused with error (the S2/S6 problem) | Prototypes are trained over all training signers; the K = 2 slots let a second valid form exist |
| Pair explosion and imbalance; easy pairs dominate | Each clip is compared with its sign's prototypes; hard negatives are the other signs' prototypes and perturbed clips |
| One global distance: can't say *which* component or *when* | Component-factorised tokens, shared alignment, per-step and per-component heads |
| Distances aren't calibrated across signs | Distances normalised by per-sign natural variation (training folds) + a pooled threshold from grouped CV |
| Pairwise contrastive learning ignores error size | **Severity-aware margin:** the distance of a perturbed component must exceed m₀ + α·severity |

**Losses (initial weights, to be tuned on validation sessions only):**
- Prototype cross-entropy for the sign (1.0)
- Component BCE per hand × component (1.0)
- Per-step localisation BCE (0.5)
- Severity-aware margin (0.5)
- Severity regression (0.25)

**Prototype learning:** prototypes are initialised from k-medoids of aligned training-clip tokens and updated by gradient. Alignment uses a hard DTW path, recomputed each epoch with no gradient through the path (simple and stable). Soft-DTW is a later option only if needed.

### E.4 Error-synthesis engine (extends `isl/synthetic.py`)
Existing transforms are kept (finger curl/spread/straighten, thumb tuck, forearm and wrist rotation, location shift, movement amplitude/direction/truncate/repeat). To add:
- location shift moves **wrist and elbow** together
- path **reversal**
- **dropped repetition**
- perturbations on **either hand**, including the non-dominant hand in the 3 two-handed signs
- labels for **direction** (signed vector) and **affected frames**

The **2× natural-variation ambiguity flag** stays. Movement labels are only trusted after features v2 (problem 5). A sample stratified by sign and component is set aside for **ISL signer validation**. Everything is generated per fold from **training-fold source clips only**.

#### E.4 as implemented (M3, 2026-11-20): `isl/synthesis_v2.py`, `scripts/generate_synthetic_v2.py`
- **Done:**
  - Location shifts move the pose elbow and wrist of that arm, and the image-space hand, by the same displacement. This is tested, and the body↔pixel round trip is checked.
  - Errors can target either hand. Two-handed signs get non-dominant handshape, location and orientation errors at severities 2 and 3.
  - Every error stores a direction record: location vector in shoulder widths (outward = away from the midline on that hand's side), finger set and degrees, rotation axis and degrees, movement scale, rotation, truncation fraction or repetition.
  - A per-hand wrist-depth series goes through every transform: scaled with amplitude, frozen by truncation, re-timed by repetition or time warp. As a result, `vz` stays consistent.
  - Per-frame "modified" masks are stored for each of the 8 targets (role × component).
- **Changed from the plan:**
  - *Movement reversal* is not a separate type. Playing frames backwards makes the hand jump between positions. The 180° path rotation (movement direction, severity 3) already produces a reversed path.
  - *Dropped repetition* is approximated by `truncate`, since none of the 9 signs has a lexical repetition that could be removed.
- **Per clip:**
  - 3 positives: untouched, plus time warps ×0.75 and ×1.33.
  - Dominant hand: 5 handshape + 4 location + 3 orientation + 4 movement types × 3 severities, plus repeat, giving 49.
  - Non-dominant hand (two-handed signs only): 24.
  - 6 multi-error samples.
  - Total: 82 samples per two-handed clip and 58 per one-handed clip.
- **Generated (2026-11-20, compute node):**
  - 173 usable source clips across all 9 signs; 17 clips are not usable under the reference-bank rule.
  - 11,354 samples, 18 MB, in `dl2_data/synth_v2/`. The log is `reports/synth_v2_generation.log`.
  - 24 variants were skipped, all from Alright `MVI_0095` (S6): its non-dominant hand never leaves rest, so it has no active range.
  - Non-dominant spreads are `None` for one-handed signs. They are not needed, because no errors target that hand there.
- **Fold use (no leakage):**
  - Labels do not depend on the fold. A sample's split is the split of its *source clip's session* in `configs/folds_<scheme>.json`.
  - T2 (the synthetic test set) of fold k is every sample whose source session is fold k's test session.
  - Label quality uses `isl.synthesis_v2.label_status`. It divides the *raw* effects stored per sample by spreads fitted only on fold k's training clips (`dl2_data/synth_v2/spreads_<scheme>.json`).
  - A labelled target whose effect is below 2× natural spread is `ambiguous`.
- **Effects:** `isl.dl2_data.effect_ratios` is now `normalise_effects(raw_effects(...))`. The behaviour is unchanged, and the v1 tests pass.
- **Known couplings (inherent, not bugs):**
  - A location shift is ramped in and out, so it also changes the velocity (movement) features during the ramp.
  - Movement transforms change positions (location features).
  - Labels name the *intended* component. Evaluation must report confusions with the coupled component separately.
- **Label quality, measured on "Thank you" (loso6; each clip judged with the spreads of the fold where it is test; single-error samples):**

  | target | clear at s1 | clear at s2 | clear at s3 |
  |---|---|---|---|
  | dominant handshape | 80/95 | 93/95 | 95/95 |
  | dominant location | 17/76 | 45/76 | 67/76 |
  | dominant orientation | 34/57 | 57/57 | 57/57 |
  | dominant movement (s2 includes repeat) | 6/76 | 12/95 | 22/76 |
  | non-dominant handshape (s2/s3 only) | n/a | 94/95 | 94/95 |
  | non-dominant location (s2/s3 only) | n/a | 46/76 | 62/76 |
  | non-dominant orientation (s2/s3 only) | n/a | 57/57 | 57/57 |

  - **Movement labels are mostly ambiguous** under the current movement effect measure (core-segment DTW, normalised by between-session DTW). Either the movement perturbations are within natural cross-session variation, or the measure is too coarse; this is not yet resolved.
  - Movement results on synthetic data must therefore be reported separately for *clear* and *ambiguous* labels, and must not be called validated.
  - Real deliberate-error recordings (T3, `docs/RECORDING_PROTOCOL.md`) are the deciding test.
- **Still pending from E.4:**
  - The ISL-signer validation sheet. A signer needs a rendered skeleton or video of each perturbed sample, and this rendering is not built yet. Planned together with the M9 overlay code.

### E.5 Other decisions
- **Frame rate:** keep 15 fps. The data already exists, 25 fps costs 1.7× more compute, and there is no evidence of benefit at this hand size and blur.
- **Sequence length:** variable (25–60 frames) with masks; no resampling to a fixed length.
- **Pretraining:**
  - **OpenHands weights:** not usable for our encoder (27 keypoints, SL-GCN, a different representation).
  - **Masked-feature pretraining:** on all training-fold clips, as one ablation, with low expectations (only about 150 clips per fold).
- **Splits:**
  - leave-one-session-out (6 folds), plus a 5-fold variant with S1 + S2 merged (they may be one person)
  - one training session serves as validation, inside each fold
  - S6 cannot test "How are you" or "Good night" (0 usable clips); reported per sign
- **Scalers, prototypes, natural-variation statistics and thresholds are fitted on training sessions only.** The current `features/handshape_scaler.json` uses all 190 videos and must not be used in training or evaluation.

---

## F. Explainability (the five questions)
1. **What does correct look like?** Each sign's K prototype token sequences, learned from correct training clips. Per-sign raw-feature statistics (mean and natural spread at each prototype step) are stored for the deviation step.
2. **Recognising an incorrect performance:** the aligned token distance to the target prototype is normalised by that sign's natural variation, and the heads output p_error. A different sign shows up as a better match to another sign's prototype → "mismatch".
3. **Which component:** the tokens are component-factorised, so each head sees only one hand × component difference, and the per-step heads say when.
4. **Direction and magnitude:** the measured signed deviation of the interpretable features at the flagged steps (for example, location Δy in shoulder widths; palm-normal rotation in degrees; finger flexion in degrees; movement size and speed as ratios to the prototype's statistics). It is "supported" only when the sign of the deviation is consistent across flagged frames and its size exceeds natural variation.
5. **The sentence:** the error with the highest p_error × severity and "supported" evidence comes first, rendered from templates (hand, component, direction, amount in words, phase); weaker evidence produces weaker wording.

---

## G. Pipeline blueprint (stage by stage)

### G.1 Training and offline data
| # | Stage | Input → output (shape, unit) | Existing code | Status | Change | Proving tests |
|---|---|---|---|---|---|---|
| T0 | Inventory | `extracted/Greetings/*/*.MOV` → `inventory.csv` (190 rows) | `scripts/create_inventory.py` | works | reuse | 190 rows; header cross-check with OpenCV (done) |
| T1 | Preprocess | MOV 1920×1080 @ 25 → MP4 640×360 @ 15 | `scripts/batch_preprocess.sh` (ffmpeg); `isl/video_io.prepare_video` (OpenCV, learners) | works | reuse | `tests/test_video_io.py`; converted-vs-ffmpeg comparison |
| T2 | Sessions | MOV metadata → `reports/recording_sessions.csv` (S1–S6) | `scripts/recover_sessions.py` | works | reuse | `TestSessions` |
| T3 | Landmarks | MP4 → pose (T,33,4), hands (T,21,3) ×2, world (m), presence masks; NaN = missing | `scripts/batch_extract_landmarks.py::extract_video` | works | reuse | `scripts/validate_landmarks.py` (190 PASS); bit-identical re-extraction |
| T4 | Cleaning + body frame | raw → `*_body` (T,21,2) shoulder widths, `*_world_body` (T,21,3) m, masks detected/rejected/interpolated/valid | `isl/cleaning.py::clean_sequence` | works | reuse | `tests/test_cleaning.py` |
| T5 | Dominance / mirroring | clean → dominant / non-dominant roles | `isl/reference_bank.choose_primary_hand`; `isl/cleaning.mirror_clean` (unused) | partial | modify (per-attempt dominance check, mirror on left-dominant) | new handedness tests |
| T6 | Features v1 | clean → 51 per hand + hand distance | `isl/features.py::compute_features` | works | reuse (kept for Baseline A and the existing prototype) | `tests/test_features_segmentation.py` |
| T6b | Features v2 | clean (+ pose world) → 46 per hand + hand distance + 9 masks | — | missing | new module, new files `features_v2/` | dimension, unit, invariance and NaN-vs-mask tests; vz noise check |
| T7 | Segmentation | movement → labels (T,), active range | `isl/segmentation.py::segment_hand` | partial (tuned on "Thank you") | verify per sign; change thresholds only with evidence | per-sign figure review; existing tests |
| T8 | Fold manifest | sessions → clip-level LOSO folds (train / val / test) | `isl/dl2_data.fold_masks` (pairs only) | partial | new clip-level fold file | leakage tests: no source, session or augmentation crosses folds |
| T9 | Per-fold statistics | train clips → scalers, natural variation, prototype init | `features/handshape_scaler.json` (global — leaks) | partial | new per-fold fitting | tests: fitted only on training ids |
| T10 | Error synthesis | clean + spec → perturbed clip + labels (hand, component, direction, magnitude, frames) | `isl/synthetic.py`, `scripts/generate_synthetic_errors.py` | partial | extend (E.4); all 9 signs, per fold | `tests/test_dl2_data.py` + new isolation tests; signer validation sheet |
| T11 | Model | tokens, prototypes, heads | — | missing | new `isl/model/` + `configs/` | shape, mask, overfit-one-batch, seed-reproducibility tests |
| T12 | Training | per fold → checkpoint, logs | — | missing | new `scripts/train.py` (GPU partition) | loss curves; validation-only tuning |
| T13 | Calibration | validation predictions → pooled thresholds, temperature | `isl/scoring.py` (per-sign Tukey) | partial | modify: pooled, normalised, grouped CV | calibration tests |
| T14 | Baseline A | references (train fold) → component distances on ONE shared path; median over refs; normalised; pooled threshold | `isl/compare.py`, `isl/dtw.cost_along_path`, `scripts/evaluate_component_baseline.py` | **broken** (per-component alignment) | modify | test: all components use the same path; 9 signs |
| T15 | Baseline B | Holistic → 27 keypoints → SL-GCN → top-k over 263 or 9 classes | — | missing | new, separate environment | runs on known test-split clips; split-overlap check |

### G.2 Inference (live demo)
| # | Stage | Input → output | Existing code | Status | Change | Proving tests |
|---|---|---|---|---|---|---|
| I0 | Capture | webcam → frames (not mirrored) | `isl/video_io.record_webcam`, `scripts/record_attempt.py` | partial (never tested on a real webcam) | modify: per-frame MediaPipe while recording; end-of-sign detection | laptop test; mirroring check |
| I1 | Landmarks + cleaning + features v2 | frames → (T,93) + (T,9) masks | `extract_video`, `clean_sequence`, (T6b) | partial | reuse + v2 | same-code check: offline file vs streaming gives identical features |
| I2 | Input quality | masks → reliable / unreliable / unavailable per hand | `isl/reference_bank.hand_quality`, `isl/assess._capture_note` | works | reuse | existing tests |
| I3 | Model + shared alignment | features + target sign → match, p_error[2×4], severity, per-step errors | — | missing | new | latency test; determinism |
| I4 | Measured deviations | aligned steps + per-sign statistics → signed deviation, evidence level | `isl/descriptors.py` (fence checks) | partial | modify | tests per component: sign and units |
| I5 | Feedback | outputs → JSON (section H) + one main sentence | `isl/feedback.py`, `isl/report_html.py` | partial | modify to the schema | rule tests: no advice without evidence |
| I6 | Latency | timestamps → median, p95, model-only, end-to-end | — | missing | new | measured on your laptop |

### G.3 Evaluation
| Set | Content | Status |
|---|---|---|
| T1 | held-out correct clips, per fold, all 9 signs → false-alarm rate | partial (synthetic-free part exists) |
| T2 | synthetic errors on held-out sessions, all 9 signs → AUC, F1 per hand × component, main-error accuracy, direction within 45°, magnitude error, Spearman(severity) | partial (Baseline A on synthetic errors only) |
| T3 | team-recorded real errors labelled with an ISL signer | missing (needs you) |
| T4 | blind human rating of sentences | missing (needs you) |
| Ablations | pretraining, contrastive loss, severity margin, masks, shared alignment, synthetic data | missing |

Metrics are reported per sign, per component, per hand and overall; poor signs are never hidden behind averages.

---

## H. Feedback output schema (to be implemented in Milestone 8)
Fields follow the brief.

| Field | Meaning |
|---|---|
| `target_match` | `pass` / `mismatch` / `uncertain`, with `target_match_confidence` |
| `quality` | per hand: `reliable` / `unreliable` / `unavailable` |
| `errors[]` | per hand × component: `p_error`, `severity` (0–1), `correction{direction, amount, unit, amount_words}`, `evidence` (`supported` / `direction_only` / `differs_only`), `phase`, `frames`, `seconds`, `message` |

- **Units:** location in shoulder widths; orientation and finger bend in degrees; movement size and speed as ratios.
- **Frames:** indices on the learner's processed 15 fps timeline; `seconds` = frame / 15.
- **`score`** is defined only after calibration. It is never presented as accuracy.

---

## I. Milestones and go/no-go checks
| M | Objective | Deliverables | Go criterion | Main risk |
|---|---|---|---|---|
| 1 | Audit (this document) | `docs/PIPELINE.md` | your approval | — |
| 2 | Front end for 9 signs | features v2, dominance/mirroring, per-sign segmentation review, fold manifest, per-fold scalers | all tests pass; v2 shapes and units valid; vz kept or dropped with evidence; no-leak tests | vz too noisy |
| 3 | Synthesis + test sets | extended engine, per-fold T2 sets for 9 signs, signer-validation sheet | isolation tests; ≥ 70% unambiguous labels per component except movement (reported) | movement labels still weak |
| 4 | Baseline A (shared alignment, 9 signs) | per-fold banks, pooled calibration, T1/T2 results | reproducible per-sign tables | weak signs |
| 5 | Baseline B (OpenHands) | separate environment, Holistic extraction, split-respecting evaluation | runs on unseen clips; 9-way and 263-way results | checkpoint, library or split unavailable |
| 6 | Model | `isl/model/`, configs, tests | overfit-one-batch; deterministic | — |
| 7 | Training + calibration | per-fold checkpoints, thresholds | validation-only tuning; compared with Baseline A on T1/T2 | does not beat A → diagnose, report honestly |
| 8 | Feedback | schema, rules, messages for 9 signs | rule tests; no unsupported corrections | — |
| 9 | Evaluation + ablations | tables per sign, component and hand; core 3 ablations | all numbers reproducible from configs | T3/T4 data late |
| 10 | Webcam demo | streaming app, latency report | measured median and p95 ≤ 1 s on your laptop | laptop speed |

---

## J. Needed from you
1. **Deadline and team size**, to decide what to cut.
2. **Approval to run `git init`** in the project (needed for branches and commits in Phase 2).
3. **Approval to create a new PyTorch environment** on the HPC (for example `~/envs/isl_dl`), so `isl_mp39` stays unchanged.
4. **An ISL signer** for validating synthetic errors and labelling T3, plus a **T3 recording plan**: who records, which signs, which errors.
5. **Your laptop:** OS, CPU, webcam, and whether MediaPipe and PyTorch can be installed there (needed for the latency figures).
6. Whether you can **ask AI4Bharat for signer IDs** (it would turn sessions into real signer splits), and your view on merging S1 and S2.
7. Permission to **download the OpenHands INCLUDE checkpoint and INCLUDE's official train/test split** (the split is a Google Drive link in `record_metadata.json`) in Milestone 5.

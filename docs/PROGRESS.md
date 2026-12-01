# PROGRESS.md

Session log. Newest first. Details and decisions are in `docs/PIPELINE.md`.

## 2026-11-21: Speed robustness Experiment 0 (diagnostic only)
- **Built:** an interpolation-based temporal variant generator (`isl/speed_variants.py`) and a harness (`scripts/speed_experiment.py`).
  - The harness is role-guarded: S6 cannot be opened.
  - The config is fixed, and two runs gave identical results.
- **Data:** fold 5 S1 only (36 clips, 890 clear synthetic errors, 288 wrong-sign presentations). Bundle thresholds were not refitted.
- **Findings** (details in `docs/SPEED_ROBUSTNESS.md`):
  - The sign check's sensitivity to slow signing persists with interpolation (gate 5.6% → 25% at ×2). Extra rest at the clip ends gates 44% of correct clips.
  - Mechanisms: velocity size (a velocity oracle removes about half of the slow-down drift) and averaging over rest frames (trimming removes about 94% of the extra-rest drift). Wrong-sign detection and AUROC are unchanged.
  - Component flags are fairly stable. Synthetic-error recall does not drop more than 3 points except non-dominant handshape at ×0.5 (−5, 12 clips).
  - Hints on correct clips rise from 19% to 28–31% under uneven timing.
- **No intervention; no improvement claimed.** The app, bundle, thresholds and policy are unchanged.

## 2026-11-21: Phone-video testing guide
- Added `docs/PHONE_VIDEO_TESTING.md` and `docs/phone_test_log_template.csv` (no code changes).
- Recording: landscape, rear camera, head to hips, rest-sign-rest, 2–6 s.
- Contents: limits from `configs/app.json`, an 18-clip test plan, the log fields, how to read each outcome, and how to run the app (including the unconfirmed VS Code forwarding).

## 2026-11-21: 9 validated handshape hints enabled
- **Enabled:** finger bend, "more bent" and "straighter", for the index, middle and ring fingers and the little finger (pinky); and "fingers more spread".
- **Shown only:** on handshape cards flagged "possible difference", with descriptive wording and an experimental note. Otherwise a fallback note.
- **Unchanged:** the sign-match gate still hides cards by default. Model, calibration and thresholds are unchanged.
- **Details:** `docs/APP_ARCHITECTURE.md`. 210 tests pass.

## 2026-11-21: Feedback design A+B done; Phase C hint validation (analysis only)
- **A (gate):** a low sign match hides the component cards by default, with "Show experimental component results anyway".
- **B (wording):** "None of the checked differences detected" / "Possible difference detected"; each card says what the model checks; the score is only under "Technical details".
- **C (hint validation):** the existing descriptor hints were tested on fold 5 validation synthetic errors, with references from training clips only and rules committed first.
  - Pass both gates: 9 of 16 hint types, all finger bend (index, middle, ring, pinky; more bent or straighter) and "fingers more spread".
  - Fail: orientation (palm faces / fingers point) and thumb bend.
  - Too few samples: the thumb–index hints and "fingers closer together".
  - Caveats: finger-bend agreement is partly true by construction. On correct clips, hints still fire (index more bent 11%).
  - **No hint is enabled yet;** it needs a team decision. Details: `docs/FEEDBACK_HINTS_VALIDATION.md`.

## 2026-11-21: Prototype Phase 1 (web API + page) done
- **Environment:** `httpx` installed in `~/envs/isl_dl` only, verified before and after; `isl_mp39` unchanged.
- **Built:**
  - FastAPI app `app/main.py` (signs, analyze, job result, health).
  - Plain frontend in `web/`.
  - `scripts/serve_app.sh`, `scripts/port_relay.py`.
- **Reuse:** Phase 0 `app.service` and the inference code are used unchanged; nothing is duplicated.
- **Port forwarding:**
  - Login node → compute node HTTP works.
  - SSH into compute nodes is refused, so the relay on the login node is the fallback (tested).
  - VS Code's own forwarding to `cnXX:port` still needs a click test by the user.
- **Tests:** 189 pass, including an end-to-end upload. Live server: about 6 s per upload of a 1080p clip.
- **Next:** Phase 2 (video overlay, timeline, reference clip). Real phone videos are still untested.

## 2026-11-21: Prototype Phase 0 (inference core) done
- **Team decisions:**
  - Model: `tcn_v3`, `loso6` fold 5, 3-seed average.
  - Handshape and orientation shown as experimental; location and movement not assessable.
  - Upload only; low sign match is a warning; no error-type hints.
- **New code:**
  - Inference: `isl/model/infer.py`, plus `scripts/export_tcn_bundle.py` producing `models/tcn_v3_bundle` and the tracked copy `configs/bundles/tcn_v3_bundle.json`.
  - Feedback and configuration: `isl/feedback_policy.py`, `configs/app.json`.
  - App core: `app/` (settings, errors, validation, storage, schemas, service).
  - CLI: `scripts/analyze_video.py`.
- **Checks:**
  - The bundle's calibration, recomputed on validation, is identical to the evaluated one.
  - The app's features and model outputs equal those of training and evaluation.
  - Re-extracting a preprocessed clip reproduces the stored landmarks.
  - About 2 s per clip end to end.
- **Found:** OpenCV conversion of the original camera file differs slightly from the dataset's ffmpeg preprocessing. Non-dominant hand coverage was 0.36 vs 0.68 on one clip.
- **Next:** Phase 1 (FastAPI + page). Needs `httpx` for API tests and a port-forwarding check. Details: `docs/APP_ARCHITECTURE.md`.

## 2026-11-21 (evening): third attempt `tcn_v3` + Platt bug fix
- **Change:** signer-shift augmentation, chosen on validation (better on all 11 folds).
- **Bug found and fixed:** the Platt calibration fit diverged (slopes around 1e6; two negative slopes reversed rankings).
  - It now uses robust Platt with a positive slope required.
  - Affected v2/v3 outputs archived; both re-evaluated.
- **v3 results (`loso6`):**
  - Calibration (all targets), attribution (88%) and recall pass.
  - Precision fails for every target; false alarms fail for location.
  - Precision failures are 90–100% repeats of clip-level false alarms on a minority of signers.
  - Dominant handshape passes all gates on `merged5` only.
- **Exploratory:** 5th look at the test sessions.
- **Report:** `docs/TCN_EVALUATION_REPORT.md` §10.

## 2026-11-21 (later): second attempt `tcn_v2` without new data — still no component passes
- **Requested by the user:** fix the false alarms without team recordings.
- **Changes:**
  - Natural-variation correct samples: < 1× natural spread, per fold, training clips only.
  - 3-seed averaging.
  - Platt calibration.
- **Selection:** a validation-only rule committed in advance chose v2, with a small gain (0.966 → 0.968; better on 6 of 11 folds).
- **Disclosed problems:**
  - Job 15225 crashed in validation calibration before any test prediction.
  - Job 15237 had a threshold-search defect: probabilities saturated at exactly 1.0, causing ties. It was fixed by searching on the logit scale; v1 reports reproduced exactly. The uncorrected outputs are archived.
- **Corrected result (job 15249):**
  - ECE passes for the 3 non-dominant targets; recall up 2–11 points.
  - False alarms on real correct clips are not reduced (≈ 43% of clips get at least one flag).
  - Precision still fails.
  - **No component passes.**
- **Caveat:** the dataset test sessions have now been looked at three times. Further fixes need new real data (more signers' correct clips; T3).
- **Option if a demonstration is needed:** show the output as "experimental — not validated".

## 2026-11-21: M5 TCN trained and evaluated (test sessions used once)
- **Steps 5.1–5.5 done, each tested and committed:**
  - 5.1 fold-aware data with leakage tests
  - 5.2 model (112k parameters) with masking, padding and isolation tests
  - 5.3 training loop; checkpoint selection on validation AUROC (decided from validation data only)
  - 5.4 33 runs, verified complete
  - 5.5 test evaluation and report
- **Result: no hand × component passes the predefined gates.** Every component is "not assessable yet".
  - Main failure: false alarms on real correct clips from unseen signers. 6–14% per component; about 40% of clips get at least one false flag.
  - Precision fails mainly because of those repeated clip-level false alarms.
  - ECE fails because temperature-only calibration cannot correct the shift.
  - Ranking (AUROC 0.88–0.97) and attribution (82% on `loso6`) are reasonable.
- **Artefact controls are OK:**
  - Sign match is insensitive to synthetic perturbation (0.47).
  - Component heads respond to real sign differences (0.74).
- **Verification:**
  - Re-running 2 evaluations gave byte-identical outputs.
  - The no-test-access guard test passes.
  - The run check found no problems.
- **Deviations from the design** (all before the test evaluation):
  - selection on validation AUROC;
  - targets with < 20 clear validation errors are excluded instead of using inner-split thresholds;
  - the severity margin loss was dropped.
- **Report:** `docs/TCN_EVALUATION_REPORT.md`.
- **Recommended next (team decision):**
  - per-learner normalisation or more signer variety for the false-alarm problem;
  - Platt calibration;
  - team T3 recordings;
  - the revised movement measure.
- **Caveat:** the dataset test sessions have now been seen. Future versions evaluated on them are not fully held-out.

## 2026-11-20 (later): M5 started (TCN; M4 DTW baseline postponed by decision)
- **Design:**
  - `docs/TCN_DESIGN.md` was approved, with no learned prototypes in the network.
  - The gates were fixed in advance: false alarms on real correct clips ≤ 10%, precision ≥ 0.80, recall ≥ 0.60, attribution ≥ 80%, ECE ≤ 0.10.
  - Actual metrics, CIs and counts are always reported, pass or fail.
  - Anything that passes on synthetic data is labelled "validated on synthetic errors only" until the team recordings are evaluated.
- **Step 5.0, movement measure v2: FAILED both criteria.**
  - C1 = 0.46 (CI 0.40–0.53); C2 = 0.68 (CI 0.63–0.73).
  - Causes: the movement segment is unstable under re-timing, and duration conflicts with the time-warp positives.
  - Movement feedback is therefore **not yet validated**.
- **Open decision (waiting for the team):** what to do with movement labels during training. Until then movement is "off" (not trained, not assessed).

## 2026-11-20

### Done (branch `phase2`)
- **Git and environment**
  - A repository with a `.gitignore` covering data, weights and venvs.
  - A new environment, `~/envs/isl_dl` (CPU torch, FastAPI). `~/envs/isl_mp39` is untouched.
- **M2: features v2 and folds**
  - `isl/features_v2.py`: 93 features + 9 masks for all 190 videos, in `features_v2/`.
  - `isl/folds.py`: leave-one-session-out (`loso6`) and S1+S2-merged (`merged5`) folds, in `configs/`.
  - `docs/RECORDING_PROTOCOL.md` for the team's real recordings.
- **M3: synthetic errors for all 9 signs**
  - Code: `isl/synthesis_v2.py`, `scripts/generate_synthetic_v2.py`.
  - Output: 11,354 samples from 173 clips.
  - Coverage: both hands, direction records, a consistent depth series, raw effects, and ambiguity measured per fold.
- **Tests:** 111 pass on a compute node; 11 of them are new for M3.

### Findings that matter for evaluation
- Movement perturbation labels are mostly "ambiguous": the effect is below 2× the natural cross-session variation. On Thank you, only 6/76, 12/95 and 22/76 are clear at severities 1, 2 and 3.
- Mild location shifts are mostly ambiguous as well.
- Synthetic results for these components must not be presented as validated. Real deliberate-error recordings (T3) are required.

### Next
- **M4: Baseline A**
  - One shared alignment, with reference banks per fold for all 9 signs.
  - Per-fold calibration.
  - Evaluation on T1/T2, reported separately for clear and ambiguous labels.
- **Then:** M6–7 (TCN), M8 (feedback), M9 (API and frontend), M10 (evaluation, including team recordings).

### Open items
- **ISL-signer validation sheet:** needs a skeleton or video render of the perturbed samples. To be built with the M9 overlay code.
- **Team recordings:** following `docs/RECORDING_PROTOCOL.md`.

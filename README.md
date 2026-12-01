# ISL Component Feedback

**Component-level feedback for Indian Sign Language learners, using DTW alignment and a sign-conditioned Temporal Convolutional Network**

A learner records one isolated Indian Sign Language (ISL) sign and selects the sign they intended to perform.
The system compares the recording with reference signers and reports:

- **whether the video looks like the intended sign** (best match among the supported signs);
- **which parts of the sign look different** from the reference signers: handshape, palm orientation and hand height;
- **when in the video** the difference occurs, shown next to the time-matched moment of a reference signer.

Sign recognition alone answers *which sign is this?*. This project answers the learner's question: *what should I change?*

---

## Highlights

- **84.4% sign recognition** (146 / 173 clips, macro-F1 0.845) on recording sessions the model never saw in training.
- **On par with the ISL state of the art:** on INCLUDE's 38 Greetings test clips, our model is statistically comparable
  to OpenHands SL-GCN (McNemar p = 0.06), although OpenHands had seen these signers in training and ours had not.
- **Part-wise feedback that recognisers cannot give:** handshape and palm-orientation errors are found with recall
  0.89 and 0.86; the sign-match head reaches F1 0.90.
- **Robust to pauses:** DTW re-timing cuts wrong rejections of correct clips with an extra 1 s pause from 44.4% to 5.6%.
- **Small and fast:** 111,702 weights, trained from scratch on a CPU.
- **Traceable feedback:** every sentence comes from a fixed template and can be traced back to a score and a threshold;
  no external API or language model is used.

---

## Contents

- [What the system does](#what-the-system-does)
- [How it works](#how-it-works)
- [Hybrid DTW + TCN approach](#hybrid-dtw--tcn-approach)
- [Feedback the application gives](#feedback-the-application-gives)
- [Dataset](#dataset)
- [Evaluation methodology](#evaluation-methodology)
- [Results](#results)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Reproducing the pipeline](#reproducing-the-pipeline)
- [Running the application](#running-the-application)
- [Tests](#tests)
- [Future work](#future-work)
- [References](#references)

---

## What the system does

| | |
|---|---|
| **Input** | A short video (about 2–6 s) of one isolated sign, plus the sign the learner intended |
| **Supported signs** | 9 ISL greetings: Hello, Thank you, Good Morning, Good afternoon, Good evening, Good night, How are you, Alright, Pleased |
| **Output** | A result level, per-component feedback with the moment it refers to, a signing-pace check, and a side-by-side comparison with a reference signer, with the tracked body and hand points drawn on both videos |

---

## How it works

```
Video ─► MediaPipe pose + hand landmarks (body and both hands, every frame)
      ─► cleaning: hand assignment, short gaps (≤ 5 frames) interpolated, smoothing
      ─► 93 features per frame in shoulder-width body units  (+ 9 validity masks)
      ─► DTW re-timing onto the intended sign's template
      ─► sign-conditioned, component-factorised TCN (3-model ensemble)
      ─► Platt calibration and thresholds
      ─► feedback policy  ─► web application
```

| Step | What happens | Code |
|---|---|---|
| Video preparation | Converted to 15 fps and resized to fit inside 640×480 | `isl/video_io.py` |
| Landmarks | MediaPipe Tasks: Pose Landmarker (33 points) and Hand Landmarker (21 points per hand, up to 2 hands) | `scripts/batch_extract_landmarks.py`, `isl/extraction.py` |
| Cleaning | Hands assigned to the signer's left/right using the pose wrists; gaps of up to 5 frames interpolated; missing data kept as missing (masked), never set to 0 | `isl/cleaning.py` |
| Features | Per hand: handshape (29), location (7), movement (4), palm orientation (6), plus the distance between the hands = 93 values per frame. Positions are measured from the shoulder midpoint in units of shoulder width, which removes body size and camera distance | `isl/features.py`, `isl/features_v2.py` |
| Model | Temporal Convolutional Network (111,702 parameters) | `isl/model/tcn.py` |
| Inference | DTW re-timing → ensemble → outputs mapped back to the learner's own frames → calibration | `isl/model/infer.py` |
| Feedback | Converts model outputs and measurements into what the learner sees | `isl/feedback_policy.py`, `isl/hints.py`, `isl/hand_height.py` |

---

## Hybrid DTW + TCN approach

People sign the same sign at different speeds and with pauses. If a model compares raw timelines, a slower learner can
look "different" even when the sign is correct. We therefore **align time first and judge afterwards**.

**1. Dynamic Time Warping (DTW) re-timing** (`isl/model/retime.py`)

- Each sign has a **template**: the most typical training clip of that sign (the medoid by DTW distance).
- The learner's dominant-hand features (handshape, position and palm direction; 42 numbers per frame) are aligned to the template:

  `D[i, j] = C[i, j] + min( D[i−1, j−1], D[i−1, j], D[i, j−1] )`, with a Sakoe–Chiba band `|i/(n−1) − j/(m−1)| ≤ 0.3`

- The learner's sequence is re-sampled onto the template timeline and passed to the TCN. The TCN's per-frame outputs are
  mapped back to the learner's frames.
- The same alignment gives the **pace ratio** (learner signing time ÷ reference signing time; `isl/tempo.py`) and the
  **matched moment** shown in the side-by-side view.

**2. Sign-conditioned, component-factorised TCN** (`isl/model/tcn.py`)

```
features (T × 93) + masks          intended sign → 16-d embedding (FiLM in every block)
        │
8 streams = {dominant, non-dominant hand} × {handshape, location, movement, orientation}
        │  per-component encoder, shared by both hands
        ▼
Linear → 32 channels ─► TCN block (dilation 1) ─► (2) ─► (4)     kernel 3, ≈ 1.9 s context
        │
        ├─ per stream: frame score, attention pooling → clip score, severity, error type
        └─ all streams: masked mean → MLP → sign-match score
```

| Part | Weights |
|---|---|
| 4 encoders (one per sign part; Linear in → 32, hand-role embedding, 3 residual blocks of two Conv1d 32→32 + FiLM) | 89,600 |
| Heads (frame, clip, severity, error type) | 5,445 |
| Sign-match head (256 → 64 → 1) | 16,513 |
| Sign embedding (9 signs × 16) | 144 |
| **Total** | **111,702** |

- **FiLM conditioning:** `[γ, β] = W·e + b`, `z' = z ⊙ (1 + γ) + β`, so the same filters can respond differently for each target sign.
- **Training data:** real clips plus synthetic errors (finger bend and spread, thumb tuck, palm rotation, wrist flex,
  hand position shifts, movement amplitude and direction changes) at three severities: 11,354 training samples from
  173 clips (`isl/synthesis_v2.py`). A change counts as an error only if its measured effect is at least twice the
  natural spread between correct signers.
- **Natural-variation samples and signer-shift augmentation** teach the model what is still correct signing.
- **Loss** (`isl/model/losses.py`), each term weighted per target:
  `L = 1.0·L_clip + 0.5·L_frame + 0.25·L_severity + 0.25·L_error-type + 1.0·L_match`
  (binary cross-entropy for clip, frame and match; ordinal binary cross-entropy for severity; cross-entropy for error type).
- **Training:** AdamW (learning rate 10⁻³, weight decay 10⁻⁴), batch 64, up to 40 epochs, early stopping with patience 10
  on validation AUROC; 3 seeds per fold, averaged as an ensemble.
- **Calibration:** Platt scaling per output, `p = σ(a·z + b)`, with thresholds fitted on the validation session (`isl/model/evaluate.py`).

---

## Feedback the application gives

| Feedback | Source |
|---|---|
| **Sign recognition** ("Recognised as …") | The video is scored against each of the 9 signs; the sign with the highest sign-match score is reported |
| **Handshape** | TCN, calibrated; shows the moment and the reference signer's handshape in words |
| **Palm orientation** | TCN, calibrated |
| **Hand height** | Measured rule: flags a hand whose highest point is more than 0.10 shoulder widths above every reference recording of that sign (2.5% false flags on correct hands) |
| **"Try" tips** | Measured finger bend and spread compared with the reference signers, from a fixed list of validated hints |
| **Signing pace** | DTW pace ratio; outside 0.67–1.5× the learner is asked to sign at a usual pace |
| **Side-by-side view** | Learner and reference videos, time-matched by DTW, with the tracked landmarks drawn live on both |

Each result has one of three **levels**:

| Level | Meaning |
|---|---|
| 1 · Recognised | The intended sign is the best match and nothing is flagged |
| 2 · Recognised, with differences | A component, the hand height or the pace is flagged; tips and the matched moment are shown |
| 3 · Not this sign | Another sign matches better; the learner is guided to try again |

The interface uses encouraging wording ("Have a closer look") and keeps scores under "Technical details".
All text is produced locally from templates.

---

## Dataset

| | |
|---|---|
| Source | [INCLUDE](https://zenodo.org/records/4010759) (Sridhar et al., ACM Multimedia 2020), Greetings category; CC BY-NC-SA 4.0 |
| Signs | 9 |
| Videos | 190 (about 21 per sign); 173 pass the hand-quality check |
| Recording sessions | Six sessions (S1–S6) recovered from video metadata (`scripts/recover_sessions.py`, `reports/recording_sessions.csv`) and used for leave-one-session-out evaluation |
| Training samples | 11,354 (real clips + synthetic errors generated from them) |

The dataset, landmarks, features and trained weights are not included in this repository (size and licence); the scripts regenerate them.

---

## Evaluation methodology

- **Leave-one-session-out:** each fold uses one recording session for testing, one for validation and the rest for
  training, so every test result concerns a session the model never trained on. 11 folds in total: 6 leave-one-session-out
  (`loso6`) and 5 with sessions S1 and S2 merged (`merged5`) (`configs/folds_*.json`).
- **Test data:** real correct clips from the test session plus synthetic errors made from those clips.
- **Selection and calibration** use the validation session only.
- **Recognition baseline:** OpenHands SL-GCN (released INCLUDE checkpoint) on the 38 Greetings clips of INCLUDE's
  official test split (`scripts/baseline_b_*.py`). Our reproduction of OpenHands reaches 88.9% top-1 on the full
  INCLUDE test split.

---

## Results

### Sign recognition, 173 clips from unseen recording sessions

| Metric | Value |
|---|---|
| Accuracy | **84.4%** (146 / 173) |
| Macro-F1 (9 signs) | **0.845** |
| Best signs (F1) | Alright 1.00 · How are you 1.00 · Thank you 0.97 · Pleased 0.97 |

### Comparison with the state of the art (38 INCLUDE test clips)

| Model | Correct | Signers of these clips | Part-wise feedback |
|---|---|---|---|
| OpenHands SL-GCN | 38 / 38 | seen in its training | no |
| **Hybrid DTW–TCN (ours, in the app)** | **33 / 38** | **never seen** | **yes** |
| TCN only (ours) | 35 / 38 | never seen | yes |

McNemar test, OpenHands vs Hybrid: p = 0.06, statistically comparable. Source: `reports/baseline_b/summary.json`.

### Part-wise error detection (synthetic errors, unseen sessions)

| Output | AUROC (fold range) | Recall |
|---|---|---|
| Handshape | 0.96–0.99 | 0.89 |
| Palm orientation | 0.93–1.00 | 0.86 |
| Sign match | — | 0.86 (precision 0.94, F1 0.90) |

Source: `reports/tcn/tcn_v4_ensplatt_loso6_fold*_seedens_test.json`.

### Robustness

| Result | Value | Source |
|---|---|---|
| Correct clips wrongly rejected with 1 s of extra rest | 44.4% without DTW re-timing → **5.6%** with it | `docs/HYBRID_DTW_TCN.md` |
| Hand-height rule: correct hands flagged | **2.5%** at the 0.10 margin (364 hand recordings) | `configs/hand_height_reference.json` |

### Model versions (ablation)

| Version | Added | Validation AUROC |
|---|---|---|
| v1 | sign-conditioned component TCN | 0.966 |
| v2 | natural-variation samples, 3-seed ensemble, Platt calibration | 0.968 |
| v3 | signer-shift augmentation | 0.975 |
| **v4 (app)** | DTW re-timing | 0.974 |

---

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.9 |
| Landmarks and video | MediaPipe 0.10.21 (Pose and Hand Landmarker), OpenCV, ffmpeg |
| Numerical | NumPy, SciPy |
| Deep learning | PyTorch 2.8 (CPU) |
| Backend | FastAPI, Uvicorn, Pydantic (validated result schema) |
| Frontend | Plain HTML, CSS and JavaScript (no build step), Manrope font bundled locally |
| Compute | Trained and served on an HPC cluster with SLURM (`*.sbatch` files) |

Exact versions: `requirements-isl_dl.txt`.

---

## Repository structure

```
isl/                 core library: video I/O, landmarks, cleaning, features, DTW, synthetic errors,
                     feedback policy, validated hints, hand-height rule
isl/model/           TCN, losses, data/folds, training, evaluation and calibration, DTW re-timing, inference
app/                 FastAPI backend: analysis service, result schema, comparison data
web/                 frontend (index.html, app.js, style.css, fonts/)
scripts/             pipeline steps, training/evaluation, model export, baseline, app launch
configs/             model configs (tcn_v1..v4), folds, app policy, bundle manifests, rule references
tests/               unit and integration tests
docs/                model design, evaluation report, DTW+TCN study, 25 fps study, baseline comparison
reports/             evaluation outputs (JSON/CSV/NPZ) behind the numbers above
visualizations/      figures and the scripts that make them
```

---

## Setup

```bash
python3.9 -m venv ~/envs/isl_dl
~/envs/isl_dl/bin/pip install -r requirements-isl_dl.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

MediaPipe and OpenCV need the system library `libGL`. On our cluster this is available on the compute nodes, so
landmark extraction and the app run there (`srun -p rtx …`).

**MediaPipe models:** place `pose_landmarker_full.task` and `hand_landmarker.task` (from the MediaPipe model downloads)
in `models/`.

**Data:** download the INCLUDE Greetings videos and place them under `extracted/Greetings/<NN. Sign name>/`
(for example `extracted/Greetings/48. Hello/`).

---

## Reproducing the pipeline

Run from the repository root; `python` is the `isl_dl` environment. Each script documents its options in its header.

```bash
# 1. Inventory, recording sessions, preprocessing (15 fps), landmarks
python scripts/create_inventory.py
python scripts/recover_sessions.py
bash   scripts/batch_preprocess.sh
sbatch scripts/run_extract_all.sbatch            # MediaPipe, compute node

# 2. Features and training data
python scripts/extract_features.py --all
python scripts/extract_features_v2.py
python scripts/generate_synthetic_v2.py
python scripts/generate_natural_v2.py

# 3. Training (SLURM array: tasks 0–5 = loso6 folds, 6–10 = merged5 folds; 3 seeds each)
CONFIG=configs/tcn_v4.json sbatch scripts/train_tcn_array.sbatch

# 4. Evaluation on the test sessions (3-seed ensemble, Platt calibration)
python scripts/evaluate_tcn.py --config configs/tcn_v4.json --scheme loso6 --folds all \
       --seeds 0 1 2 --ensemble --calibration platt --tag _ensplatt --split test

# 5. Model bundle for the app, and references for the hints and the hand-height rule
python scripts/export_tcn_bundle.py --config tcn_v4 --fold 5 --name tcn_v4_bundle
python scripts/export_hint_references.py
python scripts/build_hand_height_reference.py

# 6. Recognition baseline (see docs/BASELINE_B_OPENHANDS.md for the OpenHands setup)
python scripts/baseline_b_compare_tcn.py
```

The SLURM files use our cluster's partition and QOS names and `~/envs/isl_dl`; adjust them for another cluster.

---

## Running the application

The app needs the model bundle from step 5 (`models/tcn_v4_bundle/`, listed in `configs/app.json`) and the
preprocessed reference videos.

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# on our SLURM cluster:  bash scripts/serve_app.sh 8000 4
```

Open `http://127.0.0.1:8000`, choose a sign and upload a video. Accepted formats: MP4, MOV, M4V, WEBM, AVI, MKV;
1–15 s; up to 100 MB (`configs/app.json`). For best results: landscape, head to hips in view, right hand as the main hand.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Service status and whether the model bundle loads |
| `GET /api/signs` | Supported signs, display policy, limits |
| `POST /api/analyze` | Analyse an uploaded video for a chosen sign |
| `GET /api/jobs/{job_id}/result` | Stored result of an analysis |

Command-line analysis of a single video:

```bash
python scripts/analyze_video.py --sign "Thank you" --video attempt.mp4
```

---

## Tests

```bash
python -m unittest discover -s tests
```

Tests that need the trained bundle, the dataset landmarks or MediaPipe are skipped automatically when those are not available.

---

## Future work

- Extend from the 9 Greetings signs to the wider INCLUDE vocabulary.
- Collect real learner attempts, reviewed by ISL teachers, to fine-tune the feedback on real mistakes.
- Bring location and movement feedback into the app, using more signers and per-signer calibration.
- Live feedback from a webcam, and a deployable learning application for phones.

---

## References

- A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra. *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia 2020.
- P. Selvaraj, G. NC, P. Kumar, M. Khapra. *OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages.* ACL 2022.
- P. Paudyal et al. *Learn2Sign: Explainable AI for Sign Language Learning.* IUI Workshops 2019.
- S. Bai, J. Z. Kolter, V. Koltun. *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* 2018.
- C. Lugaresi et al. *MediaPipe: A Framework for Building Perception Pipelines.* 2019.
- E. Perez et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018.
- J. Platt. *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* 1999.
- H. Sakoe, S. Chiba. *Dynamic Programming Algorithm Optimization for Spoken Word Recognition.* IEEE TASSP 1978.

*Course project. Dataset licence: CC BY-NC-SA 4.0 (INCLUDE).*

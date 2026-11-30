# ISL Sign Practice: component-wise feedback for Indian Sign Language learners

A learner uploads a video of one isolated Indian Sign Language (ISL) sign and says which sign it is meant to be.
The system answers:

1. **Which sign it looks like** (best match among 9 greeting signs), as one of three levels:
   *Recognised* · *Recognised, with differences* · *Not this sign*.
2. **Which part of the sign differs** from reference signers (handshape, palm orientation, hand height) and **at which moment**,
   with a side-by-side, time-matched view of a reference signer.

Pipeline: MediaPipe body and hand landmarks → 93 features per frame in shoulder-width body units →
**DTW re-timing onto the sign's template** → **sign-conditioned, component-factorised TCN** (one expert per sign part and hand) →
Platt calibration → feedback policy and web app.

> Course project, experimental prototype. The feedback is not validated teaching advice; see *Results*.
>
> This repository holds the **final system only** (data pipeline, TCN model, training/evaluation, app, baseline). Earlier prototypes and side experiments from development are not included; the documents in `docs/` describe them for context.

## Results (unseen recording sessions)

| Output | Result | In the app |
|---|---|---|
| 9-way recognition, 38 INCLUDE test clips | TCN v4 33/38 (87%), v3 35/38 (92%); OpenHands SL-GCN 38/38 (its signers were in training) | shown |
| Handshape / palm orientation | AUROC 0.87–0.99 on synthetic errors; 14% / 10% false flags on correct signing | shown (experimental) |
| Location | 14% false flags, precision 50% | replaced by a measured hand-height rule (2.5% false flags) |
| Movement | finds ~20% of errors | hidden |
| Speed robustness (DTW re-timing) | correct clips wrongly rejected with +1 s rest: 44% → 6% | used |

Why location and movement fail: correct signers already differ from each other by about as much as an error,
and the dataset has only six recording sessions. Full analysis: [docs/TCN_EVALUATION_REPORT.md](docs/TCN_EVALUATION_REPORT.md),
[docs/HYBRID_DTW_TCN.md](docs/HYBRID_DTW_TCN.md), [docs/FPS25_RERUN.md](docs/FPS25_RERUN.md),
baseline comparison: [docs/BASELINE_B_OPENHANDS.md](docs/BASELINE_B_OPENHANDS.md).

## Repository layout

```
isl/                 library: landmarks I/O, cleaning, features, DTW, synthesis, feedback policy, hand-height rule
isl/model/           TCN (tcn.py), losses, training, evaluation/calibration, DTW re-timing, inference
app/                 FastAPI backend (analysis service, result schema, comparison data)
web/                 plain HTML/JS/CSS frontend (no build step)
scripts/             pipeline steps, training/evaluation, SLURM job files, baselines
configs/             model configs (tcn_v1..v4), folds, app policy, bundle manifests, rule references
tests/               unittest suite (python -m unittest discover -s tests)
docs/                model design, evaluation reports, DTW+TCN study, baseline comparison, presentation content
reports/             inputs the pipeline needs (recording sessions, validated hint list) and key results
                     (tcn/: tcn_v4 test results, baseline_b/: OpenHands vs TCN)
```

Data, landmarks, features, trained weights and app jobs are **not** in the repository (see `.gitignore`); the scripts regenerate them.

## Setup

Python 3.9. The main environment (`isl_dl`) is pinned in `requirements-isl_dl.txt`:

```bash
python3.9 -m venv ~/envs/isl_dl
~/envs/isl_dl/bin/pip install -r requirements-isl_dl.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

MediaPipe and OpenCV need `libGL`; on our cluster they run only on compute nodes (`srun -p rtx …`).

## Data

We use the **Greetings** category of [INCLUDE](https://zenodo.org/records/4010759) (Sridhar et al., ACM MM 2020; CC BY-NC-SA 4.0):
9 signs, 190 videos. Download it and place the `.MOV` files under `extracted/Greetings/<NN. Sign name>/`.
Signer IDs are not provided; recording sessions are recovered from video metadata (`scripts/recover_sessions.py`,
result in `reports/recording_sessions.csv`) and used for leave-one-session-out splits.

## Reproducing

Run from the repository root (`<python>` = the `isl_dl` environment):

```bash
# 1. inventory, sessions, preprocessing (15 fps, 640 px), landmarks (compute node)
<python> scripts/create_inventory.py
<python> scripts/recover_sessions.py
bash scripts/batch_preprocess.sh
sbatch scripts/run_extract_all.sbatch

# 2. features and training data
<python> scripts/extract_features.py --all
<python> scripts/extract_features_v2.py
<python> scripts/generate_synthetic_v2.py
<python> scripts/generate_natural_v2.py

# 3. train and evaluate (11 folds x 3 seeds; SLURM array)
CONFIG=configs/tcn_v4.json sbatch scripts/train_tcn_array.sbatch    # tasks 0-5 loso6, 6-10 merged5
<python> scripts/evaluate_tcn.py --config configs/tcn_v4.json --scheme loso6 --folds all --seeds 0 1 2 \
         --ensemble --calibration platt --tag _ensplatt --split test

# 4. app bundle and rule references
<python> scripts/export_tcn_bundle.py --config tcn_v4 --fold 5 --name tcn_v4_bundle
<python> scripts/export_hint_references.py
<python> scripts/build_hand_height_reference.py

# 5. baseline (OpenHands SL-GCN, released INCLUDE checkpoint)
<python> scripts/baseline_b_compare_tcn.py   # see docs/BASELINE_B_OPENHANDS.md for the OpenHands side
```

Check each script's header for its exact options. The SLURM files use our cluster's partition/QOS names and `~/envs/isl_dl`; adjust them for yours.

## Running the app

```bash
<python> -m uvicorn app.main:app --host 0.0.0.0 --port 8000    # on a machine with MediaPipe + libGL
```

Open `http://127.0.0.1:8000`, pick a sign, upload a 2–6 s video (landscape, head to hips in view, right hand as the main hand).
Command-line analysis of one video: `<python> scripts/analyze_video.py --sign "Thank you" --video attempt.mp4`.

## Tests

```bash
<python> -m unittest discover -s tests
```

Tests that need the trained bundle or dataset landmarks are skipped when those files are absent.

## Acknowledgements and references

- INCLUDE dataset: A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra. *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia 2020.
- OpenHands: P. Selvaraj, G. NC, P. Kumar, M. Khapra. *OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages.* ACL 2022.
- Learn2Sign: P. Paudyal et al. *Learn2Sign: Explainable AI for Sign Language Learning.* IUI Workshops 2019.
- MediaPipe Holistic (Google) for landmarks.

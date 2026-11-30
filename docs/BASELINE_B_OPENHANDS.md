# Baseline B: OpenHands SL-GCN vs our TCN (sign recognition), 2026-11-27

**Scope.** OpenHands is a sign *recogniser* (263 INCLUDE classes). It cannot assess handshape, location, movement or orientation. This comparison therefore covers only **"which of the 9 Greetings signs is this?"**. For our TCN, that question is answered by the sign-match check. The component feedback has no external baseline here.

## What was run

| | OpenHands SL-GCN | Our TCN |
|---|---|---|
| Model | Released INCLUDE checkpoint (`include_slgcn.zip`, epoch 113), loaded strictly into OpenHands' own `DecoupledGCN` + `FC` code. No retraining. | tcn_v3 (reported model) and tcn_v4 (app model), 3-seed ensembles. No retraining. |
| Input | OpenHands' released INCLUDE pose files (MediaPipe Holistic, Zenodo 6674324), with the config's test transforms (27 points, shoulder centre/scale) | Our landmarks / features v2 (15 fps) |
| Recognition | argmax over 263 classes, and over the 9 Greetings classes | Each clip is presented as each of the 9 signs; prediction = argmax of the sign-match logit |
| Clips | Our Greetings clips in INCLUDE's official **test** split (41), 38 of them usable in our pipeline | The same 38. Each is scored by the `loso6` fold whose **test** session contains it |

**Scripts:**
- `scripts/baseline_b_openhands.py` (separate venv `downloads/openhands/venv`: torch 2.2 CPU, omegaconf, pandas; no PyTorch Lightning);
- `scripts/baseline_b_compare_tcn.py` (`isl_dl`);
- `scripts/baseline_b_report.py`.

**Results:** `reports/baseline_b/{openhands_slgcn,tcn_recognition,summary}.json`.

## Reproduction check (OpenHands on the full official test split)

| | top-1 | top-5 |
|---|---|---|
| This loading code, 816 of 817 clips (1 pose file missing) | **0.889** | 0.980 |
| Accuracy recorded in the checkpoint (EarlyStopping `best_score`) | 0.942 | – |

**Coordinate scaling.** The released pose files hold pixel coordinates.
- The checkpoint reproduces its accuracy only when x is divided by `vid_shape[0]` and y by `vid_shape[1]`.
- On a random 250-clip sample of the test split, the three candidate scalings gave:

| Scaling | top-1 |
|---|---|
| Pixels, unscaled | 0.464 |
| x / width, y / height | 0.068 |
| x / `vid_shape[0]`, y / `vid_shape[1]` | 0.896 |

- This was a choice among three discrete conventions, made to reproduce the published model, not tuning.

**The remaining ~5-point gap is unexplained.** Possible causes: the saved checkpoint (epoch 113) need not be the epoch with the best score, or the training poses differ slightly from the released files.

## Result on the same 38 clips

| Model | Correct | Accuracy [95% Wilson CI] |
|---|---|---|
| OpenHands SL-GCN, 9-way | 38/38 | 1.000 [0.908–1.000] |
| OpenHands SL-GCN, 263-way | 35/38 | 0.921 [0.792–0.973] |
| **TCN v3, 9-way** | 35/38 | 0.921 [0.792–0.973] |
| TCN v4, 9-way | 33/38 | 0.868 [0.727–0.942] |

**Exact McNemar tests, OpenHands 9-way vs the TCN:**
- vs v3: 3 vs 0 discordant clips, p = 0.25;
- vs v4: 5 vs 0, p = 0.0625.

With 38 clips, neither difference is statistically significant.

**TCN errors:**
- Good evening → How are you (v3) / Good Morning (v4);
- Good night → Good afternoon (both);
- Alright → Thank you (v3);
- v4 confuses Good Morning ↔ Good afternoon twice, and Hello → Good afternoon once.

## Why this comparison favours OpenHands

1. **Seen signers.** INCLUDE splits per *video*: every session S1–S6 of the test clips also has clips in OpenHands' training set, so OpenHands has seen these signers. Each TCN fold has never seen the test clip's session (signer-independent).
2. **Checkpoint selection.** OpenHands chose its checkpoint on `val_acc` computed on the official test split (config `valid_pipeline` = `test_include.csv`).
3. **Input quality.** OpenHands uses 25 fps, full-resolution Holistic poses; our pipeline uses 15 fps, 640×360.
4. **Training objective.** OpenHands is trained for recognition. For our TCN, recognition is a by-product of the sign-match check; its main job is component feedback.

## Conclusion

- On 9-way recognition of these clips, OpenHands SL-GCN is at least as accurate as our TCN: 100% vs 92% (v3) and 87% (v4).
- The difference is not statistically significant with n = 38, and OpenHands has the advantages listed above (seen signers in particular).
- OpenHands **cannot** give component-level feedback, which is the purpose of our system. For recognition alone, a pretrained pose recogniser is a strong reference, and our sign-match check is in the same range.

**A stricter, signer-independent comparison** would retrain SL-GCN on our `loso6` folds. That has not been done; it would need OpenHands' training stack or a reimplementation.

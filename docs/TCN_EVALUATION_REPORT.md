# TCN feedback model: final evaluation (M5, `tcn_v1`)

Evaluation run: 2026-11-21, branch `phase2`; all models trained at commit `e6b2489`. The design and the gates are in `docs/TCN_DESIGN.md`.

## 1. Summary

> **Latest (§10):** `tcn_v3` (signer-shift augmentation) with corrected Platt calibration: calibration, attribution and recall pass. On the primary `loso6` scheme, precision fails for every target and false alarms fail for location, so no component passes there. Dominant handshape passes every gate only on the secondary `merged5` scheme. These results are exploratory (5th look at the test sessions).
>
> **Earlier update (§9):** a second attempt (`tcn_v2`: natural-variation correct samples, 3-seed averaging, Platt calibration) improved calibration and recall but **not** false alarms on new signers. Still no component passes. v2 results are a second look at the test sessions and are not held-out.

- **No hand × component passes all predefined gates.** No feedback from this model may be shown to learners yet, not even as "validated on synthetic errors only".
- **The model separates correct from perturbed signing well in ranking terms.** On unseen sessions, AUROC is 0.88–0.97 per hand × component, and 0.96–0.98 for sign match.
- **The main failure is false alarms on real correct signing by unseen signers.**
  - Per component, 6–14% of real correct test clips are flagged (gate ≤ 10%).
  - **About 40% of real correct clips get at least one false error flag.**
  - The false alarms are concentrated in particular test sessions, i.e. particular signers.
- **The precision failure is the same problem.** 84–100% of the synthetic false positives come from source clips whose real, correct version is already falsely flagged. The same clip-level false alarm is repeated across that clip's 58–82 synthetic copies.
- **Calibration (ECE) fails everywhere.** Temperature scaling alone cannot correct the logit shift on unseen sessions; it compresses probabilities towards 0.5. Calibration does not change which items are flagged, so only G4 depends on it.
- **Attribution** to the correct component and hand passes on `loso6` (82%) but not on `merged5` (77%).
- **Artefact controls look good:**
  - Sign match does not react to the presence of synthetic perturbation (AUROC 0.46–0.48; 0.5 = no reaction).
  - Component heads respond to real differences between signs (AUROC 0.74–0.77).
- **Movement is not assessed**, because its effect measure failed its predefined check (step 5.0).
- **No real learner errors (T3) exist yet.** Every error-detection number here comes from synthetic perturbations.

## 2. What was evaluated

| Item | Value |
|---|---|
| Model | Sign-conditioned component-factorised TCN, 112k parameters (`isl/model/tcn.py`), config `configs/tcn_v1.json` |
| Folds | `loso6`: 6 folds, test = one session (primary). `merged5`: S1+S2 merged, 5 folds (sensitivity check). |
| Seeds | 3 per fold. 33 runs, all complete (`reports/tcn/tcn_v1_run_check.json`). |
| Selection and calibration | Checkpoint = best mean validation AUROC. Temperature and thresholds fitted on the fold's **validation** session only. |
| Test data | The fold's held-out session: real correct clips and synthetic samples made from them |
| Assessed targets | Dominant and non-dominant hand × {handshape, location, orientation} |
| Not assessed | Dominant movement (measure failed step 5.0); non-dominant movement (no data) |

### Kinds of test data
| Kind | Source | Count (`loso6`, per seed) | Used for |
|---|---|---|---|
| **Real correct clips** (T1) | INCLUDE recordings of the test session, untouched | 173 (146 for non-dominant targets; see 6.3) | G1 false alarms, sign-match rejection |
| **Real clips of another sign** (T1b) | The same 173 real clips, each presented as each of the other 8 signs | 1,384 presentations | Sign-match acceptance, 9×9 confusion, component artefact control |
| **Synthetic errors** (T2) | Perturbations of test-session clips; split into clear and ambiguous | See the n columns | G2 precision/recall, G3 attribution, G4 ECE, AUROC, localisation, severity, error type |
| **Real learner errors** (T3) | Team recordings | **0 (not recorded yet)** | Not available |

## 3. Results on REAL correct clips (T1)

These are the most direct real-world numbers available: how often a correct, unseen signer is told something is wrong. Values are the mean over 3 seeds, with [95% CI] from a bootstrap over clips. A component passes G1 only if every seed is at most 10%.

| hand.component | `loso6` false alarms | per seed | `merged5` false alarms | G1 (≤ 10%) |
|---|---|---|---|---|
| dominant handshape | 10.0% [6.7–13.9] | 7.5 / 9.2 / 13.3 | 6.0% [3.5–8.9] | fail on `loso6` (one seed above 10%); pass on `merged5` |
| dominant location | 10.4% [6.7–14.3] | 14.5 / 11.0 / 5.8 | 8.9% [5.6–12.5] | fail |
| dominant orientation | 14.3% [10.2–19.1] | 17.9 / 10.4 / 14.5 | 11.6% [7.9–16.0] | fail |
| non-dominant handshape | 6.4% [3.9–9.1] | 5.5 / 3.4 / 10.3 | 6.6% [4.3–9.4] | fail (one seed above 10%) |
| non-dominant location | 6.2% [3.4–8.9] | 5.5 / 4.8 / 8.2 | 8.7% [5.3–12.3] | pass on `loso6`, fail on `merged5` |
| non-dominant orientation | 6.6% [3.4–9.8] | 6.2 / 8.2 / 5.5 | 6.6% [3.9–9.4] | pass on `loso6`, fail on `merged5` |
| **any component flagged** | **39.7%** (n = 173) | 41.0 / 37.6 / 40.5 | **38.5%** | (not a gate) |

False alarms depend strongly on the test session (`loso6`, 3 seeds pooled; flagged / clip-presentations):

| target | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|---|
| dominant handshape | 4/108 | 22/111 | 23/102 | 1/81 | 0/81 | 2/36 |
| dominant location | 0/108 | 7/111 | 23/102 | 16/81 | 5/81 | 3/36 |
| dominant orientation | 0/108 | **40/111** | 0/102 | 22/81 | 7/81 | 5/36 |
| non-dominant orientation | 3/108 | 0/111 | 8/102 | 1/81 | n/a | **17/36** |

Validation thresholds were set for ≤ 5% false alarms on the validation session. On new sessions, false alarms were 6–14%. **Thresholds do not transfer reliably from one signer to another.**

## 4. Results on SYNTHETIC errors (T2)

`loso6`; mean over seeds [95% CI over source clips]. "Clear" = effect ≥ 2× natural variation (trained and scored); "ambiguous" = below that (not trained; flag rate reported only).

| hand.component | AUROC | precision (≥ 0.80) | recall, severity ≥ 2 (≥ 0.60) | recall, all | ECE (≤ 0.10) | clear / severity ≥ 2 / ambiguous | ambiguous flagged |
|---|---|---|---|---|---|---|---|
| dominant handshape | 0.946 | 75.4% [68.6–81.8] | 87.4% [85.7–89.0] | 82.3% | 0.212 | 3025 / 2319 / 217 | 28.6% |
| dominant location | 0.880 | 56.6% [49.5–63.6] | 61.4% [56.1–66.4] | 58.0% | 0.189 | 2049 / 1804 / 633 | 39.9% |
| dominant orientation | 0.930 | 52.1% [44.6–60.4] | 85.4% [82.5–88.1] | 81.8% | 0.246 | 1663 / 1451 / 486 | 47.9% |
| non-dominant handshape | 0.970 | 42.0% [29.4–53.4] | 84.2% [80.5–87.9] | 84.2% | 0.153 | 444 / 444 / 16 | 27.1% |
| non-dominant location | 0.936 | 28.5% [20.5–39.6] | 75.7% [71.2–80.1] | 75.7% | 0.123 | 323 / 323 / 45 | 69.6% |
| non-dominant orientation | 0.958 | 24.3% [16.6–36.3] | 75.8% [70.6–81.1] | 75.8% | 0.111 | 269 / 269 / 7 | 71.4% |

**G3 attribution:** among single clear errors that got at least one flag, the share whose highest-probability flag is the true hand and component.

| scheme | result | per seed | n | gate (≥ 80%) |
|---|---|---|---|---|
| `loso6` | **82.3%** | 83.3 / 81.7 / 81.9 | ≈ 5,000 | pass |
| `merged5` | **77.3%** | 80.6 / 76.6 / 74.8 | | fail |

- **Strict variant:** the share with no *other* flag at the same time is only 58% (`loso6`) and 55% (`merged5`).
- **Other results** (`loso6`, mean over 18 runs):

  | Measure | handshape | location | orientation |
  |---|---|---|---|
  | Peak-frame localisation inside the changed frames | 99% | 100% | 99% |
  | Error-type accuracy | 87–96% across all hands and components | | |
  | Severity Spearman, dominant hand | 0.71 | 0.58 | 0.50 |
  | Severity Spearman, non-dominant hand | 0.30–0.51, unstable | | |

- **Complete `merged5` table:** `reports/tcn/tcn_v1_merged5_report.md`.
  - The pattern is the same.
  - Dominant handshape recall drops to 78.7%.
  - Non-dominant orientation recall drops to 55.5%.
  - For `merged5` non-dominant handshape and orientation, the mean-over-seeds precision falls outside the pooled CI. One seed flagged 3–7 times more items than the others (e.g. orientation precision of 0.99 / 0.11 / 0.12 by seed). The thresholds are unstable across seeds for those targets.

## 5. Sign match (real clips only, `loso6`)

| measure | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| AUROC (own sign vs other sign) | 0.960 | 0.979 | 0.969 |
| Real correct clips rejected as "not this sign" (target ≤ 5% on validation) | 17.9% | 11.0% | 19.1% |
| Real clips of another sign accepted | 8.1% | 5.8% | 3.5% |
| Artefact control, own-sign class: perturbed vs unperturbed (0.5 = ideal) | 0.474 | 0.466 | 0.476 |
| Artefact control, other-sign class (0.5 = ideal) | 0.479 | 0.475 | 0.484 |
| Component heads, real other-sign clips: AUROC "components that really differ" vs "same" (7,656 pairs) | 0.744 | 0.752 | 0.739 |

- **9×9 sign identification:** the argmax over the 9 presented signs is correct for 81% of real test clips (mean over 18 runs; range 50–100%).
- **Interpretation:**
  - Sign match uses the sign, not perturbation artefacts.
  - Component heads partly compare against the target sign; the 0.74 is well above 0.5 but far from perfect.
  - Rejecting 11–19% of correct real clips is too many to gate feedback on.

## 6. Gates and verdict

| hand.component | G1 | G2 precision | G2 recall | G4 ECE | `loso6` | `merged5` |
|---|---|---|---|---|---|---|
| dominant handshape | fail | fail | pass | fail | **fail** | **fail** |
| dominant location | fail | fail | fail (one seed < 60%) | fail | **fail** | **fail** |
| dominant orientation | fail | fail | pass | fail | **fail** | **fail** |
| non-dominant handshape | fail | fail | pass | fail | **fail** | **fail** |
| non-dominant location | pass | fail | pass | fail | **fail** | **fail** |
| non-dominant orientation | pass | fail | pass | fail | **fail** | **fail** |
| dominant movement | — | — | — | — | not assessed | not assessed |
| non-dominant movement | — | — | — | — | not assessed | not assessed |
| G3 attribution (system) | | | | | pass (82%) | fail (77%) |

The per-gate columns are for `loso6`. On `merged5`, G2 recall fails for dominant handshape, dominant location and non-dominant orientation (§4). Every gate requires all 3 seeds to pass, so a mean above the threshold can still fail.

**Verdict:** no component may show feedback. In the dashboard, every component is **"not assessable yet"**.

### 6.1 Likely causes (diagnosis only; nothing was changed)
1. **Signer shift.**
   - Each fold trains on about 100 clips from 4 sessions.
   - Natural handshape, orientation and placement of an unseen signer are partly read as errors. The false alarms cluster by session; e.g. dominant orientation is flagged on 36% of S2 clip-presentations but 0% of S1 and S3.
   - Validation-set thresholds then transfer poorly to a different signer.
2. **Precision is dominated by the repeated clip-level false alarms**, as shown above (84–100% of synthetic false positives).
   - The gate is applied as defined, but on this synthetic test set it measures mostly the same failure as G1.
   - The low precision for non-dominant targets also reflects low prevalence: few clear errors, many negatives.
3. **Calibration.**
   - Temperature-only scaling can stretch or compress logits, not shift them. On new sessions the logits are shifted, and the fitted temperatures were 2.5–8 (one at the grid limit).
   - A scale + bias calibration (Platt) would be the standard next step. It would only change ECE, not the flags.
4. **Small validation sets for the non-dominant hand.**
   - In the `loso6` fold where S6 is validation, the non-dominant targets had fewer than 20 clear validation errors. They were left uncalibrated, so no non-dominant results exist for test session S5.
   - Thresholds for the non-dominant hand are unstable across seeds, especially in `merged5`.
5. **The model is learning from synthetic perturbations of ~100 clips.** It can detect *perturbations* (high AUROC) but has seen too little natural variation to know where "correct" ends for a new signer.

### 6.2 What these results do NOT show
- Anything about real learner errors (T3 = 0 recordings).
- Movement feedback (not assessed).
- Native-signer judgement of whether the synthetic perturbations are realistic.

### 6.3 Deviations from the design, all decided before the test evaluation
| Deviation | Reason |
|---|---|
| Checkpoints selected on mean validation AUROC instead of validation loss | Validation loss rose from overconfidence while AUROC kept improving (fold 0, validation S2 only) |
| A target with fewer than 20 clear validation errors is excluded from that fold's test metrics, instead of using an inner-split threshold | Simpler and conservative. It affected the non-dominant targets in 3 runs (`loso6` fold 4); hence n = 146 instead of 173 for those targets. |
| "Severity-aware margin" loss dropped | It belonged to the dropped prototypes |
| Movement not trained or assessed | Step 5.0 measure failed its predefined check |

## 7. Integrity and reproducibility checks
- **Test data were used once.**
  - The test evaluation was submitted after all 33 runs were complete and verified (Slurm job 15196, 2026-11-21 01:03).
  - Before that, the pipeline was smoke-tested with the *validation* set standing in for the test set, writing outside the repository.
  - The only other use of the test files was a byte-for-byte re-run of 2 evaluations to check reproducibility.
  - After the test results, only descriptive diagnostics were computed (§3 and §6.1). No threshold, checkpoint, calibration or configuration was changed.
- **Leakage tests:**
  - `tests/test_model_train.py` trains and calibrates with a test split that raises an error if any item is read. It passes.
  - `tests/test_model_data.py` checks session-disjoint splits, a training-only scaler, and that the stored spreads are recomputable from training clips only.
- **Reproducibility:**
  - Re-running the test evaluation for 2 runs gave byte-identical outputs.
  - `merged5` folds 1–3 have the same splits as `loso6` folds 2–4, and their training reproduced the same validation AUROC to 4 decimals.
  - A diagnostic rerun of fold 0 reproduced the first 12 epochs exactly.
- **Files:**

  | What | Where |
  |---|---|
  | Run check | `reports/tcn/tcn_v1_run_check.json` |
  | Per-run results | `reports/tcn/tcn_v1_<scheme>_fold<k>_seed<s>_test.json` |
  | Per-item outputs | `..._items.npz` |
  | Pooled reports | `reports/tcn/tcn_v1_<scheme>_report.{json,md}` |
  | Training logs | `reports/tcn/slurm_train_15180_*.out` |
  | Evaluation logs | `reports/tcn/slurm_eval_15196_*.out` |
  | Descriptive diagnostics (§3, §6.1) | `scripts/diagnose_tcn_results.py` → `reports/tcn/tcn_v1_diagnostics.txt` |

- **To reproduce:**

  ```
  sbatch scripts/train_tcn_array.sbatch
  python scripts/check_tcn_runs.py
  sbatch scripts/evaluate_tcn_array.sbatch
  python scripts/report_tcn.py --scheme loso6
  python scripts/report_tcn.py --scheme merged5
  ```

## 8. Recommendations (not started; for the team to decide)
1. **Reduce false alarms on new signers first.** This is the main obstacle. Options, to be compared on validation sessions only:
   - **Per-learner reference:** the learner records one correct "neutral" clip, and features are normalised to that person. This is the most direct fix for signer shift.
   - **More signer variety in training:** additional *correct* recordings by team members. These must be kept separate from the T3 test recordings.
   - The explicit **reference-template comparison** ablation from the design (§3).
   - **Thresholds tuned for clip-level false alarms** across several validation sessions (nested), instead of one session.
2. **Replace temperature scaling with Platt scaling** (scale + bias) on validation. This only affects G4.
3. **Record the team's real error clips (T3).** They are now the only data not yet seen in any way and the only way to validate real-world feedback.
4. **Movement:** the revised measure (whole active range, no duration), developed on S1–S3 and confirmed on S4–S6, as proposed after step 5.0.
5. **Test-set reuse caveat:**
   - The `loso6`/`merged5` test sessions have now been looked at.
   - Any `tcn_v2` evaluated on them is no longer a fully held-out result and must be reported as such.
   - T3 should serve as the confirmatory test.

---

## 9. Second attempt: `tcn_v2` (2026-11-21), also fails the gates

### 9.1 Why, and what changed
No team recordings were available, so a fix was attempted with existing data only. Three changes target the diagnosed cause (too little *correct* variety, plus calibration):

| Change | What it is |
|---|---|
| Natural-variation correct samples | Up to 10 per clip of small hand-position, finger-bend/spread and palm-rotation changes (`isl/synthesis_v2.py: natural_variant_list`, `scripts/generate_natural_v2.py`). Kept only if the measured effect is **< 1× natural spread** for that fold, using training clips only. Labelled correct; used in training only. 672–1,120 accepted per fold. The 1–2× zone stays unlabelled. |
| 3-seed averaging | One model per fold that averages the 3 seed models' logits. This removes the seed-to-seed threshold instability. |
| Platt calibration | Scale + bias, fitted on the validation session. It can shift logits, which temperature scaling cannot. |

### 9.2 Selection on validation only
The rule was committed before any `tcn_v2` result existed (`scripts/compare_val_tcn.py`). On validation:
- mean real-correct-vs-error AUROC rose from 0.9660 (v1) to 0.9684 (v2);
- mean validation AUROC rose from 0.9673 to 0.9691.

So **v2 was chosen**. The gain was small: v2 was better on only 6 of 11 folds (`reports/tcn/val_comparison.json`).

### 9.3 Disclosure: extra looks at the test sessions
1. **The test sessions had already been seen** in the v1 evaluation. Everything in this section is a **second look**, not a held-out result, and is optimistic.
2. **The first v2 test job (15237) produced numbers with a threshold-search defect.**
   - After Platt scaling, many calibrated probabilities rounded to exactly 1.0, so correct and wrong items tied.
   - In 18 of 36 fold × target cases no threshold was possible, and recall collapsed (e.g. dominant handshape 19%).
   - It is a numerical artefact that validation alone would have shown.
   - **Fix:** thresholds are now searched on the calibrated logit scale. Re-evaluating all 33 v1 runs with the corrected code reproduced the v1 reports exactly.
   - **Records:** the uncorrected outputs are kept in `reports/tcn/v2_uncorrected_15237/`. An earlier job (15225) crashed in validation calibration before any test prediction (`reports/tcn/failed_15225/`).
3. **The corrected v2 evaluation (job 15249) is the result below.** No model, threshold rule, gate or configuration was changed after seeing any v2 test number.

### 9.4 Results (`loso6`, 3-seed average; complete tables in `reports/tcn/tcn_v2_ensplatt_{loso6,merged5}_report.md`)

| hand.component | false alarms on real correct (v1 → v2) | precision | recall, severity ≥ 2 | ECE | AUROC | gates failed (v2) |
|---|---|---|---|---|---|---|
| dominant handshape | 10.0% → **13.3%** | 0.75 → 0.70 | 0.87 → **0.93** | 0.21 → **0.12** | 0.95 → 0.95 | G1, precision, G4 |
| dominant location | 10.4% → 9.8% | 0.57 → 0.60 | 0.61 → 0.68 | 0.19 → 0.20 | 0.88 → 0.84 | precision, G4 |
| dominant orientation | 14.3% → 13.9% | 0.52 → 0.53 | 0.85 → 0.91 | 0.25 → 0.13 | 0.93 → 0.93 | G1, precision, G4 |
| non-dominant handshape | 6.4% → 6.2% | 0.42 → 0.42 | 0.84 → 0.95 | 0.15 → **0.06** | 0.97 → 0.96 | **precision only** |
| non-dominant location | 6.2% → 8.2% | 0.29 → 0.25 | 0.76 → 0.78 | 0.12 → **0.08** | 0.94 → 0.89 | precision only |
| non-dominant orientation | 6.6% → 8.9% | 0.24 → 0.21 | 0.76 → 0.86 | 0.11 → **0.10** | 0.96 → 0.92 | precision only |

Other results:

| Measure | `loso6` | `merged5` |
|---|---|---|
| Attribution | 80.6% (pass) | 79.1% (fail) |
| **Real correct clips with at least one false flag** | **43.4%** (v1: 39.7%) | 40.5% |
| Sign-match AUROC | 0.956 | 0.918 |
| Real correct clips rejected by sign match | 16.8% | 16.2% |
| Artefact controls | 0.48 / 0.49 (still near 0.5) | |

### 9.5 Conclusion of the second attempt
- **Better:**
  - Calibration: ECE passes for all three non-dominant targets.
  - Recall rose by 2–11 points.
  - Threshold instability across seeds is gone.
- **Not better:** false alarms on real correct clips by unseen signers, the main problem. Per component they stayed at 6–14%, and the share of correct clips with at least one false flag stayed around 40%.
- **What this means:**
  - Adding small synthetic variation around the same ~100 training clips does not substitute for real signer variety.
  - **No component passes all gates. All remain "not assessable yet".**
- **Precision** (fails everywhere) is still dominated by repeated clip-level false alarms on these synthetic test sets (§6.1).

### 9.6 Why I stopped here
Every further change judged on these test sessions would make the numbers less trustworthy. They have now been looked at three times, counting the uncorrected run.

What remains is not a modelling trick but **data**:
- real correct clips from more people, which are needed to learn signer variation;
- real error clips for a clean test.

If the project needs a demonstration before that, the honest option is to show the model's output marked **"experimental — not validated; may flag correct signing"**. It must not be presented as reliable feedback.

---

## 10. Third attempt `tcn_v3`, and a calibration bug that affected §9 (2026-11-21)

### 10.1 What changed
**Signer-shift augmentation.**
- For each fold, the per-session averages of each (normalised) feature are compared across the **training** sessions. This gives a person-level shift size: 0.2–0.5 SD for handshape, location and orientation.
- During training, with probability 0.8, each sample gets one random offset of that size, constant over the whole clip.
- Velocity features are not shifted.
- Implemented in `isl/model/data.py`: `signer_shift_scale` and `augment`.

Everything else is as in v2.

### 10.2 Selection (validation only; rule committed before training, `1d0ab7b`)
v3 beat v2 on **all 11 folds** (`reports/tcn/val_comparison_tcn_v2_vs_tcn_v3.json`):
- real-correct-vs-error AUROC: 0.9684 → **0.9754**;
- validation AUROC: 0.9691 → 0.9729.

### 10.3 Bug found: Platt calibration diverged
- **What happened:** the first v3 test run (job 15308) showed dominant-location AUROC 0.65 and dominant-orientation AUROC 0.72, far below validation.
- **Cause:** a per-fold check showed that the plain-Newton Platt fit had diverged on nearly separable validation data.
  - The slopes reached 10⁶–10⁷.
  - Two were **negative**, which reversed the ranking: v3 fold 0 dominant location (test AUROC 0.03) and fold 2 dominant orientation (0.004).
  - The same divergence caused the earlier p = 1.0 ties in §9.3.
- **Fix:** standard robust Platt.
  - Smoothed targets (Platt 1999) and standardised inputs.
  - Line search.
  - A positive slope is required; otherwise it falls back to temperature scaling.
  - New tests cover separable data and refuse to reverse the ranking.
- **Validation-only refit:** all slopes 0.17–1.9, no fallback.
- **Records:** affected outputs are archived in `reports/tcn/platt_bug_archive/`.
- **Re-run:** v2 and v3 were evaluated again (jobs 15320, 15331).
  - Flags are unchanged wherever the old slope was positive. Only ECE and the reversed cases change.
  - **The §9 table's ECE and AUROC columns are superseded by §10.4.**
  - v1 used temperature scaling and is unaffected.
- **Disclosure:** this is the **5th look** at the test sessions. These results are exploratory, not held-out.

### 10.4 Results with corrected calibration (3-seed average, Platt)

| hand.component | `loso6` false alarms (real correct) | `loso6` precision | `loso6` recall, severity ≥ 2 | `loso6` ECE | `loso6` gates | `merged5` gates |
|---|---|---|---|---|---|---|
| dominant handshape | 9.8% | 0.74 | 0.89 | 0.06 | fail: precision only | **PASS** (6.9% / 0.80 / 0.87 / 0.04) |
| dominant location | **17.3%** | 0.50 | 0.79 | 0.07 | fail: G1, precision | fail: G1, precision |
| dominant orientation | 9.2% | 0.63 | 0.89 | 0.04 | fail: precision only | fail: G1 (10.4%), precision |
| non-dominant handshape | 6.8% | 0.39 | 0.96 | 0.03 | fail: precision only | fail: precision |
| non-dominant location | 11.0% | 0.20 | 0.81 | 0.08 | fail: G1, precision | fail: precision |
| non-dominant orientation | 5.5% | 0.32 | 0.88 | 0.03 | fail: precision only | fail: precision |

Other results:

| Measure | `loso6` | `merged5` |
|---|---|---|
| Attribution | **87.8%** (pass) | 86.7% (pass) |
| Real correct clips with ≥ 1 false flag | 38.7% | 37.0% |
| Sign-match AUROC | 0.991 | 0.975 |
| Real correct rejected by sign match | 12.7% | 12.7% |
| Component T1b artefact control | 0.79 | 0.81 |

With corrected calibration, v2 (`loso6`) scores ECE 0.02–0.09, attribution 84.3%, and still about 43% of correct clips get at least one false flag. Tables: `reports/tcn/tcn_v{2,3}_ensplatt_{loso6,merged5}_report.md`.

### 10.5 What blocks the remaining gates
- **Precision** fails for every target on `loso6`.
  - In v3, **90–100% of the precision false positives come from the 5–17% of clips whose real, correct version is already falsely flagged.**
  - On clips whose correct version is *not* flagged, precision is 0.89–1.00.
  - So precision fails for the same reason as G1: a minority of unseen signers whose normal signing is read as an error, repeated across each clip's 58–82 synthetic copies.
  - The gate is kept as defined; this is a diagnosis, not a reason to pass anything.
- **Location** (both hands) still has too many false alarms. Hand placement varies the most between signers.

### 10.6 Status after three attempts
- **Calibration (G4):** passes for all six targets.
- **Attribution (G3):** passes (88%).
- **Recall:** passes everywhere.
- **Remaining failures:**
  - precision (all targets on `loso6`);
  - false alarms for location;
  - about 38% of correct clips still get at least one false flag.
- **Under the predefined rules (primary scheme `loso6`), no component passes.**
  - Dominant handshape passes only on the secondary scheme `merged5`.
  - Even that would carry two labels: **"validated on synthetic errors only"**, and **exploratory**, since the test sessions were looked at five times.
- **What would most likely move the remaining gates:** real correct clips from more signers.

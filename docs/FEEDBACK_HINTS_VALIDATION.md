# Measured directional hints: validation (Phase C, 2026-11-21)

**Analysis only. No hint is enabled in the app.**

| Item | Source |
|---|---|
| Script | `scripts/validate_direction_hints.py` (rules committed before running, `d925728`) |
| Results | `reports/hints/direction_hint_validation.{json,md}` |

## What was tested
- **Hint code:** the EXISTING descriptor-hint implementation, unchanged:
  - `isl/assess.py` `_descriptor_checks`, which compares a value with Tukey fences of the reference values;
  - `isl/scoring.py` `descriptor_check`;
  - the hint types of `isl/feedback.py` `_hint`.
- **Attempts:** synthetic handshape and orientation errors of fold 5's **validation** session (S1).
  - Regenerated from their stored specs; 50 checked against the stored features.
  - Only "clear" labels count towards the gates. Ambiguous samples are reported separately.
- **Reference statistics:** usable real clips of the same sign from fold 5's **training** sessions (S2–S5) only.
- **Ground truth:** the change the perturbation actually made, compared with the same clip unperturbed.
- **Display condition:** a hint is counted only where the TCN flags that hand × component as "possible difference", since that is when it would be shown.
- **Gates:**
  - Fixed by the team: agreement ≥ 0.80 and wrong-direction ≤ 0.10. Both are computed over all emitted hints; unverifiable hints count against agreement.
  - Added by me as a conservative extra: at least 20 emitted hints.
- **Untouched:** test sessions, weights, training.

## Results (display condition)
| hint type | emitted | correct | wrong | unverifiable | agreement [95% CI] | wrong [95% CI] | gate |
|---|---|---|---|---|---|---|---|
| index finger more bent | 275 | 257 | 3 | 15 | 0.94 [0.90–0.96] | 0.01 [0.00–0.03] | **PASS** |
| index finger straighter | 55 | 55 | 0 | 0 | 1.00 [0.94–1.00] | 0.00 [0.00–0.07] | **PASS** |
| middle finger more bent | 130 | 130 | 0 | 0 | 1.00 [0.97–1.00] | 0.00 [0.00–0.03] | **PASS** |
| middle finger straighter | 21 | 21 | 0 | 0 | 1.00 [0.85–1.00] | 0.00 [0.00–0.16] | **PASS** |
| ring finger more bent | 128 | 128 | 0 | 0 | 1.00 [0.97–1.00] | 0.00 [0.00–0.03] | **PASS** |
| ring finger straighter | 35 | 35 | 0 | 0 | 1.00 [0.90–1.00] | 0.00 [0.00–0.10] | **PASS** |
| pinky more bent | 137 | 131 | 0 | 6 | 0.96 [0.91–0.98] | 0.00 [0.00–0.03] | **PASS** |
| pinky straighter | 28 | 28 | 0 | 0 | 1.00 [0.88–1.00] | 0.00 [0.00–0.12] | **PASS** |
| fingers more spread | 158 | 151 | 0 | 7 | 0.96 [0.91–0.98] | 0.00 [0.00–0.02] | **PASS** |
| thumb more bent | 174 | 121 | 0 | 53 | 0.69 [0.62–0.76] | 0.00 [0.00–0.02] | fail (agreement) |
| palm faces more ‹dir› | 200 | 156 | 44 | 0 | 0.78 [0.72–0.83] | 0.22 [0.17–0.28] | fail (both) |
| fingers point more ‹dir› | 90 | 41 | 34 | 15 | 0.46 [0.36–0.56] | 0.38 [0.29–0.48] | fail (both) |
| fingers closer together | 14 | 14 | 0 | 0 | 1.00 | 0.00 | insufficient data |
| thumb further from index | 12 | 12 | 0 | 0 | 1.00 | 0.00 | insufficient data |
| thumb closer to index | 10 | 7 | 0 | 3 | 0.70 | 0.00 | insufficient data |
| thumb straighter | 0 | – | – | – | – | – | never emitted |

- **Per hand:** every passing type passes on both the dominant and the non-dominant hand. Non-dominant counts are small; see the JSON.
- **Exclusions:** 114 clear samples and 122 ambiguous samples produced no hint at all. When the measurement doesn't fire, nothing would be shown.

## Hints on CORRECT clips (not gated, important for learners)
On the 36 real, unperturbed validation clips (dominant hand) the measurement still fired:

| Hint | Clips |
|---|---|
| index more bent | 4 / 36 (11%) |
| thumb more bent | 6 / 36 |
| fingers point more ‹dir› | 4 / 36 |
| thumb closer to index | 2 / 36 |

In the app a hint would only appear when the TCN also flags the component. The TCN false-flags about 6% of correct validation clips and 5–14% of test clips. When both happen, a hint would "explain" a difference that isn't there.

## Interpretation and limits
- **The finger-bend results are partly true by construction.** The synthetic perturbation rotates exactly the finger joints whose angles the descriptor adds up. What the test shows is narrower: comparing a learner with the range of *other signers* (instead of with their own unperturbed clip) still points the right way for finger bend and spread. It does **not** show that real learner errors look like these perturbations.
- **Orientation hints are unreliable:** 22–38% point the wrong way. Their direction wording comes from absolute palm and finger directions and is not a measured change.
- **TCN error-type cross-check** (secondary only; it uses the same landmarks, so it is **not independent confirmation**):
  - agrees with the finger-bend hints in 95–100% of cases;
  - disagrees with 114 of 158 "fingers more spread" hints;
  - has no consistent category for the thumb–index hints.
- **Wording:** the old hint text includes instructions ("try straightening it a little"). Any enabled hint should use only the descriptive half, e.g. "In our reference recordings this finger was less bent".

## Status
Nothing is enabled. Enabling the 9 passing hint types (descriptive wording only, only when the TCN flags handshape) is a **separate team decision**. If enabled, they stay labelled "measured comparison with our reference recordings; validated on synthetic errors only".

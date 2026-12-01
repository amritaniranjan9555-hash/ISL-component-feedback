# 7-minute video presentation: content slide by slide

Follows the required structure: Introduction 0:30 · Dataset 0:30 · Baseline 2:00 · Innovations 4:00.
Each slide has: **On the slide** (what to show) and **Say** (voice-over; about 2.5 words per second).
Every number comes from the project's reports; the source is given so you can answer Q&A.

| # | Part | Slide | Time |
|---|---|---|---|
| 1 | Introduction | Input → output | 0:30 |
| 2 | Dataset | INCLUDE Greetings subset | 0:30 |
| 3 | Baseline | Closest prior work: Learn2Sign (ASL) | 0:35 |
| 4 | Baseline | OpenHands SL-GCN: architecture and loss | 0:55 |
| 5 | Baseline | Baseline result on our signs, and the gap | 0:30 |
| 6 | Innovations | Intuition and overview | 0:30 |
| 7 | Innovations | 1. DTW alignment before the model | 0:40 |
| 8 | Innovations | 2. Sign-conditioned, component-factorised TCN | 0:50 |
| 9 | Innovations | 3. Multi-task loss + synthetic errors + signer shift | 0:45 |
| 10 | Innovations | 4. Calibration, levels, hand-height rule | 0:30 |
| 11 | Innovations | Results: what works, what does not, why | 0:45 |
| | | **Total** | **7:00** |

---

## 1. Introduction (0:30)

**On the slide**
- Title: *Component-wise feedback for Indian Sign Language learners*
- One diagram, left to right:
  `Input: a learner's video of one ISL sign + the sign they meant`
  → `Output: (a) which sign it looks like, (b) for handshape / palm orientation / location / movement: "differs from the reference or not", (c) the moment where it differs`
- Small line: *Isolated signs, 9 greetings, pose landmarks (MediaPipe)*

**Say**
"Our input is a short video of a learner performing one isolated ISL sign, together with the sign they intended. The output is not just a class label. We output which sign the video looks like, and for each part of the sign — handshape, palm orientation, location and movement — whether it differs from reference signers, and at which moment. The model works on body and hand landmarks, not raw pixels."

---

## 2. Dataset (0:30)

**On the slide**
- INCLUDE (Sridhar et al., ACM MM 2020): 4,287 videos, 263 ISL word signs. We use the **Greetings** category.
- **9 signs, 190 videos** (about 21 per sign); 173 pass our hand-quality check.
- No signer IDs → we recovered **6 recording sessions** from video metadata and use them as signer groups: **leave-one-session-out** splits.
- No learner mistakes in the data → errors are **synthetic** (11,354 training samples).
- Observations (small table):
  - MediaPipe misses the hand in many frames: 39% of dominant-hand frames during signing; we fill gaps of ≤5 frames.
  - Signers differ a lot: a new person's correct movement differs from others' by about as much as an error.
- Pretraining: none for our model. The OpenHands baseline uses its released INCLUDE checkpoint.

**Say**
"We use the Greetings part of the INCLUDE dataset: nine signs, 190 videos. The dataset has no signer IDs, so we recovered six recording sessions from the video metadata and always test on a session the model never trained on. There are no recordings of real mistakes, so we generate errors synthetically. Two observations shaped the design: hand tracking drops many frames, and correct signing already varies a lot from person to person."

Sources: docs/PIPELINE.md, reports/recording_sessions.csv, dl2_data/synth_v2/manifest.json, app/comparison.py gap measurement.

---

## 3. Baseline: closest prior work, Learn2Sign (0:35)

**On the slide**
- **Learn2Sign** (Paudyal et al., IUI Workshops 2019, ASU): explainable-AI app for **American** Sign Language learners; feedback on **location, movement, orientation and handshape** instead of only recognition.
- Evaluated with users: retention and execution tests with 26 participants on 14 ASL words (Paudyal, ASU dissertation).
- What is different for us:
  - Language: ISL, no comparable feedback system or learner-error data we could find.
  - Data: we have about 21 clips per sign from 6 sessions, and no learner recordings.
  - So we combine a learned model with synthetic errors and measured rules, and report false-flag rates on unseen signers.
- [TEAM: add one line on Learn2Sign's data size only after checking the paper; it is not in the sources we verified.]

**Say**
"The closest work to ours is Learn2Sign from Arizona State University. It is an explainable sign-learning app for American Sign Language that gives feedback on location, movement, orientation and handshape, and it was tested with real learners. Our setting is harder in one way: for Indian Sign Language there is no comparable data, so we had to build the feedback from about twenty clips per sign and synthetic mistakes."

Sources: https://ceur-ws.org/Vol-2327/IUI19WS-ExSS2019-13.pdf · https://impact.lab.asu.edu/projects/sign-language-recognition/learn2sign/ · https://keep.lib.asu.edu/system/files/c7/224735/Paudyal_asu_0010E_20024.pdf

---

## 4. Baseline: OpenHands SL-GCN, architecture and loss (0:55)

**On the slide**
- **OpenHands** (Selvaraj et al., ACL 2022): pose-based sign recognition library from AI4Bharat. Its SL-GCN (decoupled GCN) is the strongest model on INCLUDE: **93.5%** top-1 over 263 signs (paper).
- Architecture diagram (left → right):
  `MediaPipe pose, 27 keypoints × T frames (shoulder-centred, scaled)` → `Decoupled spatial graph convolution over the skeleton graph` → `Temporal convolution` (repeated in blocks) → `Global pooling over joints and time` → `FC` → `softmax over 263 signs`
- Loss: **cross-entropy** over the sign classes
  `L_CE = − log p(y | x),   p = softmax(W·h + b)`
  (config: `examples/configs/include/decoupled_gcn.yaml`, loss CrossEntropyLoss, lr 1e-3)
- We used the **released INCLUDE checkpoint**, no retraining. Reproduced 88.9% top-1 on 816 of the 817 official test clips (93.5% reported; gap discussed in docs/BASELINE_B_OPENHANDS.md).

**Say**
"For recognition, the closest state of the art on our dataset is OpenHands from AI4Bharat. Its best model, SL-GCN, takes 27 MediaPipe keypoints per frame, applies graph convolutions over the skeleton and temporal convolutions over time, pools, and classifies into 263 signs with a plain cross-entropy loss. It reaches 93.5 percent on INCLUDE. We used the released checkpoint without retraining and reproduced 89 percent on the official test split."

Sources: https://aclanthology.org/2022.acl-long.150 · downloads/openhands/src/examples/configs/include/decoupled_gcn.yaml · docs/BASELINE_B_OPENHANDS.md

---

## 5. Baseline result on our 9 signs, and the gap (0:30)

**On the slide**

| Model | 9-way recognition (38 INCLUDE test clips) | Signers of these clips | Part-wise feedback? |
|---|---|---|---|
| OpenHands SL-GCN | 38 / 38 | seen in training | **No** |
| Our TCN v3 | 35 / 38 (92%) | never seen | Yes |
| Our TCN v4 (app) | 33 / 38 (87%) | never seen | Yes |

- McNemar test, OpenHands vs v4: p = 0.06 (not significant).
- **Gap:** a recogniser gives one label. It cannot tell a learner *what* to change.

**Say**
"On the same 38 test clips, OpenHands recognises all of them; our model recognises 33 to 35, on signers it never saw, and the difference is not statistically significant. But OpenHands only outputs a label. It cannot say that the handshape or hand position is off. That gap is what our innovations address."

Source: reports/baseline_b/summary.json

---

## 6. Innovations: intuition and overview (0:30)

**On the slide**
- Intuition, three lines:
  1. People sign at different speeds → **align in time first**, so timing is not mistaken for an error.
  2. A mistake is a deviation from **the intended sign** → tell the model which sign it should be.
  3. Feedback must name **the part** → one expert per part and hand, not one class label.
- Pipeline diagram (highlight 4 and 5):
  `Video → MediaPipe landmarks → 93 features/frame (shoulder-width units) → [4] DTW re-timing onto the sign's template → [5] sign-conditioned component TCN → calibration → levels + feedback`

**Say**
"Our intuition was threefold. First, people sign at different speeds, so we align time before the model looks. Second, an error only exists relative to the sign someone intended, so the model is told the target sign. Third, feedback must name a part of the sign, so the model has one expert per part and per hand."

---

## 7. Innovation 1: DTW alignment before the model (0:40)

**On the slide**
- Equations:
  `C[i,j] = RMS( x_i − r_j )` over 42 z-scored columns (dominant-hand shape, position, palm direction — not speed)
  `D[i,j] = C[i,j] + min( D[i−1,j−1], D[i−1,j], D[i,j−1] )`
  Sakoe–Chiba band: `| i/(n−1) − j/(m−1) | ≤ 0.3`
  Template r = medoid training clip of the sign (smallest total DTW distance to the others)
- The learner's features are re-sampled onto the template timeline → TCN → frame outputs mapped back to the learner's frames.
- The same alignment gives the **pace ratio** and the **matched moment** shown to the learner.
- Result box: correct clips wrongly rejected with +1 s rest: **44% → 6%** (without vs with DTW re-timing; validation session).

**Say**
"Innovation one: dynamic time warping before the network. We align the learner's dominant-hand features to a template — the most typical training clip of that sign — with a banded DTW, and re-sample the learner's sequence onto that timeline. The TCN then runs on aligned frames, and its outputs are mapped back to the learner's own video. With one second of extra rest, the sign check wrongly rejected 44 percent of correct clips without alignment and 6 percent with it."

Sources: isl/model/retime.py, isl/model/infer.py (model_outputs), docs/HYBRID_DTW_TCN.md §6

---

## 8. Innovation 2: sign-conditioned, component-factorised TCN (0:50)

**On the slide** (architecture diagram)
```
X (T × 93) + masks (T × 9)          target sign → embedding e ∈ R^16
        │                                            │ (FiLM in every block)
8 streams = {dominant, non-dominant} × {handshape, location, movement, orientation}
        │   input = [features ⊙ mask | mask]
        ▼   per-component encoder (shared by both hands + hand-role embedding)
Linear → 32 ─► TCN block d=1 ─► d=2 ─► d=4      (kernel 3, receptive field ≈ 1.9 s)
        │
        ├─ per stream: frame logit · attention pooling → clip logit · severity · error type
        └─ all streams: masked mean → MLP → sign-match logit
```
- FiLM conditioning: `[γ, β] = W_f e + b_f ,  z' = z ⊙ (1 + γ) + β` (zero-initialised)
- Attention pooling: `α_t = softmax_t( wᵀh_t + b )` over valid frames, `c = Σ_t α_t h_t`
- 111,702 parameters; ensemble of 3 seeds.
- vs OpenHands: one skeleton → one label; ours: one expert per part and hand, told the target sign, with a per-frame output.

**Say**
"Innovation two is the architecture. Instead of one classifier, the features are split into eight streams: four sign parts for each hand. Each part has its own dilated temporal convolution encoder with dilations one, two and four, about two seconds of context. The intended sign enters every block through FiLM, a learned scale and shift, so the same filter can mean 'too bent for this sign'. Each stream outputs a per-frame score, a clip score through attention pooling, and a severity; a shared head outputs whether the video matches the sign. Masks carry frames where the hand was not tracked."

Source: isl/model/tcn.py, docs/TCN_DESIGN.md

---

## 9. Innovation 3: multi-task loss + synthetic errors + signer shift (0:45)

**On the slide**
- Loss (all terms weighted per target, 0 for ambiguous labels):
  `L = 1.0·L_clip + 0.5·L_frame + 0.25·L_severity + 0.25·L_type + 1.0·L_match`
  - `L_clip, L_frame, L_match` = weighted binary cross-entropy: `BCE(z, y) = −[y log σ(z) + (1−y) log(1−σ(z))]`
  - `L_severity` = ordinal BCE on [sev ≥ 1, sev ≥ 2]; `L_type` = cross-entropy over error types
- Training data: 11,354 samples from 173 clips: real clips + synthetic errors (finger bend, spread, palm rotation, hand shift) at 3 severities. A change is labelled an error only if its measured effect is ≥ 2× the natural spread between correct signers (`r = effect / spread ≥ 2`); smaller ones are ambiguous and get weight 0.
- **Signer-shift augmentation** (imitates a new person):
  `x̃_t = x_t + κ σ ⊙ ε ,   ε ~ N(0, I) once per clip, κ = 1`, σ = between-session spread per feature
- Mismatch presentations: 25% shown as another sign → teaches the sign-match head.

**Say**
"Innovation three is the training signal. Without real mistakes, we generate them: bent or spread fingers, rotated palms, shifted hands, at three severities. A change counts as an error only if it is at least twice the natural spread between correct signers; smaller ones are left out of the loss. The loss is multi-task: clip, frame, severity, error type and sign match, each a weighted cross-entropy. To imitate a new person, we add one random offset per clip, scaled by how much sessions differ — that raised the score on real correct clips."

Sources: isl/model/losses.py, isl/synthesis_v2.py, docs/TCN_EVALUATION_REPORT.md

---

## 10. Innovation 4: calibration, levels and a measured height rule (0:30)

**On the slide**
- Platt calibration per target: `p = σ(a·z + b)`, thresholds set on the validation session.
- Recognition with the same model: present the video as each of the 9 signs, `ŷ = argmax_s match(x, s)`.
- **Three output levels:** 1 Recognised · 2 Recognised with differences · 3 Not this sign.
- **Hand-height rule** (measured, not learned): flag a hand whose highest point is > 0.10 shoulder widths above every reference recording of the sign → 2.5% false flags on correct signing (leave-one-session-out).

**Say**
"Innovation four turns scores into feedback a learner can use. Each output is Platt-calibrated, and the same model recognises the sign by trying all nine. The app reports one of three levels: recognised, recognised with differences, or not this sign. Because the learned location head ignored hands held too high, we added a transparent measured rule for hand height, which flags only 2.5 percent of correct signing."

Sources: isl/model/evaluate.py, isl/feedback_policy.py, isl/hand_height.py, configs/hand_height_reference.json

---

## 11. Results: what works, what does not, and why (0:45)

**On the slide**

| Output | Result on unseen signers | In the app |
|---|---|---|
| Recognition (9 signs) | 87–92% | Shown ("Recognised as") |
| Handshape | 14% false flags (AUROC 0.87–0.99 across parts) | Shown |
| Palm orientation | 10% false flags | Shown |
| Location | 14% false flags, precision 50% | Height rule only |
| Movement | finds ~20% of errors | Hidden |
| Speed robustness | 44% → 6% wrongly rejected | Used |

- Why location and movement fail: normalisation removes body size and distance, not personal style; with 6 sessions a new person's correct movement differs from others by a median 2.3 natural-spread units (error threshold 2). 25 fps video did not help.
- Optional figure: 21 correct Thank-you hand paths vs one raised-hand test (from the presentation deck, slide 9).

**Say**
"Results. Recognition is 87 to 92 percent on unseen signers. Handshape and palm orientation separate errors well, with about 10 to 14 percent false flags, so we show them. Location and movement do not work yet: correct signers already differ as much as an error, and with six sessions the model cannot learn that variation. We report this openly and hide those outputs, except the measured height rule. The next step is data: more signers and real learner mistakes."

Sources: docs/TCN_EVALUATION_REPORT.md §22 (tcn_v4, dominant hand), docs/HYBRID_DTW_TCN.md, docs/FPS25_RERUN.md

---

## Q&A preparation (live session)

- **Is DTW deciding correctness?** No. It aligns time and measures pace; decisions come from the TCN and calibrated thresholds.
- **Why not just fine-tune OpenHands?** It outputs one label; part-wise feedback needs per-part outputs and a target-sign input.
- **Is the comparison with OpenHands fair?** INCLUDE splits by video, so OpenHands saw these signers; ours never did.
- **How honest are the test numbers?** The test sessions were looked at several times during development (docs/TCN_EVALUATION_REPORT.md §9); later versions were selected on validation only.
- **Any external API for feedback text?** No. Sentences are templates filled from model outputs and measured finger angles; all runs on our server.

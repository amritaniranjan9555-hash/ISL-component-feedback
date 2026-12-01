# ISL learner-feedback prototype: architecture and status

Branch `phase2`. Decisions confirmed by the team on 2026-11-21:

| Topic | Decision |
|---|---|
| Model | `tcn_v3`, `loso6` fold 5, average of the 3 seed models |
| Upload | Prerecorded video only, one of the 9 INCLUDE Greetings signs |
| Handshape and orientation | Shown as **experimental** analysis (evaluated on synthetic errors only) |
| Location and movement | **Not assessable yet** |
| Low sign match | A warning, not a block |
| Error-type hints | Not shown |
| Webcam, real time, OpenHands | None. OpenHands is a separate, later decision. |

## Pipeline (one upload)

```
browser ── POST /api/analyze (video, sign, mirrored)                      [Phase 1]
  app/service.py: analyze_video
    check_request        sign is one of 9, file type, size                (app/validation.py)
    job folder           app_data/jobs/<id>/ (git-ignored)                (app/storage.py)
    video_info + checks  readable, 1-15 s, >= 15 frames, short side >= 240 px
    prepare_video        15 fps, fit 640x480, optional flip               (isl/video_io.py, existing)
    extract_to_npz       MediaPipe Pose + Hands, same code as the dataset (isl/extraction.py, existing)
    analyze_landmarks    process -> features v2 -> 3-model average        (isl/model/infer.py)
                         -> Platt calibration + thresholds from the bundle
    check_analysis       pose in >= 90% of frames, signing detected
    apply_policy         what a learner may see                           (isl/feedback_policy.py)
    Result               pydantic-validated -> result.json                (app/schemas.py)
```

The same code runs from the command line:

```
python scripts/analyze_video.py --sign "Thank you" --video clip.mp4 [--mirrored]
```

## Model bundle
- **Contents:** `models/tcn_v3_bundle/manifest.json`, which is git-ignored like all of `models/`, with a tracked copy at `configs/bundles/tcn_v3_bundle.json`. It holds:
  - the 3 checkpoint paths with their sha256 hashes, which are checked at load;
  - the training-session scaler;
  - the sign order;
  - the two-handed signs;
  - the Platt calibration and thresholds;
  - provenance.
- **Built by** `scripts/export_tcn_bundle.py`. Calibration is recomputed on fold 5's **validation** session (S1). Test items are discarded first. The result is **identical** to the calibration used in the evaluation.
- **Sessions:** train S2–S5, validation S1, test S6.
- **Fold choice:** the largest training set among the folds where all six targets are calibrated. No test metrics were used.

## Display policy (`configs/app.json` → `policy`, enforced on the server)

| Part | Shown as |
|---|---|
| handshape, orientation | `experimental`: `possible_difference` / `unclear` / `no_difference_detected`, a calibrated probability, and the peak time (for a possible difference only) |
| location, movement | always `not_assessable`, with a reason. The model's numbers are dropped. |
| non-dominant hand of a sign whose reference recordings show that hand inactive (measured on our data, not a linguistic classification; Alright, How are you and Thank you are the exceptions) | `not_applicable`, shown as "Not analysed for this sign": the model was not trained on non-dominant-hand differences for these signs |
| hand not visible enough (quality check) | `not_assessable` for that hand |
| low sign match | **gate** (`uncertain_match`, `components_hidden`): a clear "may not match" message; component cards hidden by default, with "Show experimental component results anyway" (and a warning that they may be meaningless). Not a permanent rejection. |

Messages say "the experimental model noticed a possible difference …". They never say correct, wrong or error. Every result carries the disclaimer and the limitations listed in `configs/app.json`.

## Result format
`app/schemas.py`, enforced on every result:
- `job_id`, `sign`, `created_utc`
- `model` (name, bundle, fold, members, status `experimental`, evaluation reference)
- `video` (input fps / frames / size / duration, converted, mirrored, processed frames and fps)
- `quality` (pose coverage, signing detected, active range in seconds, per hand: `ok` / `not_visible_enough` / `not_used`, coverage, reasons)
- `segments` (rest / hold / move in seconds)
- `sign_check`
- `components` (8 entries = 2 hands × 4 components)
- `warnings`, `disclaimer`, `limitations`, `artifacts`

The schema itself rejects shown location or movement, and model numbers on a component that isn't shown.

## Errors (`app/errors.py`)
Hard errors stop the analysis and return a code, an HTTP status and a message for the learner:

| Code | HTTP status |
|---|---|
| `UNSUPPORTED_SIGN` | 400 |
| `INVALID_FILE_TYPE` | 415 |
| `FILE_TOO_LARGE` | 413 |
| `VIDEO_UNREADABLE` | 422 |
| `VIDEO_TOO_SHORT` / `VIDEO_TOO_LONG` / `VIDEO_TOO_SMALL` | 422 |
| `NO_PERSON_DETECTED` | 422 |
| `NO_SIGNING_DETECTED` | 422 |
| `BUSY` | 429 |
| `MODEL_UNAVAILABLE` | 503 |
| `PROCESSING_FAILED` | 500 (details kept in the job's `error.json`) |

Soft problems are reported inside the result instead: a hand not visible enough, or a low sign match.

## Tests
| File | What it checks | Where |
|---|---|---|
| `tests/test_infer.py` | The app's features equal the stored `features_v2` **and** the training input; its model outputs equal the evaluation code's forward pass; bundle hashes, scaler and signs match the training runs; a wrong hash is refused | any node |
| `tests/test_feedback_policy.py` | Location and movement are never shown; not-applicable / not-assessable rules; low match warns; wording; schema; validation; error codes; job cleanup | any node |
| `tests/test_app_video.py` | End to end on fold-5 **training-session** clips: re-extraction reproduces the stored landmarks and decisions; the original 1080p `.MOV` is converted and analysed; mirroring; hard errors | compute node |

No validation or test-session clip is used by the app's tests.

## Measured (Phase 0)
- **Speed:** about 2 s per 2–3 s clip end to end on 4 CPU cores, including MediaPipe and a 1080p `.MOV` conversion.
- **Preprocessing difference between training and serving:**
  - Clips already in the reference format pass through unchanged and give identical results.
  - Converted uploads use OpenCV instead of the ffmpeg used for the dataset. On one clip this changed the non-dominant hand's coverage from 0.36 to 0.68, enough to flip its quality status.
  - Borderline hand detections can therefore differ for converted uploads. This is to be quantified in Phase 1.

## Known risks (open)
- **Browser playback.** There is no ffmpeg, and OpenCV writes `mp4v`, which browsers can't play. Plan: play the learner's own file in the browser through a local object URL, with a skeleton fallback.
- **The server must run on a compute node** (MediaPipe needs libGL). Forwarding a port to a compute node through VS Code is not yet confirmed.
- **Domain shift.** Phone videos and new signers will probably raise false alarms beyond the evaluation (docs/TCN_EVALUATION_REPORT.md §10).
- **Phone video specifics:** rotation metadata, variable frame rate and HEVC are untested; no phone video is available yet.
- **Privacy:** uploads are stored in `app_data/jobs/`. `app/storage.cleanup` removes old jobs; a retention period and a consent note are still to be decided.

## Phases
| Phase | Content | Status |
|---|---|---|
| 0 | Bundle export, `infer.py`, policy, schema, validation, CLI, tests | **done** |
| 1 | FastAPI (`/api/signs`, synchronous `/api/analyze`), a page with dropdown + upload + result cards + limitations, API tests (needs `httpx`), timing on a compute node, check port forwarding | **done** |
| 2 (next) | Video player with a canvas landmark overlay, segment timeline with peak markers, reference clip, skeleton fallback | |
| 3 | Wording review, per-hand layout, asynchronous jobs if needed, retention and consent, logging | |
| Later | OpenHands engine, DTW baseline, movement once validated, real learner evaluation (separate decisions) | |


## Phase 1 (done 2026-11-21): web API and page

### Files
| File | Purpose |
|---|---|
| `app/main.py` | FastAPI app (routes below) |
| `web/index.html`, `web/app.js`, `web/style.css` | Plain frontend, no build step |
| `scripts/serve_app.sh` | Starts the server on a compute node |
| `scripts/port_relay.py` | Fallback relay on the login node |
| `tests/test_app_api.py` | API tests |

### Routes
| Route | Purpose |
|---|---|
| `GET /api/health` | Liveness, and whether the model bundle loads |
| `GET /api/signs` | The 9 signs, two-handed flags, component display policy, limits, disclaimer, limitations |
| `POST /api/analyze` | multipart `video`, `sign`, `mirrored`. The upload is streamed to `app_data/incoming/` with the size limit enforced, then `app.service.analyze_video` runs (Phase 0, unchanged) and the temporary file is deleted. One analysis at a time; otherwise `BUSY` (429). |
| `GET /api/jobs/{id}/result` | A stored result. Job ids are pattern-checked, so no path traversal. |
| `/` and `/static/*` | Frontend |
| `/api/docs` | Generated API docs |

### Page
- Sign dropdown from `/api/signs`, file upload, "mirrored / left-handed" checkbox and a recording guide.
- A limitations banner, loaded from the server config.
- A local preview of the video: the learner's own file, played by the browser.
- Result cards per hand × component:
  - badges "Experimental" / "Not assessable yet" / "Not applicable";
  - "Possible difference noticed" / "Unclear" / "No difference noticed", with the model probability described as "calibrated on synthetic examples only";
  - a "Show me around t s" button that seeks the preview.
- Sign-check notice and warnings.
- A collapsible tracking-quality panel.
- Server text is inserted with `textContent` only.
- The page never uses correct, wrong or mistake (tested).

### Running it
```
bash scripts/serve_app.sh 8000 2      # prints the node, e.g. "ISL app on node cn03, port 8000"
```
- **Option A:** in VS Code (connected to the login node), open the Ports panel → *Forward a Port* → `cn03:8000`, then open the forwarded address.
- **Option B (fallback),** on the login node:

  ```
  python scripts/port_relay.py 8000 cn03 8000
  ```

  Then forward `localhost:8000` in VS Code.

### Checks done (2026-11-21)
| Check | Result |
|---|---|
| Login node → compute node HTTP | Works (HTTP 200 from `cn03`) |
| SSH tunnel into a compute node | Refused (no SSH keys for compute nodes), so the relay is the fallback |
| Relay on the login node | Health, page and an upload through `localhost` → `cn03` work |
| Clicking through VS Code's own forwarding | **Not yet confirmed** (needs the user) |
| Live server: upload + analysis of the 1080p `.MOV` (training session S4) | 5.8 s including the first model load; error responses verified |
| `httpx` install | Only `~/envs/isl_dl` changed (+ `httpx` 0.28.1, `httpcore` 1.0.9, `certifi`). `pip check` clean. `~/envs/isl_mp39` byte-for-byte unchanged. `requirements-isl_dl.txt` updated. |
| Tests | 189 pass on a compute node, including a real end-to-end upload of a fold-5 training-session clip |


## Measured handshape hints (enabled 2026-11-21)
- **Enabled:** only the **9 hint types that passed** the Phase C validation (`docs/FEEDBACK_HINTS_VALIDATION.md`). `isl/hints.py` holds them in `ALLOWED_HINT_TYPES`, a hard upper bound, so editing a file cannot switch on a failed type.
- **Shown only when:** the card is handshape, the model marks it "possible difference", and the hand is analysed and usable.
  - At most 2 hints per card, strongest first, followed by a note.
  - If no validated hint applies, the card shows a fallback note instead.
- **Computation:** exactly as validated. `isl.descriptors.hand_descriptors` (the learner's measured values) is compared with `isl.scoring.descriptor_check` (Tukey fences) against reference values from fold 5's **training** clips.
- **Reference file:** `configs/bundles/tcn_v3_hint_references.json`, built by `scripts/export_hint_references.py`. It records the SHA-256 of the validation report it was built from.

**Wording** (descriptive, never instructional):

| Hint type | Text |
|---|---|
| `flex_<finger>:more bent` | "In our reference recordings, the <finger> was less bent than in your video." |
| `flex_<finger>:straighter` | "In our reference recordings, the <finger> was more bent than in your video." |
| `finger_spread:more spread` | "In our reference recordings, the fingers were held closer together than in your video." |
| note | "Measured comparison with our reference recordings. Experimental: checked only on computer-generated examples, not on real learners. Signers differ, and the reference recordings are not the only acceptable way to form the sign." |
| fallback | "No specific, reliable description is available for this possible difference." |

<finger> is the index, middle or ring finger, or the little finger (pinky).

**Not enabled:** palm direction, finger pointing direction, thumb bend, "fingers closer together", thumb–index distance, and any orientation, location or movement hint.

## Feedback screen redesign (2026-11-22)

**Goal:** show what a learner needs, ordered by how reliable it is, instead of one card per model output.

1. **Summary first** (`isl/feedback_policy.summary`): one headline and up to three lines.
   - *Recognised as 'Hello'. No clear differences found in the parts we check.*
   - *…Have a closer look at: handshape around 0.8 s.*
   - *…but you signed quite fast.*
   - *This video may not show the sign…*
2. **DTW speed check** (see docs/HYBRID_DTW_TCN.md section 6). Outside 0.67–1.5× the results are hidden behind "show anyway", with a "sign at a normal pace" message.
3. **Confidence floor:** a flag with model probability < 0.5 (`policy.min_probability_to_flag`) is shown as "No clear difference", not as a difference.
4. **Reference signer side by side:**
   - `GET /api/reference/{sign}` serves the DTW template's source clip. It comes from the fold-5 training sessions; only bundle signs are allowed.
   - "Show me" seeks your video to the flagged moment **and** the reference to the DTW-aligned moment (`reference_time_s`).
5. **Only real checks are shown as cards.** Location and movement, and the non-dominant hand of one-handed signs, collapse into one "Not checked yet (why?)" line.
6. **Recording tip** for portrait videos: the model learned from landscape studio recordings.

Card labels: "Have a closer look" / "No clear difference" / "No difference found". Scores and the model notes are in "Technical details".

## Readable feedback (2026-11-22, user request: "feedback is just numerical")

**Cards in plain language:**

| case | message |
|---|---|
| flagged handshape | "Around 0.8 s, the shape of your hand looks different from the reference signer's. Look at how the fingers are bent and spread in both videos at that moment." |
| flagged palm direction | "…the palm of your hand seems to face a different way… Look at which way the palm and fingers point in both videos." |
| no difference | "The shape of your hand looks like the reference signer's." |

Scores are only in "Technical details".

**Validated hints, now addressed to the learner, each with a tip:**
- Example: "Your index finger is more bent than the reference signer's." + "Try straightening your index finger a little, like the reference signer."
- **This changes the earlier rule** "hints describe the reference only and never instruct". The user asked for readable, actionable feedback. Only the same 9 Phase-C-validated hint types can produce a tip. `policy.hints.tips` (default true) switches tips off.

**Reference handshape in words** (`isl.hints.describe_handshape`):
- Examples: "Reference signer: fingers straight and held together"; Good Morning: "fingers straight and spread apart, except the index finger, which is slightly bent".
- The words come from the reference signers' median finger bend and spread (fold-5 training sessions, the same values as the hints). The word bands are straight < 95°, slightly bent < 135°, otherwise curled; together < 38°, slightly apart < 55°, otherwise spread apart. A finger is named separately only if it is more than 25° from the hand's mean.
- Checked by eye against reference frames of Hello, Thank you, Alright, Good Morning, How are you and Pleased.
- **Not described:**
  - palm direction and hand height did not match the frames reliably;
  - the thumb hints failed Phase C;
  - the index–thumb circle of How are you is not captured (it reads "fingers straight and spread apart").

**Not added, on purpose: a "Your hand: …" line in the same words.**
- On every app upload, including phone videos the model flags, the learner's hand gets the same words as the reference ("fingers straight and held together").
- It would contradict the flag, so it is not shown.
- It also suggests that the phone-video flags are not a coarse finger-shape difference, which is consistent with the portrait/camera explanation.

## UX redesign (2026-11-27): presentation only

**Unchanged:** model, weights, calibration, thresholds, decisions, sign-match gate, speed gate, and the hint allow-list. A test checks that the result's components, sign check, speed and summary are identical with or without the new drawing data (`tests/test_ux_redesign.py`).

**Backend additions:**
- `app/comparison.py` returns a `comparison` field with drawing data only:
  - the learner's and the reference clip's measured MediaPipe hand points (a missing hand stays `null`);
  - the existing DTW frame map;
  - the signing windows.
  - Any failure gives `None`.
- `moment` on flagged components: "near the start / in the middle / towards the end of the sign", from thirds of the dominant active range.
  - The card text uses these words; the exact `peak_time_s` is unchanged.
- `speed.range`: the configured range, so the UI can draw it.

**Frontend (`web/`):**
- sign chips and a drop zone on the upload screen;
- a status strip with the pace scale;
- a calm gate notice;
- side-by-side videos with a matched-moment scrubber, flag markers, matched slow-motion and plain "Play both" (not time-matched);
- an optional hand-skeleton view (side by side or overlay);
- compact expandable feedback rows;
- technical content in collapsible sections.

**Tempo direction check** (`tools/tempo_direction_check.py`, `reports/speed/tempo_direction/tempo_direction_check.json`):
- **Data:** 54 fold-5 training-session clips (S2–S5), nearest-frame time-warped; template source clips excluded.
- **The ratio follows the true speed change:** median ratio relative to ×1 was 0.52 / 0.69 / 0.82 / 1.24 / 1.50 / 1.95 for ×0.5 … ×2. It was monotone for 50 of 54 clips.
- **The absolute level depends on the signer:** at natural speed the median was 0.82 (10th–90th percentile 0.43–1.11), and 14 of 54 correct clips were outside 0.67–1.5 (mostly Pleased).
- **×2 slow-downs:** only 27 of 54 were classified as too slow.
- **Conclusion:** "faster/slower than the reference signer" is a fair description. It is not a judgement of the learner, and the wording says so.

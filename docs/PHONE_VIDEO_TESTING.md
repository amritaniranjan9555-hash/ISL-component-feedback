# Testing the prototype with real phone videos

**For:** team members testing the app at commit `1074fb7` or later.
**Source of truth:** `configs/app.json`, `app/`, `isl/video_io.py`, `isl/segmentation.py`, `web/`.

These videos are **for testing only**. Never use them for training, calibration or threshold tuning (`docs/RECORDING_PROTOCOL.md`).

## 1. How to record

| Setting | Use | Why (code) |
|---|---|---|
| Orientation | **Landscape (horizontal)** | The pipeline scales every video to fit inside 640×480 (`isl/video_io.py`). Landscape 1080p becomes 640×360, the same as the training data. Portrait 1080×1920 becomes 270×480, so the hands are about half the size. Portrait and rotation metadata are **untested**. |
| Camera | **Rear camera** | The dataset is not mirrored. Front-camera videos may be mirrored; see the mirror check below. |
| Resolution / frame rate | 1080p at 30 fps (720p is fine) | Every video is resampled to 15 fps. The short side must be ≥ 240 px. |
| iPhone format | Settings → Camera → Formats → **Most Compatible** (H.264) | Gives the best chance that both the browser preview and OpenCV can read the file. HEVC is untested. |
| Position | Phone on a stand or held by a second person, at chest height, facing you straight on, **1.5–2 m away** | Like the reference recordings |
| Framing | **Head to hips**, with some space above the head and to both sides, so both hands stay in frame during the whole sign | A person must be visible in **≥ 90% of frames**, or you get `NO_PERSON_DETECTED`. Hands resting at waist level must be visible. |
| Clip structure | Already in position when recording starts → hands resting down (about 1 s) → the sign **once** → hands resting down (about 1 s) | Signing is found as "hands up from rest" (a palm below about waist level counts as rest). Without rest at both ends you may get `NO_SIGNING_DETECTED`. |
| Length | **2–6 s** | Must be 1–15 s and at least 15 frames, or the upload is refused |
| Lighting | Even light from the front; no window behind you | Hand tracking (MediaPipe) |
| Background | Plain wall; plain top that contrasts with your skin | Hand tracking |
| Hands | Nothing in your hands; avoid sleeves covering the wrists | Hand tracking |

**Mirror check** (front camera only): play the video on your computer.
- If your **right** hand appears on the **left** of the picture, it is like the dataset: leave the box unticked.
- If it appears on the right, the video is mirrored: tick **"My video is mirrored, or I sign with my left hand"**.
- Left-handed signers should also tick it, because the model treats the right hand as dominant.

## 2. Upload limits (`configs/app.json`, `app/validation.py`)

| Limit | Value | Error message if broken |
|---|---|---|
| File type | .mp4 .mov .m4v .webm .avi .mkv | "Please upload a video file (mp4, mov, m4v, webm, avi or mkv)." |
| File size | ≤ 100 MB | "The video file is too large." |
| Duration | 1–15 s, ≥ 15 frames | "The video is too short." / "The video is too long." … |
| Resolution | short side ≥ 240 px | "The video resolution is too low." |
| Person visible | ≥ 90% of frames | "We could not see a person clearly enough…" |
| Signing found | the dominant hand leaves rest | "We could not find any signing. Start and end with your hands resting down." |
| One analysis at a time | — | "Another video is being analysed…" |

## 3. Supported signs
**Alright, Good Morning, Good afternoon, Good evening, Good night, Hello, How are you, Pleased, Thank you.**
- Choose the sign from the **Sign** dropdown. The names are exactly as listed.
- If you're unsure of the form we used, watch one of our reference videos, e.g. `preprocessed/Greetings/55. Thank you/MVI_0006.mp4` (open it in VS Code or download it).
- The non-dominant hand is analysed only for **Alright, How are you and Thank you**. In our reference recordings it stays inactive for the other six signs.
- **Hand location and movement are never assessed.** A test that changes only location or movement can't show anything except, possibly, the sign-match message.

## 4. Getting a video into the app
1. Transfer the video from your phone to your laptop (USB cable, AirDrop, or a cloud drive). Keep the original file; don't trim it in an app that re-encodes it.
2. Keep a copy following `docs/RECORDING_PROTOCOL.md`: naming `<person>_<sign>_<type>_<component>_<hand>_<variant>_<take>.mp4`, stored in `learner_recordings/raw/<person>/`.
3. Open the app in your browser (section 7). Choose the sign, choose the file, tick the mirror box if needed, and click **Analyse video**. It usually takes a few seconds; the first upload after starting is slower.

## 5. A small test plan (about 18 uploads)
Before each upload, **write down what you expect**. Change only **one** thing per clip.

| # | Test | Clips | What you'd expect from the code |
|---|---|---|---|
| A | Correct sign, good conditions: Hello, Good night, Thank you (two hands) | 3 | Results shown, no sign-match message. Ideally "None of the checked differences detected", but false alarms are possible (about 5–10% per shown component in our exploratory evaluation). |
| B | **Wrong sign selected**: sign Hello, select Good night; sign Thank you, select Hello | 2 | The "may not match the selected sign" panel, with cards hidden by default |
| C | **Camera angle**: a correct sign filmed about 45° from the side; from above (phone at head height, tilted down) | 2 | Possibly more false flags or the sign-match message; unknown |
| D | **Poor lighting**: a dim room; a bright window behind you | 2 | Tracking problems: "not visible clearly enough", or `NO_PERSON_DETECTED` |
| E | **Hands partly hidden**: framing cut at chest height; the dominant hand leaving the frame mid-sign | 2 | "Not assessable" for that hand, or `NO_SIGNING_DETECTED` / `NO_PERSON_DETECTED` |
| F | **Deliberate handshape changes** on a sign you know: one finger clearly more bent (e.g. the index); fingers clearly spread; the thumb tucked into the palm | 3 | Handshape may show "Possible difference detected". The first two may come with a finger-bend or spread hint. Thumb changes can only give the generic note, because thumb hints are disabled. |
| G | Edge cases: the same correct sign filmed **portrait**; a **front-camera** clip (with the mirror check); a clip **under 1 s** | 3 | Portrait: untested (smaller hands). Front camera: should match the rear-camera result if mirroring is set correctly. Under 1 s: "too short". |
| H | **Repeat** one clip from A, recorded again | 1 | Shows how stable the results are between takes |

## 6. Testing log
Use `docs/phone_test_log_template.csv`, one row per upload. Fill in **expected** before uploading, **observed** after.

**Recording details:**
- `test_id`, `date`, `tester`
- `phone_model`, `camera` (rear/front), `orientation` (landscape/portrait), `resolution_fps` if known
- `file_name`, `file_size_mb`, `duration_s`
- `lighting`, `background`, `distance_m`, `framing`

**What was tested:**
- `selected_sign`, `performed_sign`
- `modification`: none, or e.g. "index more bent, dominant hand"
- `mirrored_box`
- `expected_outcome`

**Outcome:**
- `outcome_category`: processing error / tracking error / sign-match gate / component results
- `error_message`, exactly as shown
- `sign_match_panel` (yes/no)
- `dom_tracking`, `nondom_tracking`, from "Video and tracking details"
- `dom_handshape`, `dom_orientation`, `nondom_handshape`, `nondom_orientation`: the card label
- `hints_shown`: the exact text
- `peak_time_s`
- `job_id`: "Reference: job …" in the details panel
- `processing_time_s`, roughly
- `matches_expectation` (yes/no/partly)
- `notes`

## 7. Telling the outcomes apart

| What you see | Category | Meaning |
|---|---|---|
| A red message under the form and **no results section** | **Processing failure** (file type, size, unreadable, too short/long, low resolution, "Something went wrong…") or **tracking failure** ("could not see a person", "could not find any signing") | Nothing was analysed. "Another video is being analysed" / "model is not available" are **service** problems: try again or restart the server. |
| Results, but a warning "The dominant / non-dominant hand was not visible clearly enough", and cards saying **"Not assessable yet"** with that reason | **Tracking problem for one hand** | The video was processed, but that hand was missing in too many signing frames. Check "Video and tracking details". |
| An orange panel **"The video may not match the selected sign"**, with cards hidden behind "Show experimental component results anyway" | **Sign-match gate** | The model doesn't think the video shows the selected sign. In evaluation this also happened to 6–13% of correct clips. Cards shown anyway may be meaningless. |
| Cards with **Experimental** badges | **Component feedback** | Handshape and palm orientation, per hand. Labels: "None of the checked differences detected" / "Unclear" / "Possible difference detected" (+ a hint, or "No specific, reliable description…"). Location and movement are always "Not assessable yet". Non-dominant cards for the six single-hand-reference signs are "Not analysed for this sign". |

**Notes:**
- If the video **preview** says your browser can't play the format, the analysis still runs on the server.
- Each upload is stored on the server in `app_data/jobs/<job_id>/`: the original upload, `prepared.mp4`, `landmarks.npz`, and `result.json` or `error.json`. These are personal videos. Delete them when you've finished (`rm -r app_data/jobs/<job_id>`).

## 8. Running the app and opening it in a browser
The app must run on a **compute node**, because MediaPipe needs libraries the login node lacks.

1. In a VS Code terminal (connected to the login node), from the repo root:

   ```
   bash scripts/serve_app.sh 8000 2      # port 8000, 2 hours; keep this terminal open
   ```

   Wait for `ISL app on node cnXX, port 8000` and uvicorn's "Application startup complete".
2. Optional check, in a second terminal on the login node:

   ```
   curl http://cnXX:8000/api/health
   ```

   Expect `{"status":"ok","model":"tcn_v3",...}`.
3. **Option A** (not yet confirmed to work): open the VS Code **Ports** panel → **Forward a Port** → type `cnXX:8000`, then open the forwarded address in your browser.
4. **Option B** (tested to work): in the second terminal on the login node:

   ```
   ~/envs/isl_dl/bin/python scripts/port_relay.py 8000 cnXX 8000
   ```

   Then forward `8000` in the Ports panel (VS Code usually offers this automatically) and open `http://localhost:8000`. If port 8000 is already taken on the login node, use another, e.g. `scripts/port_relay.py 8765 cnXX 8000`, and forward 8765.
5. **Stop:** Ctrl+C in both terminals. Afterwards run `squeue -u $USER` and `scancel -n isl_app` if a job remains.

**Please record whether Option A worked.** That is the outstanding port-forwarding question.

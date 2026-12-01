# Recording protocol: team recordings for testing the feedback system

**Who this is for:** the four team members recording themselves.
**Why we need it:** INCLUDE contains only correct signing. These recordings are our only **real** test of whether the system notices **real** mistakes. Synthetic errors can't answer that.

These recordings are used **only for testing**, never for training. That keeps the evaluation honest. Please follow the instructions carefully: a recording with an unclear label is worse than no recording.

---

## 1. Before you record (once per person)

1. **Learn each sign from the reference videos first.** Open the INCLUDE reference clip for the sign (the app will show one; until then, ask for the files) and practise until your version looks the same.
2. **Consent:** each person agrees that their videos (face visible) are stored on the project HPC and used for evaluation and in the report (figures may show stills). The videos are not published.

## 2. Camera setup (every session)

| Item | Requirement | Why |
|---|---|---|
| Camera | Phone **rear** camera, or a laptop/phone camera with **mirroring turned off** | Mirrored video swaps left and right hands |
| Orientation | **Landscape** (horizontal) | Matches the training data |
| Resolution / fps | 1080p or 720p, 25 or 30 fps | 60 fps is not needed |
| Position | Tripod or stable surface, at **chest height**, **1.5–2 m** away, pointing straight at you | Avoids perspective distortion |
| Framing | From **above your head to your hips**. Both elbows and both hands stay inside the frame at all times, even with hands raised. | A hand leaving the frame is lost |
| Background | Plain wall, nothing moving behind you | Fewer false detections |
| Light | Bright and **in front of you** (no window behind you) | Dark or blurred hands are lost |
| Clothing | Plain top whose colour differs from your skin; no gloves; sleeves no longer than the wrist | Hands must be clearly visible |

**Mirroring check (start of every session):** record one 3-second clip in which you raise your **right** hand only. Name it `calib_<person>_<date>.mp4`. We use it to confirm the camera isn't mirroring.

## 3. How to perform every clip

1. Stand still with **both hands resting at your sides** for about **1 second**.
2. Perform the sign **once**.
3. Return both hands to rest and hold still for about **1 second**.
4. Stop the recording. **One sign per file.** A clip should be roughly 3–6 seconds.

If you make an unplanned mistake, **re-record**. Don't keep a "correct" take you aren't sure about.

## 4. What to record

### 4.1 Correct demonstrations
Each person: **3 correct takes of each of the 9 signs = 27 clips.**
Signs: Hello, How are you, Alright, Good Morning, Good afternoon, Good evening, Good night, Thank you, Pleased.

### 4.2 Deliberate single-component errors
Each person: for **every sign**, **4 error clips**: one per component, all on your **dominant (signing) hand**. Change **only** the component named and keep everything else exactly like the reference.

Each person uses a different variant, so together we cover several error directions. Use the assignment table:

| Component | Person A | Person B | Person C | Person D |
|---|---|---|---|---|
| **Location** (at the main hold / main position) | hand clearly **too low** (about one hand-width lower than the reference) | hand clearly **too high** (about one hand-width higher) | hand **too far out to the side** (away from the body centre, about one hand-width) | hand **too close to the body centre** / crossing the midline (about one hand-width) |
| **Handshape** | **closed fist** instead of the reference shape | **fingers spread wide** | **only the index finger bent** (others as reference) | **thumb tucked into the palm** |
| **Orientation** | palm turned **about 90° away from you** | palm turned **about 90° towards you** | palm turned **facing down** | palm turned **facing up** |
| **Movement** | movement **much smaller** (about half the size) | movement **much larger** (about double) | movement in the **wrong direction** (e.g. sideways instead of down/forward) | **no movement** after reaching the start position (just hold) |

If a variant isn't possible for a sign (for example "palm facing up" is already the reference orientation), use the **next person's** variant for that sign and write that in the log sheet.

### 4.3 Extra errors for the two-handed signs (Thank you, How are you, Alright)
Each person: **2 extra clips per two-handed sign**, with the error on the **non-dominant hand**: one **location** error and one **handshape** error, using your column above. That's **6 clips**.

### 4.4 Tempo clips (to decide whether "too fast / too slow" feedback is valid)
Each person: **2 clips** of **one** sign of your choice (pick different signs within the team): one **about twice as fast** as normal and one **about half as fast**. Everything else correct. That's **2 clips**.

### 4.5 Two-error combinations
Each person: **3 clips**, each with **two** errors at once (e.g. location too low **and** fist). Choose 3 different signs. That's **3 clips**.

### Total per person
| Type | Clips |
|---|---|
| Correct | 27 |
| Single-component errors | 36 |
| Non-dominant-hand errors | 6 |
| Tempo | 2 |
| Two-error combinations | 3 |
| Mirroring checks (one per session) | 1–2 |
| **Total** | **about 75 clips, roughly 1.5 hours including setup** |

**Team total:** about 108 correct clips and about 180 error clips.

**If time is short (minimum useful set):** each person records **2 correct + 4 single-component errors for every sign** (54 clips per person). Skip 4.3–4.5 first.

**What these numbers allow, honestly:**
- About **36 real errors per component** across the team: enough to estimate per-component detection rates within roughly ±15%.
- **Not** enough to report reliable per-sign × per-component rates. We will say so in the report.

## 5. File naming

`<person>_<sign>_<type>_<component>_<hand>_<variant>_<take>.mp4`

| Field | Values |
|---|---|
| person | `A`, `B`, `C`, `D` |
| sign | `hello`, `howareyou`, `alright`, `goodmorning`, `goodafternoon`, `goodevening`, `goodnight`, `thankyou`, `pleased` |
| type | `correct`, `error`, `tempo`, `combo` |
| component | `none`, `location`, `handshape`, `orientation`, `movement` (combo: e.g. `location+handshape`) |
| hand | `none`, `dominant`, `nondominant` |
| variant | the variant from the table, e.g. `low`, `fist`, `palmaway`, `smaller`, `fast`, `slow`; `none` for correct |
| take | `1`, `2`, `3` |

Examples:
- `A_thankyou_correct_none_none_none_2.mp4`
- `C_hello_error_handshape_dominant_indexbent_1.mp4`

## 6. Log sheet (one row per clip; a shared spreadsheet, exported as CSV)

| Column | What to write |
|---|---|
| `file` | file name |
| `person`, `sign`, `type`, `component`, `hand`, `variant` | as in the file name |
| `dominant_hand` | `right` or `left` (your signing hand) |
| `phase` | where the error is: `start`, `movement`, `final_hold`, or `whole_sign` |
| `intended_magnitude` | e.g. "one hand-width lower", "about 90°", "about double" |
| `notes` | anything unusual (re-takes, a hand briefly left the frame, poor light) |
| `verified_by` | the name of the **second** team member who checked the clip |
| `verified` | `yes` = the intended error is clearly visible and nothing else is wrong; `no`; `unclear` |
| `signer_checked` | filled in later if an ISL signer reviews the clip |

**Verification rule:** a different team member watches every clip next to the reference video.
- **Correct clips** must look like the reference.
- **Error clips** must show the intended error and no other obvious difference.
- Clips marked `no` or `unclear` are kept, but they are left out of the main evaluation and reported separately.

## 7. Handing over the data

Copy the videos and the CSV to:

```
<repo root>/learner_recordings/raw/<person>/
<repo root>/learner_recordings/log.csv
```

Don't rename or edit the videos after logging them. The folder is excluded from git.

## 8. How the recordings will be used (for transparency)

| Use | Recordings |
|---|---|
| False alarms on real correct signing | all `correct` clips |
| Real error detection per component and hand | `error` clips marked `verified = yes` |
| Is tempo feedback meaningful? | `tempo` clips |
| Main-error identification with two errors | `combo` clips |
| Mirroring and domain-shift checks | `calib` clips |

- **No recording is used for training or for tuning thresholds.** If we ever need real data for calibration, we will first decide a leave-one-person-out scheme and document it before looking at the results.
- **Known limitation:** team members aren't fluent ISL signers, so "correct" takes may contain small real deviations, and deliberate errors are acted rather than natural. Results on these clips are evidence about real video, not proof of performance on real learners.

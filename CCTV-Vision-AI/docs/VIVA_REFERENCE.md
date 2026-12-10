# VIVA REFERENCE

Short, defensible answers for the external examination. Everything here is verifiable
from the code, the checkpoints or the reports in the repository.

---

## 1. The checkpoints

### "What is the `.pth` checkpoint for?"

`TASK-1 .../FULL_FILES/best_model.pth` holds the trained weights of **EvidenceModelV8**,
the Module A frame classifier. It is a plain `torch.save` dictionary with four entries:

| Key | Meaning |
|---|---|
| `model_state_dict` | 380 tensors, 4,929,492 parameters |
| `epoch` | 22 |
| `val_acc` | 0.9388 |
| `version` | `'v8'` |

Loading uses `load_state_dict(..., strict=True)` and reports **0 missing, 0 unexpected
keys**. A forward pass on `(2,3,224,224)` returns `(2,2)` logits in ~76 ms on CPU.

### "What is the `.pt` checkpoint for?"

`New folder/best_model (2).pt` is an **Ultralytics training checkpoint** holding the
Module D person detector. Contents: `model`, `ema`, `optimizer`, `train_args`,
`train_metrics`, `version = '8.4.53'`.

Loaded state: `task='detect'`, `nc=1`, `names={0:'person'}`, model class
`DetectionModel`, 25,856,899 parameters, stride `[8,16,32]`, base `yolov8m.pt`,
train imgsz 640.

### "What is the difference between `.pth` and `.pt` in *these* implementations?"

Both are PyTorch zip archives containing a pickle. The difference is **what the dict
contains**, not the extension:

| | `.pth` (here) | `.pt` (here) |
|---|---|---|
| Saved by | plain `torch.save({...})` | Ultralytics `trainer.save_model()` |
| Contains | state dict + 3 scalars | model + EMA + optimiser + train args |
| Loaded with | `torch.load` → `load_state_dict(strict=True)` | `YOLO(path)` |
| Architecture found by | matching tensor names/shapes | reading `ckpt['model']` |

I did not infer either architecture from the extension. I inspected the actual tensors
and the loaded objects.

### "How do you know the checkpoint wasn't a Git LFS pointer or a truncated download?"

Sizes 19.85 MB and 52.28 MB; both open as valid zip archives with 386 and 485 members
respectively; both contain a `data.pkl`; both load and execute. An LFS pointer is a
~130-byte text file. SHA-256 is recorded in `models/registry.json` and re-checked by a
test.

---

## 2. Module A architecture

### "What is EfficientNet-B0 and why use it?"

A convolutional backbone built from compound-scaled MBConv blocks — depth, width and
resolution are scaled together by a single coefficient. In V8 it replaced MobileNetV3
because it gives stronger features while staying fast on CPU. Only `base.features` is
kept; the original ImageNet classifier head is discarded (that is why the parameter
count is 4.9 M, not ~5.3 M).

### "Describe the classification head."

```
1280-d pooled feature
  → Dropout(0.55) → Linear(1280, 384) → BatchNorm1d(384) → SiLU
  → Dropout(0.35) → Linear(384, 128)  → BatchNorm1d(128) → SiLU
  → Dropout(0.20) → Linear(128, 2)
```

Two logits → softmax → `P(normal)`, `P(theft)`. Verified by inspecting
`cls.1/2/5/6/9` layer shapes.

### "What is the auxiliary domain head for?"

`dom_cls`: `Linear(1280, 256) → ReLU → Dropout(0.30) → Linear(256, 3)`, trained
through a **gradient reversal layer** to predict which of the three datasets a frame
came from. Reversing the gradient pushes the shared features to be domain-*invariant*,
so the classifier does not overfit to one dataset's lighting or camera style. It is
training-only — at inference we use `forward()`, not `forward_with_dom()`.

### "What are the domain embeddings?"

`dom_scale: Embedding(3, 1280)` initialised to ones and `dom_bias: Embedding(3, 1280)`
initialised to zeros, applied as `feat = feat * scale[d] + bias[d]`. They let the
network recalibrate its features per dataset while sharing one backbone. At inference
the domain index must be chosen — the application exposes it as an explicit control
because the original path-substring heuristic cannot work for uploaded files.

### "Is it a detector? Can it draw bounding boxes?"

**No.** It is a binary frame classifier. It answers "does this frame look like a theft
event?" for the whole frame. It produces no boxes, no identities, no tracking. Drawing
boxes would have been fabrication, so the app does not.

---

## 3. Module A inference pipeline

### "Walk me through the video-level decision."

1. Sample up to **24 evenly spaced frames**.
2. Each frame → 3 TTA variants: resize-224, resize-224 + horizontal flip, resize-240 +
   centre-crop-224 → ImageNet normalise.
3. Softmax → `P(theft)` per variant; mean of the three = frame score.
4. **Trimmed mean**: sort the 24 scores, drop 10% from each end, average → `cnn_score`.
5. **Optical flow**: Farneback magnitude on 6 frame pairs, 90th percentile, sigmoid →
   `flow_score`.
6. **Fusion**: `0.80 · cnn + 0.20 · flow` → `trim_score`.
7. **Temporal vote**: any 6-frame window with ≥ `VOTE_REQUIRED[domain]` frames above
   threshold (5 for domain 0).
8. **Decision**: predict theft only if the vote passes **and**
   `trim_score ≥ threshold + margin`.

All constants come from the original source and are covered by a test.

### "Why optical flow?"

A snatch can be low-motion in appearance terms but high-motion in pixel displacement.
The 20% flow term lets a low-motion miss still register, which is exactly the failure
mode the V8 header comments describe.

### "What is TTA and why three variants?"

Test-time augmentation: run slightly different views of the same frame and average the
predictions. Averaging reduces variance from any single crop or orientation. Variant 2
uses `RandomHorizontalFlip(1.0)`, which is deterministic (always flips), so inference
has no randomness — verified by a test asserting bit-identical tensors across calls.

### "Why a trimmed mean and not a plain mean?"

A single misclassified frame (an unlucky crop, a flash) would drag a plain mean. The
10% trim removes the extremes before averaging.

### "What is temporal voting for?"

To stop isolated high scores from raising an alert. It requires a *sustained*
condition: 5 of any 6 consecutive frames above threshold for the snatch domain.

---

## 4. Calibration

### "What is calibration and what did you do about it?"

Calibration maps raw model scores onto empirically meaningful probabilities. V8 used
**per-domain isotonic regression** — a monotone, non-parametric fit from score to
observed frequency — then searched a threshold in `[0.20, 0.92]` maximising
`√(Fβ_normal · Fβ_theft)`, floored at `MIN_THRESH`.

The fitted `IsotonicRegression` objects were created in memory during the Kaggle run
and were **not** saved. `best_model.pth` contains only weights and three scalars. I
searched the whole repository for `*isotonic*`, `*calib*`, `*threshold*`, `*.pkl`,
`*.joblib`, `*.pickle` and found nothing.

**Therefore the app runs uncalibrated**, thresholding raw softmax at a documented
provisional 0.50, with an amber status indicator and an explicit statement that the
historical accuracy figures do not transfer.

### "Why not just use the historical thresholds 0.50 / 0.44 / 0.38?"

Because those numbers are thresholds **on calibrated scores**. Applying them to
uncalibrated raw softmax output would be a category error — the score distribution
changes shape under isotonic mapping. It would look more "official" and be wrong. The
app displays them as historical context and refuses to apply them.

### "Could you re-fit the calibration?"

Only with the original validation split from the Kaggle datasets. That means
re-acquiring the data and re-deriving the split — out of scope here, and it would not
be "recovery" but a new experiment.

---

## 5. Module D — detection vs heuristics

### "What does the network actually do in Module D?"

Detects **persons** only. Single class, `nc=1`, `names={0:'person'}` — verified
against the checkpoint, which is why `classes=[0]` in the original code is correct.
Stored validation metrics: precision 0.905, recall 0.907, mAP50 0.965.

### "Then where do 'victim' and 'attacker' come from?"

They do not come from the network. The pipeline takes every pair of tracked persons,
measures centre distance against a radius of `(box width / 2) × 1.5`, and watches
pixel motion. Two hand-written triggers fire:

- **bike**: in-zone for 1–12 frames, max speed > 7 px, approach > 1.5 px, ≥ 1 window hit
- **grab_run**: just left the zone, max speed > 12 px, 2–12 window hits

The two track IDs in the firing pair are *labelled* victim and suspect by their
position in the pair. They are **not identities** and the network did not classify
anything as a crime.

### "Why did a run report zero persons when people were visible?"

Ask which of the three cases it was; the app now reports them separately.

**A. Nothing in the analysed range.** Robbery020's first ~10 s are an empty
corridor. The model returns genuinely zero detections there at every threshold
from 0.10 to 0.35. A 120-frame limit at 12 fps covers exactly that empty span. Use
*Start at (seconds)* or the pre-run diagnostics.

**B. Detected but untracked.** Ultralytics' tracker callback replaces result boxes
with tracker output and leaves `boxes.id = None` when the tracker returns nothing —
which happens on the first sighting of a person. The old code read boxes only when
`boxes.id` was not `None`, so a real detection at confidence 0.27 (frame 294) was
discarded. The pipeline now captures detector output *before* tracker
post-processing, counts both views, and draws the unassociated boxes as
`UNTRACKED`. Only tracked identities enter the temporal rules.

**C. Tracked, no alerts.** A valid zero-alert result.

### "A suspected incident appeared on an empty room. Is the pipeline wrong?"

The pipeline was wrong in two ways, and the model is wrong in a third, and all three
are now separated.

*The model*: it saturates. A verified-empty frame of Burglary066 scores **0.9954**,
pure black scores 0.928, and scaling a real empty-room tensor to zero only brings the
score down to 0.824 — there is a large constant bias on the positive class. Sampled
across the clip the score never leaves 0.992–0.999. The original work masked this with
a fitted isotonic calibrator that was never saved, so the raw softmax is not usable as
a probability here. Reported, not hidden: every run computes the score distribution
and warns when the spread is under 0.02.

*The accounting*: the counter was incremented **before** inference, so the score
labelled "frame N" came from frame N+1 and frame 1 was never classified. Every score,
key frame and trigger was one frame late. Frame 1 was also timestamped 0.0333 s rather
than 0.0 s, so a player seek to the reported time showed the next frame.

*The evidence selection*: key frames were chosen by percentage position, so the primary
thumbnail was the earliest pre-roll frame — the one frame guaranteed not to show the
trigger. The trigger frame is now recorded explicitly, is the primary thumbnail, and
pre-roll frames are labelled `PRE-ROLL`.

**"Was a frame limit reported as the video ending?"** Yes, and it is fixed. A 40-frame
limit on a 1940-frame clip set `truncated_at_video_end: true`. There is now a
`truncation_reason` of `frame_limit` / `video_end` / `cancelled`.

**"Did you suppress the alert or retune anything?"** No. No threshold, margin, vote
window or weight was changed. The alert still fires, and the report now states what it
does and does not mean.

**Was the threshold lowered?** No. The BoT-SORT defaults
(`track_high_thresh` 0.25, `new_track_thresh` 0.25, `track_low_thresh` 0.1) and the
detection threshold are original and are displayed in the UI.

**What is the model's real weakness here?** Robbery020 is a near-vertical overhead
view, far from street-level training data. At frame 600 a visible person scores
0.12. That is a genuine recall limitation, documented rather than papered over.

### "What is BoT-SORT doing?"

It associates detections across frames into persistent tracks, using Kalman-filter
motion prediction plus appearance and IoU cues. It gives each person an integer
`id`. Those IDs are temporary within-video identifiers.

### "What are the ROI zones?"

Three fixed proportional bands — ENTRY 0.00–0.35, CENTER 0.30–0.70, EXIT 0.65–1.00,
full height. They are not learned. They overlap deliberately, and `zone_for_point`
returns the first match, so ENTRY wins in the 0.30–0.35 overlap. I preserved that
ordering because changing it would change behaviour.

### "What is alert persistence for?"

Rules can flicker on and off frame to frame. `AlertPersistenceManager` holds the last
alert visible for 60 frames with an EMA-smoothed confidence, so the HUD does not
strobe.

### "Did you change the original detection logic?"

Documented changes, all in `MODEL_VERIFICATION.md` and the Documentation page:

1. Fresh tracker/zone/alert state per video (originally reused across a 30-video loop).
2. `TemporalZoneViolationDetector` now honours its `window` argument (previously
   hardcoded `maxlen=20`).
3. Optional frame stride, off by default, always disclosed.
4. Optional processing downscale — affects annotation/encoding only, detection still
   runs at imgsz 640.
5. Every alert stores its trigger evidence (speed, approach, frames-in-zone).
6. Raw alerts are additionally grouped into incidents without modifying the records.
7. Raw / tracked / untracked detections are counted separately, and untracked
   detections are drawn without inventing IDs.
8. Tracker state is explicitly reset per run, without discarding the predictor
   (discarding it makes Ultralytics re-register tracker callbacks, which produced
   duplicate boxes for one person).
9. The pre-tracker capture hook is **inserted at index 0**, not appended. Tracker
   callbacks persist on the model between runs, so an append put the hook behind
   the tracker and "raw" counts silently became tracked counts from run 2 onward.
   Measured, a plain append gave hook positions `[1, 2, 2, 2]` over four runs;
   inserting gives `[0, 0, 0, 0]`.
10. The hook is detached in a `finally` block, so a cancelled, failed or
    frame-limited run cannot leak it into the next run.
11. `frames_processed`, processing FPS and progress count frames **decoded by this
    run** (`processed_count`), while `start_frame` / `end_frame` and
    `analysis_window.first_source_frame` keep the absolute source indices for
    evidence timestamps.
12. Matched raw detections carry their genuinely associated `track_id` in the
    per-frame JSON; unmatched ones stay `null`.

Source thresholds were **not** retuned.

### "How do you know the raw counts are really pre-tracker?"

Measured, not assumed. The hook was instrumented to print its position in the
`on_predict_postprocess_end` chain and the order callbacks actually executed. With
the fix the order is `['CAPTURE', tracker, tracker]` and `capture_index = 0` on
every one of four consecutive `reset_tracker` + `attach` + `track` cycles. The
same test asserts the position is 0 on each cycle, so a regression fails rather
than silently degrading.

### "Why zero interaction alerts on footage with people?"

Measured on the exact Windows run: 78 raw detections, 44 tracked, 34 untracked, 3
unique IDs, **0 frames in which two identified persons existed simultaneously**. Both
interaction rules compare a *pair*, so with one identity at a time they are
structurally unsatisfiable. The engine itself is not broken — swept on synthetic
motion it fires on a fast close approach (`bike`) and on a fast exit after a 2–12 frame
contact (`grab_run`), and stays silent on stationary distant pairs and single walkers.
The page now reports Detector → Tracker → Rule precondition → Interaction rules and
names the stage that stopped the alert.

**"Why did the timeline look wrong?"** Three defects: the X axis spanned the whole
320 s source instead of the analysed ~12 s window; the person-count axis had a
hard-coded `range=[0, 1.05]` that flattened every count to a spike of height 1; and
alert confidences shared that axis with a note saying so. Counts now use
`[0, peak × 1.15]`, confidence has its own percentage chart, the axis is clamped to
the analysed range, and the input preview opens at the selected start timestamp.

### "Why did a 140-frame run report 1801 frames processed?"

It did — that was a bug and it is fixed. `frame_idx` walks the absolute source
frame number when a start offset is used, and it had been reused as the
frames-processed counter. A 140-frame run from 150 s at 12 fps now reports **140**
frames processed, an FPS of 1.83 (real), and progress 1 → 140 reaching 1.0, while
`start_frame` 1801 → `end_frame` 1940 still pin the evidence to the right moment
in the source file.

---

## 6. Tracking and occlusion recovery

### "How does occlusion recovery work in Module C?"

1. YOLO detects persons at a loose threshold (conf 0.10, imgsz 1280) so partially
   occluded people are still found.
2. Each crop is quality-filtered and passed through an appearance embedder — OSNet via
   `torchreid` preferred, ResNet50 fallback.
3. A Kalman filter plus IoU gating handles short gaps.
4. When a track is lost, a descriptor bank (up to 20 vectors per identity, EMA α 0.4)
   is compared against new detections. A match above 0.62 (OSNet) or 0.48 (ResNet),
   within a 260 px distance gate and 180 px motion-mismatch bound, re-attaches the
   **same** global ID instead of creating a new one.
5. `MAX_AGE 90`, `LONG_TTL 300`, `N_INIT 3` bound how long an identity survives
   without observation.

The archived log shows 335 re-attachments against 354 losses and 34 new IDs across 723
events — all parsed from the real file, none generated.

---

## 7. Interaction duration (Module B)

### "How is an interaction event defined?"

Pairs of tracked persons whose centre distance, normalised by frame height, stays
below 0.12 for a contiguous run. A 5-frame window with a 0.6 majority ratio smooths
flicker, and the event ends after 4 grace frames of separation.

### "How is suspicion scored?"

`0.30·approach + 0.30·separation + 0.20·motion + 0.20·short_duration`, thresholded at
0.62, with a 1.6 s suspicious-duration reference. Every weight is a hand-set constant,
not learned.

### "What accuracy did it achieve?"

**Not measurable from the archive.** The metrics JSONs contain `NaN` for precision,
recall, F1, event accuracy and duration MAE, because the original pipeline only
computed them when a ground-truth CSV was supplied and none was. The app shows "not
available" and reports event counts instead.

---

## 8. Evaluation — historical vs live

### "What were the Module A results?"

From `accuracy_summary.json`, version v8, run `20260425_144055`:

| Metric | Value |
|---|---|
| Frame accuracy | 91.59% |
| Video accuracy | 93.18% (41 / 44 videos) |
| AUC validation | 0.9757 |
| AUC test | 0.76 |
| Confusion matrix | TN 116 · FP 64 · FN 10 · TP 690 |
| Derived precision | 0.915 |
| Derived recall | 0.986 |
| Derived specificity | 0.644 |

### "Why is the AUC gap important?"

Validation 0.9757 against test 0.76 is a **0.22 drop**. That is the model generalising
far worse than validation suggested — a classic overfitting signature on a small,
domain-shifted test set. It is displayed on the Performance page rather than hidden.

### "What does the confusion matrix tell you?"

690 true positives against only 116 true negatives. Specificity 0.644 versus recall
0.986 means the classifier is biased toward flagging normal activity as theft. In a
surveillance context that means many false alarms — an important operational
limitation.

### "Do you compute live accuracy?"

**No.** There is no ground truth for an uploaded video, so live accuracy is
uncomputable. The app reports model scores and rule firings and says explicitly that
these are not accuracy.

### "Is any historical number presented as a live result?"

Never. Historical records carry an amber badge, a banner and a separate execution-mode
field in every export. Live runs carry green and write `"execution_mode": "LIVE"` into
their JSON.

---

## 9. Engineering and scope

### "Why Streamlit?"

The requirement was a local, offline, Windows-friendly application that a single
examiner can launch without a build step. Streamlit gives a real Python-native UI with
no Node, no bundler, no server infrastructure. A React/Electron stack would have added
risk without adding evidential value.

### "How does it avoid freezing during a long video?"

Processing streams frame by frame with a progress callback updating real counters
(frames processed, elapsed, actual fps). Frame limits and stride are exposed. Errors
raise into a visible panel instead of hanging.

### "How do you handle CPU vs CUDA?"

`device_manager` resolves the device once: `CUDA_VISIBLE_DEVICES`-aware
`torch.cuda.is_available()` → `cuda:0` if present, else CPU, with an
`CCTV_VISION_DEVICE` override. fp16 is enabled only on CUDA. The header always shows the
device actually selected, read from the live state — never hardcoded.

### "How are generated videos made browser-playable?"

OpenCV's `mp4v` writes MPEG-4 Part 2, which browsers will not play. Frames are piped
to ffmpeg (`libx264`, `yuv420p`, `+faststart`) when a local binary is found —
`imageio-ffmpeg` ships one with the requirements. If ffmpeg is absent, the app falls
back to `mpv4` and **records that in the run summary** instead of claiming
compatibility.

### "What did you fix in the original code?"

Ten documented items in `REPOSITORY_AUDIT.md` §8. The four that affect output
integrity:

1. The trigger frame was appended twice → duplicate `frame_index` rows (visible in the
   archived Robbery020 JSON, where frame 6 appears twice).
2. Frame timestamps used `datetime.now()` (processing wall clock) instead of source
   video time.
3. Clips were written at a hardcoded 12 fps regardless of source fps → wrong playback
   speed.
4. A trailing open incident was saved without post-roll and without being flagged.

All four have regression tests.

### "Did you modify any original file?"

No. `git status` shows only the new `CCTV-Vision-AI/` directory; `git diff` against the
base commit is empty outside it, with no deletions. Checkpoints are referenced at their
original paths and never copied or overwritten.

### "Does it need internet?"

Only during `setup.bat`. Afterwards there is no network call — no cloud, no API, no
telemetry, no CDN. Fonts are system fonts, icons are text or CSS, and no remote assets
are referenced.

### "What is genuinely not finished?"

Three things, all documented: no raw demonstration footage (needs the user to supply
clean clips), Modules B and C are archived rather than live (missing runtime weights),
and the Windows scripts were written but not executed on Windows during this build.

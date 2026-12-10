# KNOWN LIMITATIONS

Honest, complete list of what this application does not do, cannot reproduce, or
cannot prove. Nothing here is a cosmetic caveat — each item is visible somewhere in
the interface.

---

## L1 — Isotonic calibration is unrecoverable

**Impact: high.**

The original V8 pipeline fitted one `sklearn.isotonic.IsotonicRegression` per domain
and then searched a per-domain threshold. The fitted regressors were created in memory
during the Kaggle session and were never serialised into `best_model.pth`, which
stores only `epoch`, `model_state_dict`, `val_acc` and `version`.

A repository-wide search for `*isotonic*`, `*calib*`, `*calibrat*`, `*threshold*`,
`*.pkl`, `*.joblib`, `*.pickle` returned **no fitted calibration object**. Only the
resulting threshold numbers survive, in `accuracy_summary.json`.

**Consequence:** the app runs **uncalibrated** — raw softmax compared against a
provisional threshold of 0.50. The historical thresholds (0.50 / 0.44 / 0.38) are
displayed as historical context only and are never applied to raw scores.

**What this invalidates:** the historical accuracy figures (91.59% frame, 93.18%
video) describe the calibrated pipeline. They do **not** describe this build. The UI
states this on the Module A page, the Performance page and the header indicator.

**What would fix it:** the original validation split plus the fitted regressors, or
re-fitting on that split. Neither is available without the Kaggle datasets, and
re-training or re-fitting was out of scope.

---

## L2 — No raw, unannotated source footage ships with the repository

**Impact: high for demonstration quality, none for correctness.**

Every video file in the repository is an **output** of the original pipelines, with
overlays already burned in:

| File | Origin |
|---|---|
| `Robbery020_incident_clip.mp4`, `SN_68_incident_clip.mp4`, `Stealing101_incident_clip.mp4` | V8 evidence capture output |
| `Burglary066_annotated.mp4`, `NS_26_annotated.mp4`, `SN_64_annotated.mp4` | Module B annotated output |
| `output (9).mp4` | Module C annotated output |

A scan for clips without an annotation marker returned zero results.

**Consequence:** running live inference on these files is genuine inference on
genuine pixels, but new detections are drawn on top of the earlier run's overlays. The
annotation in the output video is therefore a mix of old and new boxes, which is
confusing to look at even though each is individually honest.

**Mitigation in the app:** every repository clip is labelled as a historical annotated
output wherever it appears. The generated output video is always presented next to the
input so the difference is visible.

**What the user must supply:** one clean incident clip, one clean normal-activity clip
and one clean multi-person clip, placed in `CCTV-Vision-AI/samples/raw/`. The app will
pick them up through the upload control with no code change.

---

## L3 — Modules B and C cannot run live

**Impact: medium — reduces the demo from four live modules to two.**

- **Module B** expects a generic `yolov8n.pt` COCO weight that the original script
  downloaded at run time. No such weight ships with the repository.
- **Module C** needs a run-time COCO YOLO weight plus `torchreid`/OSNet for appearance
  embeddings. Neither is bundled.

Substituting a different detector or embedder would not be the same experiment and
would misrepresent the original work, so both modules are presented as complete
archived demonstrations instead.

**What is still fully available:** the annotated output videos, all event/frame CSVs,
the metrics JSONs (honestly showing NaN where no ground truth existed), the timeline
text and — for Module C — all 723 parsed log events with filtering, search and export.

---

## L4 — No ground truth for the historical Modules B and C

**Impact: medium.**

Every supervised metric in the archived Module B metrics files is `NaN`, because the
original pipeline only computed precision/recall/F1 when a ground-truth CSV was
supplied, and none was. Module C has no ground-truth identity file at all, so
re-attachment precision and recall cannot be computed.

**Consequence:** the app reports these as *not available*. It does not substitute zero
and does not invent a score. Event counts and the raw logs are shown instead.

---

## L5 — Zone violation alerts are heuristics, not accuracy

**Impact: high for interpretation.**

The Module D network is a single-class person detector. Everything that looks like a
"violation" comes from hand-written rules:

- fixed proportional ROI bands (ENTRY / CENTER / EXIT) that overlap by design;
- pairwise centre distance measured against `(box width / 2) × 1.5`;
- two motion triggers with hardcoded pixel-speed thresholds;
- a 60-frame alert-persistence window with EMA smoothing.

None of this was trained, and none of it was validated against labelled crime events.
The historical `accuracy_report.csv` shows alerts firing on NonSnatching and Crowded
clips too — the interface states this explicitly rather than presenting alert counts
as a detection rate.

**Also:** the victim/suspect labels are simply the two positions in a detected pair.
They are not identities and carry no evidential meaning. Tracker IDs are temporary
within-video integers that reset every run.

---

## L6 — Domain selection is manual

**Impact: medium.**

The original `get_domain()` inferred the dataset from Kaggle path substrings. Uploaded
files have no such path, so automatic inference is impossible. The user selects one of
three domain embeddings explicitly, and the fallback for unknown footage is domain 0.
The UI shows the selected domain in the run metadata and does **not** claim validated
automatic domain recognition.

---

## L7 — Validation/test AUC gap and class imbalance in Module A

**Impact: medium — a real property of the trained model.**

From the original report: validation AUC **0.9757**, test AUC **0.76** — a gap of
0.2177. The confusion matrix (TN 116, FP 64, FN 10, TP 690) gives precision 0.915,
recall 0.986, but specificity only 0.644: the classifier is biased toward flagging
normal activity as theft.

Both facts are displayed prominently on the Model Performance page. Neither is
smoothed over.

---

## L8 — Windows execution was not tested on the verification host

**Impact: medium — affects confidence in delivery.**

The build and all 292 tests ran on Linux. `setup.bat` and `run.bat` are written with
quoted paths, error checks at every step and interactive pause points, but they were
**not executed on Windows** during this build.

**Residual risks:** Python launcher resolution (`py -3.11` vs `python`), antivirus
interference with `pip install`, and path-length limits under deeply nested folders.
No Python package fails to provide a Windows 3.11 wheel — that was checked against PyPI
metadata for all 13 pins and is recorded in `WINDOWS_COMPATIBILITY.md`.

**Mitigation:** `setup.bat` runs `scripts/verify_environment.py` and refuses to declare
success unless both checkpoints load and execute. `run.bat` prints the environment
verification commands on failure. Run `setup.bat` once before the audit and confirm it
ends with `READY`.

---

## L9 — CUDA path not executed here

**Impact: low.**

The verification host has no GPU. Device selection is automatic and the CPU path is
fully tested. The CUDA path uses the identical code with `device='cuda'`; fp16 is only
enabled there. Force CPU on a GPU machine with `set CCTV_VISION_DEVICE=cpu` to compare.

---

## L10 — CPU performance is modest

**Impact: medium for demo pacing.**

On a 2-vCPU host:

| Module | Speed | Notes |
|---|---|---|
| Module A, video-level (24 frames, 3× TTA) | ~2.6 s | Fine for a live demo |
| Module A, full evidence capture | ~27 fps | Real time on this host |
| Module D at 1280×720, stride 1 | ~2.0 fps | Slow for long clips |
| Module D at 960×540, stride 2 | ~4.6 fps | Practical for demos |

The UI exposes frame stride and processing width for Module D. Both are disclosed in
the run notes and in the exported JSON, and the output video still contains every
source frame at the source frame rate.

---

## L11 — Measured limitations of the generated media

- Output video is H.264 / yuv420p / faststart **only when ffmpeg is available**
  (`imageio-ffmpeg` ships one with the requirements). Otherwise OpenCV writes mp4v and
  the run summary says so — the file may not play inline in a browser.
- Frames are resized to an even width/height for `yuv420p` compatibility.
- Module A evidence clips are resized to 640×480, matching the original capture loop,
  so they are not the source resolution.
- Module D output preserves the source frame rate but may be downscaled to the
  configured processing width.

---

## L12 — Scope boundaries

- **No retraining, fine-tuning or weight modification** of any original checkpoint.
- **No cloud services, paid APIs, authentication, databases or deployment
  infrastructure.**
- **No original repository file is modified.** The application lives entirely in
  `CCTV-Vision-AI/`; originals are referenced in place and never copied.
- **No live accuracy is computed.** There is no ground truth for uploaded videos, so
  the app reports scores and rule firings only.

---

## L13 — Python 3.11 is required, not merely preferred

**Impact: medium — a wrong interpreter stops the install early.**

Five pins (numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, pillow 13.0.0, streamlit
1.68.0) publish **no Python 3.10 wheels**. Python 3.12+ is untested because torch 2.3.1
has no cp312 wheels.

**Mitigation:** `setup.bat` hard-gates on 3.11 and prints an actionable message on any
other version, rather than failing minutes later inside pip. `scripts/verify_environment.py`
and System Diagnostics apply the same rule. See `WINDOWS_COMPATIBILITY.md` §1.

---

## L14 — Offline operation was proven by blocking sockets, not by unplugging the network

**Impact: low.**

Every weight is a local file and a static audit of 36 modules found no download
construct. Diagnostics additionally reloads both checkpoints with outbound sockets
blocked and records 0 blocked calls. That is a stricter test than disabling the adapter,
because an attempted connection is *recorded* rather than simply failing — but the
adapter was never physically disabled, and none of this ran on Windows.

**Mitigation:** after `setup.bat`, disable Wi-Fi on the audit laptop and open System
Diagnostics; the network-blocked check should still pass. Full method in
`RELOCATION_AND_OFFLINE.md`.

---

## L15 — The light theme was verified by inspection, not in a real browser

**Impact: low — cosmetic risk only.**

No browser is available in the verification environment: Playwright fails to download
Chromium (`ECONNRESET`) and no system browser is installed. The theme was therefore
verified structurally rather than visually:

* all 13 text colour pairings computed against WCAG AA (all pass, 4.97:1 worst case);
* every CSS rule parsed for balanced braces and no dark background declaration;
* the rendered page markup asserted for the correct badge classes, hero markup and the
  absence of dark Plotly templates;
* the live app was driven over HTTP through Streamlit's agent API, confirming the
  sidebar and Quick Launch navigate correctly in the running server.

What this cannot catch is purely visual: spacing, font rendering and shadow weight on
a specific display. Open the app once on the audit laptop and glance at each page.

---

## L16 — Video playback is fixed and measured, but not watched in a browser

**Impact: low–medium — the codec defect is genuinely fixed; the visual confirmation is
yours to make.**

The black-player symptom was reproduced at the file level and the cause is established,
not guessed: every video shipped with the repository is **MPEG-4 Part 2 (`mpeg4`,
yuv420p)**, which Chromium and Edge cannot decode. OpenCV reads it perfectly, which is
why the defect survived earlier checks — *decoding success was never evidence of browser
playability.*

`core/video_preview.py` probes each source with ffmpeg, passes H.264 through untouched and
converts everything else to H.264 + yuv420p + faststart, caching by content identity under
the ignored `outputs/_preview_cache/`. On a real 57.6 MB repository clip: source unchanged
at 57,565,119 B, preview 15.4 MB, conversion 7 s, cached reload **0.031 s**, `moov` atom
verified ahead of `mdat` by reading the file header.

What could not be done here is the last step — watching it play. No browser can be
installed in the verification environment, so nobody has yet seen a frame rendered in
Chromium. `TEST_REPORT.md` §8a is the short manual checklist for that.

**Not claimed:** that playback has been visually confirmed. **Claimed:** that the files are
now in a container and codec a browser can play, verified by re-probing the output.

---

## L17 — A converted preview is never the inference input

**Impact: none on results — stated so an examiner does not have to take it on trust.**

Preview conversion exists only for display. The model always receives the original file
path; a converted preview is written to `outputs/_preview_cache/` and is only ever handed
to `st.video`. Two tests enforce this: the source file's size and mtime are compared
before and after `prepare()`, and an already-compatible H.264 clip is asserted to come back
as the *same path* with no re-encode.

---

## L18 — Privacy sanitisation covers presentation, not the historical originals

**Impact: none on data integrity.**

Absolute paths are removed from what the application displays and exports:
`core/privacy.py` reduces them to repository-relative form and redacts the interpreter, the
FFmpeg binary, home directories, usernames and processor brand strings. A scan of all nine
rendered pages for eight leak patterns returns zero hits, and that scan is a test.

What was deliberately **not** done is rewriting the historical JSON/CSV files on disk. They
are original internship artefacts; the brief required them preserved. Their metadata still
contains the absolute paths recorded at the time, and it is sanitised at the point of
display. Anyone opening those files directly, outside the application, will see the old
paths.

---

## L19 — The case archive has a soft size ceiling

**Impact: low, and now visible instead of silent.**

A whole-case ZIP is capped at 400 MB so a download cannot exhaust the browser. Exceeding
the ceiling no longer truncates the archive quietly: files that do not fit are listed with
the reason `exceeds archive size limit` in the in-archive `EXPORT_MANIFEST.txt`, and the UI
raises a **Partial export** warning naming each one. A case whose evidence exceeds 400 MB
therefore needs its exports taken individually.

---

## L20 — Module D recall on steep overhead footage is genuinely weak

**Impact: HIGH for detection quality. This is a model limitation, not a bug.**

Robbery020 is an almost straight-down camera view. Sweeping the full 3841-frame
clip at confidence 0.10, the detector finds a person in **60 of 96 sampled frames**
— it does work on this footage, but confidence is often marginal. Measured:

| Frame | Person visible | Max confidence |
|---|---|---|
| 60 | no | — |
| 240 | yes | **0.506** |
| 300 | yes | 0.419 |
| 480 | yes | 0.484 |
| 600 | yes | **0.120** |

At frame 600 a person is plainly visible and the model scores 0.12, below the
0.25 operating threshold. Lowering the threshold to 0.10 recovers that frame but
is not done by default, because it would also admit false positives elsewhere and
mask the real limitation. **No threshold was changed to force detections.**

The checkpoint was trained on street-level CCTV. A top-down view is a genuine
domain shift, and the honest statement is that this detector under-performs on
this camera angle. Nothing here is fixed by the counting correction: the counting
defect was real and separate, and both are documented.

---

## L21 — The tracker assigns IDs later than the detector fires

**Impact: medium — explained in the UI, not hidden.**

With the shipped BoT-SORT settings (`track_high_thresh: 0.25`,
`new_track_thresh: 0.25`), a detection at confidence 0.24 is a real network
output that the tracker will never associate. Ultralytics then leaves
`boxes.id` as `None`, and its callback replaces the result's boxes with the
(tracked) subset. On the first sighting of a person the tracker commonly returns
nothing at all, so `boxes.id` is `None` for a frame that genuinely contains
someone — verified at frame 294 of Robbery020 (detection confidence 0.27, no ID).

These settings were **not** modified: changing them would alter tracking
behaviour the brief requires preserved. Instead the pipeline now:
counts raw and tracked detections separately, draws the untracked ones as dashed
`UNTRACKED` boxes with their real confidence, and keeps every untracked detection
out of the temporal rules, which need identities to compare people over time.

---

## L22 — Ultralytics leaves tracker callbacks on the model

**Impact: low now, but it silently invalidates "raw" counts if ignored.**

`register_tracker()` attaches `on_predict_start` and
`on_predict_postprocess_end` callbacks to the **model object**, and they persist
after `track()` returns. A later `predict()` on the same cached model therefore
runs the tracker too and comes back with `boxes.id` populated — measured
directly, and pinned by a regression test. Any code that needs untouched detector
output must call `strip_tracker_callbacks()` first; the diagnostics module does.

A related trap: setting `model.predictor = None` to "reset" causes Ultralytics to
re-register the tracker on every subsequent call. Several stacked tracker
callbacks then post-process each frame repeatedly, producing **duplicate boxes for
one person** and inflating the ID counter. `reset_tracker()` therefore resets the
tracker instances without discarding the predictor, and deduplicates any
callbacks it finds. The dedupe keys on the underlying function's
`__module__.__qualname__`, not the callback's repr, because the tracker
registration is a `functools.partial` whose repr differs per instance.

**Callback ordering is not guaranteed by `add_callback`.** Because those tracker
callbacks are still present when a second run starts, appending the pre-tracker
capture hook would place it *behind* the tracker — the hook would then read
results the tracker had already rewritten, so "raw" counts would silently equal
tracked counts from run 2 onward. Measured hook positions with a plain append:
`[1, 2, 2, 2]` across four runs. The hook is therefore inserted at index 0, giving
`[0, 0, 0, 0]`. Detaching must happen in a `finally` block, or a cancelled or
failed run leaves the hook attached for the next run.

---

## L23 — `frames_processed` is relative to the start offset, not a source index

**Impact: low, but the two numbers must not be confused.**

A run beginning at a start timestamp decodes only part of the source file. The
report distinguishes them explicitly: `frames_processed` counts only the frames
this run decoded (140 for a 140-frame run), while `start_frame` / `end_frame` and
`analysis_window.first_source_frame` carry the **absolute** source indices
(1801 → 1940 for a run from 150 s at 12 fps). Processing FPS and progress are
derived from the relative count; evidence timestamps use the absolute index.

Before this distinction was made, a 140-frame run from 150 s reported 1801 frames
processed and an FPS figure roughly 13× too high.

---

## L24 — The Module A classifier saturates and raises false incidents

**Impact: high — this is the reason a suspected incident can appear on an empty room.**

Measured directly on this host. A verified-empty frame of `Burglary066` (frame 1 of an
empty laundromat) scores **0.9954**. Inputs containing no scene content at all score
almost as high:

| Input | Raw P(suspected) |
|---|---|
| Pure black | 0.928 |
| Pure white | 0.813 |
| Mid grey | 0.790 |
| Uniform noise | 1.000 |

Sampled across the archived clips, Burglary066 never leaves 0.992–0.999 and SN_64
never leaves 0.872–0.934 — both 100 % above the 0.50 threshold. Only NS_26 (0.025–
0.111) behaves like a discriminator.

The mechanism is a large constant bias on the positive class: scaling a real
empty-room tensor to zero only moves the score from 0.995 to 0.824. The original
pipeline masked this with a **fitted isotonic calibrator** that was never saved (see
L1). Without it, the raw softmax is not usable as a probability on this footage, and
the temporal vote cannot help because every frame in the window is positive.
Narrowing the vote window or raising the threshold was **not** done: that would be
tuning to the test clip, and it would not fix a score that cannot separate the classes.

**What the application now does about it:** every run computes the score distribution
of the frames it actually analysed and emits a `saturation_warning` plus a run note
when the standard deviation is below 0.02. The UI states, next to the alert, that a
near-constant score cannot distinguish an empty room from an incident and that the
alert should be treated as a possible false positive. The original confusion matrix
(116 TN / 64 FP / 10 FN / 690 TP, ≈36 % of normal validation frames labelled positive)
is quoted at the same point.

**What would fix it:** the original validation split plus the fitted isotonic
regressors, or retraining with the saturation-aware loss that produced the val_acc
0.939 figure. Neither is possible here: no ground truth ships with the repository and
retraining is out of scope.

---

## L25 — Module A frame indexing and truncation are now explicit

**Impact: low, now that the three moments are named separately.**

A suspected-incident episode involves three distinct frames, and conflating them made
a 366-byte report misleading:

* `start_frame` — first frame of the evidence buffer (earliest pre-roll),
* `trigger_frame` — the frame whose score satisfied the rule. **This is the primary
  evidence thumbnail**, and it is also the first key frame,
* `end_frame` — where the episode or the analysis stopped.

A user frame limit and a genuine end-of-video also used to share one `truncated` flag.
They are now `truncation_reason ∈ {frame_limit, video_end, cancelled}`, and
`truncated_at_video_end` is false when a limit stopped the run.

Frame 1 is at source time 0.000 s. The original used `frame_index / fps` on a 1-based
counter, which placed frame 1 at 0.0333 s and made every reported timestamp one frame
late relative to what a player seeks to.

---

## L26 — Module B has no ground truth, so it has no accuracy

**Impact: medium — the module cannot report precision, recall, F1 or MAE.**

`gt_csv_used` is `null` in all three archived `metrics_summary.json` files, so the
original pipeline left every supervised metric as `NaN`. The repository contains no
per-event ground-truth CSV to recompute them from.

The page therefore reports six **descriptive** values computed from the archived CSVs
(event count, mean and longest duration, high-suspicion count, frame-report rows,
ground-truth availability) and keeps the five `NaN` metrics in a clearly labelled
expander, printed as `unavailable (NaN)`. Synthesising a supervised score from
unlabelled data would be fabrication and is not done.

---

## Summary for an examiner

| Question | Honest answer |
|---|---|
| Are both checkpoints real and executed? | Yes — strict load plus forward pass, hashes recorded |
| Is any result fabricated? | No — every LIVE number comes from inference just executed |
| Is Module A calibrated? | No — the calibrators were never saved; documented and labelled |
| Are B and C live? | No — missing runtime weights; archived demonstrations |
| Is the demo footage raw? | No — all repository clips are annotated outputs; supply clean clips |
| Was Windows tested? | No — scripts are provided and self-verifying, but untested on Windows here |
| Does it work offline? | Yes — 36/36 modules clean, checkpoint load with sockets blocked, 0 blocked calls |
| Does it survive being moved to a pendrive? | Yes — paths stored repository-relative; verified by renaming the tree twice |
| Do the Quick Launch buttons work? | Yes — callbacks set page *and* sidebar before render; all 4 verified live |
| Is the light theme accessible? | Text yes — all 13 pairings meet WCAG AA; verified structurally, not in a browser |
| Do repository videos play in a browser now? | Yes — they are converted to H.264/yuv420p/faststart on demand; verified by re-probing the output, not by watching a player |
| Does Module D detect people reliably? | Yes at normal distances; **weakly on steep overhead views** — measured 0.12–0.51 confidence on Robbery020 |
| Does a zero count mean the code is broken? | No — raw vs tracked vs untracked are now reported separately, with the analysis window stated |
| Can a suspected incident appear on an empty room? | Yes — the Module A classifier saturates (empty frame scores 0.995); measured, disclosed in the UI and in every report |
| Does the app claim a theft occurred? | No — overlays and reports say "suspected incident", and state that it is not a legal finding |
| Is a frame limit ever reported as the video ending? | No — `truncation_reason` separates `frame_limit` from `video_end` |
| Do Module B's cards show fake accuracy? | No — six descriptive values from real CSVs; the five supervised metrics are in an expander as unavailable |
| Do the per-detection records match the totals? | Yes — each record carries its genuine tracker ID or `null`, and the records reconcile with the aggregates frame by frame |
| Were detection thresholds lowered to force results? | No — the tracker config and thresholds are original and are displayed |
| Is personal information exposed on screen? | No — zero hits across all nine pages for paths, username, interpreter, FFmpeg binary and CPU brand |
| Can a case export silently lose files? | No — the ZIP carries a manifest and the UI flags partial exports |
| Are Modules B and C shown as live? | No — badged Historical on Overview, as they are |
| Is any historical number presented as live? | Never — LIVE and HISTORICAL are separated everywhere |

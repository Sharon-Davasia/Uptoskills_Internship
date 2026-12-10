# TEST REPORT — CCTV Vision AI

**Executed:** 2026-12-09 (final re-run 14:2x)
**Host:** Linux (Debian), Python 3.11.2, 2 vCPU, 3.8 GB RAM, **no CUDA device**
**PyTorch:** 2.3.1+cu121 (CUDA build, running on CPU) · **Ultralytics:** 8.4.53 · **OpenCV:** 5.1.0
**Source samples:** repository videos (all annotated historical outputs — see limitation L2)

Every result below was produced by running the command shown. Nothing is asserted
without execution. Tests that could not run on this host are listed explicitly in
§6 as **NOT EXECUTED**.

---

## 1. Headline results

| Suite | Tests | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| `test_checkpoint_loading.py` | 12 | 12 | 0 | 0 |
| `test_preprocessing.py` | 9 | 9 | 0 | 0 |
| `test_inference.py` | 20 | 20 | 0 | 0 |
| `test_video_processing.py` | 18 | 18 | 0 | 0 |
| `test_report_generation.py` | 27 | 27 | 0 | 0 |
| `test_app_interaction.py` | 13 | 13 | 0 | 0 |
| `test_portability.py` | 31 | 31 | 0 | 0 |
| `test_ui_navigation.py` | 31 | 31 | 0 | 0 |
| `test_runtime_acceptance.py` | 71 | 71 | 0 | 0 |
| `test_zone_detection_correctness.py` | 21 | 21 | 0 | 0 |
| `test_zone_frame_accounting_and_callbacks.py` | 16 | 16 | 0 | 0 |
| `test_final_acceptance_corrections.py` | 23 | 23 | 0 | 0 |
| **Total** | **292** | **292** | **0** | **0** |

```
$ python -m pytest tests/ -q
292 passed in 535.18s
```

The 31 tests in `test_portability.py` were added in the final pass and cover what had
no coverage before: portable path storage, dead-absolute re-anchoring, the absence of
`taskkill` from the launcher, a `127.0.0.1`-only bind, pure-ASCII batch files, that
every `call :label` in both scripts has a matching label, that `setup.bat` preserves a
full candidate such as `py -3.11` instead of truncating it to `py`, and that the
OpenCV name printed by `verify_environment.py` matches `requirements.txt`. They are
described in `RELOCATION_AND_OFFLINE.md`.

### Defects found in the final pass

| # | Defect | Evidence | Fix |
|---|---|---|---|
| 3 | Reports stored **absolute** paths, so any copy of the folder broke every clip, key frame and download link | A real run inside `/tmp/relotest` wrote `/tmp/relotest/CCTV-Vision-AI/outputs/...` | `config.portable()` / `resolve_portable()`; all writers portabilised; readers re-anchor dead absolutes |
| 4 | `run.bat` force-killed whatever was on port 8501 (`taskkill /PID … /F`) | Code inspection | Rewritten to pick a free port in `8501..8520`; nothing is terminated |
| 5 | `requirements.txt` pinned only `opencv-python-headless`, but `ultralytics 8.4.53` declares `opencv-python>=4.6.0` | PyPI metadata | Switched to `opencv-python==5.1.0.95`, one `cv2` build |
| 6 | `setup.bat` accepted Python ≥3.10, but numpy/pandas/pillow/scikit-learn/streamlit publish no 3.10 wheels | PyPI `requires_python` | Hard gate on 3.11, with an actionable message on 3.10 |
| 7 | Frame stride silently changed the temporal alert rules while the UI described it as a speed setting only | Code review | `stride_semantics()` in the run summary plus an amber warning in the UI when stride > 1 |
| 8 | Calibration, CVSS-style "download" constructs and `AutoUpdate` were unverified claims | Static audit | `core/offline_guard.py`, 3 new diagnostics checks, checkpoint load with sockets blocked |
| 9 | `setup.bat`'s `:try_python` used `%~1`, so `call :try_python py -3.11` dropped `-3.11` and probed the *default* interpreter — defeating the 3.11 gate | Argument-expansion review | `%*` throughout the subroutine, in both the probe and `set "PY_CMD=%*"`; regression test fails against the old form |
| 10 | `verify_environment.py` printed `opencv-python-headless`, a build `requirements.txt` no longer installs | Code inspection | Label corrected to `opencv-python`; both names now pinned by a test |
| 11 | **Quick Launch buttons did nothing.** The click set `page` then called `st.rerun()`, but `nav_radio` still held the old value and the next render wrote it back over `page` | Driving all four buttons under `AppTest`: the page stayed on Overview | Navigation moved into `on_click` callbacks that set both keys before the widgets render; 4 regression tests fail against the old code |
| 12 | **Modules B and C badged "Live"** on Overview, keyed off the *other* modules' checkpoints | Markup inspection of the rendered cards | Badge now derives from the module's own mode: A/D Live-if-verified, B/C Historical |
| 13 | **Evidence and Zone exports vanished** after the portability change: `output_dir`/`run_dir` are stored repository-relative, so `Path(...)` pointed at a doubled path | Clicking Run in both modes: zero download buttons, files present on disk | Readers resolve through `config.resolve_portable()` before touching the filesystem |
| 14 | **Zone results page crashed** with `Invalid value ... 'color' property ... 'theme.BORDER'` — a theme token left inside a non-f string by the light-theme migration | Live run producing 32 alerts reached the timeline chart | Token corrected; a static AST test now rejects any `theme.*` inside a plain string |

### Defects found by testing, and fixed

Testing every page by driving its widgets — not just importing it — surfaced two real
runtime bugs that a render-only check had missed:

| # | Defect | Symptom | Fix |
|---|---|---|---|
| 1 | Pages received `DeviceInfo` and passed it where a `torch.device` was required | Clicking **Run Analysis** raised `TypeError: to() received an invalid combination of arguments` — the live pipeline could not start from the UI at all | Pages now unwrap `device_info.device` before calling inference; `device_info.label` is used for display |
| 2 | Zone result panel passed a bare filename to `st.video` | `MediaFileStorageError: Error opening 'output (9).mp4'` — the whole page failed after a successful detection | `ZoneRunResult` now carries `source_video_path` (absolute); the panel resolves and existence-checks it before rendering |

Both now have regression tests (`test_app_interaction.py`). This is why the test suite
drives buttons and selects real files rather than only asserting that a page renders.

---

## 2. Checkpoint tests

| Test | Method | Result |
|---|---|---|
| Module A file exists and is plausible | file size > 1 MB | PASS (19.85 MB) |
| Module D file exists and is plausible | file size > 1 MB | PASS (52.28 MB) |
| Neither is a Git LFS pointer | first 64 bytes scanned for `git-lfs` | PASS |
| Module A SHA-256 matches registry | recomputed and compared | PASS `24f65552…0fcd` |
| Module D SHA-256 matches registry | recomputed and compared | PASS `d7695d0f…7f15` |
| Module A metadata keys present | `epoch/model_state_dict/val_acc/version` | PASS, `version == 'v8'` |
| **Module A strict state-dict load** | `load_state_dict(..., strict=True)` | **PASS** — 0 missing, 0 unexpected |
| Module A forward pass | `(2,3,224,224)` + domain ids | PASS — output `(2,2)`, finite, 75.8 ms |
| Module A architecture dimensions | inspect `cls` / `dom_cls` / `dom_scale` layers | PASS — `[(1280,384),(384,128),(128,2)]`, `[(1280,256),(256,3)]`, `(3,1280)` |
| Module D class mapping | `nc`, `names`, `classes=[0]` validity | PASS — `nc=1`, `{0:'person'}` |
| Module D forward pass | `predict()` on a synthetic frame | PASS |
| Registry self-consistency | both entries verified, hashes 64 chars | PASS |

---

## 3. Preprocessing tests

| Test | Result |
|---|---|
| ImageNet constants match the original source | PASS — mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`, size 224 |
| BGR→RGB channel order correct | PASS — a blue BGR frame lands in RGB index 2 |
| Base transform output `(3,224,224)` float32 | PASS |
| Normalisation arithmetic correct | PASS — pixel 128 maps within 0.05 of the expected value |
| Centre-crop transform output `(3,224,224)` | PASS |
| TTA returns exactly 3 variants | PASS |
| TTA variant 2 is a true horizontal mirror | PASS — block moves from left to right |
| TTA is deterministic across calls | PASS — bit-identical tensors |
| Batch stacking | PASS — `(3,3,224,224)` |

---

## 4. Inference tests

### Scoring primitives
| Test | Result |
|---|---|
| 10% trimmed mean drops tails correctly | PASS — `0.875` for the constructed case |
| Trimmed mean handles lists of length 1 and 2 | PASS |
| Temporal vote requires the configured count in a 6-frame window | PASS — 4 votes fails, 5 passes |
| Vote impossible on videos shorter than the requirement | PASS |
| Constants match source (`VOTE_REQUIRED`, window, margins, flow weight) | PASS |
| Optical-flow score within `[0,1]` on a real video | PASS |
| Flow score returns 0.5 on an unreadable file | PASS |

### Model behaviour
| Test | Result |
|---|---|
| Softmax rows sum to 1, all values finite | PASS |
| Domain embeddings differ from one another after training | PASS |
| Domain id changes the extracted feature | PASS |
| `eval()` disables dropout — repeated calls identical | PASS |
| Video-level inference on a real file (6 frames) | PASS — fused = 0.8·CNN + 0.2·flow exactly |
| Video-level inference raises `ValueError` on corrupt input | PASS |
| Calibration reports "uncalibrated", `is_calibrated == False` | PASS |
| Provisional threshold blocks historical thresholds from being applied | PASS — all three domains resolve to 0.50 |
| Calibration search does not match its own source file | PASS — returns `[]` |

### Zone logic
| Test | Result |
|---|---|
| `zone_for_point` first-match-wins in overlapping bands | PASS — x=320 → ENTRY, x=500 → CENTER, x=900 → EXIT |
| `TrackInterpolator` fills a short gap | PASS |
| `PersonZoneTracker` emits ENTRY then MOVE across zones | PASS |
| `AlertPersistenceManager` holds for N frames then clears | PASS |
| `TemporalZoneViolationDetector` honours its `window` argument | PASS (regression test for the original bug) |
| Stationary distant pair produces no violation | PASS |

---

## 5. Video and output tests

| Test | Method | Result |
|---|---|---|
| Probe a real video | metadata read | PASS |
| Probe a missing path | error surfaced | PASS |
| Probe a 0-byte file | "File is empty" | PASS |
| Probe a corrupt file | decoded failure surfaced | PASS |
| Writer produces a decodable file | 24 frames written and re-read | PASS — 24 frames, fps 12 |
| Writer reports its encoder honestly | `libx264` when ffmpeg present | PASS — `browser_compatible = True` |
| Contact sheet generation | 5 frames → JPEG | PASS |
| **Evidence capture writes valid outputs** | 40 frames | PASS — `frame_scores.csv`, `run_summary.json`, LIVE tag |
| Frame indices unique and monotonic | 40-frame run | PASS — 40 rows, 40 unique, sorted |
| **Incident frame indices unique** (original bug regression) | duplicate scan in incident JSON | PASS |
| Timestamps derived from source fps | `frame_index / fps` within 0.01 s | PASS |
| **Clip fps matches source fps** (original bug regression) | probe written clip | PASS — 30.0 vs 30.0 |
| CSV structure and columns | 7 expected fields | PASS |
| Key-frame flag count 1–5 and files exist on disk | PASS |
| **Short run creates no fabricated incident** | 1 frame processed | PASS — 0 incidents |
| **Zone pipeline runs and exports** | 12 frames, stride 2 | PASS — 7 analysed (frame 1 + evens), CSVs + JSON |
| **Tracking state resets between runs** | two identical 8-frame runs | PASS — identical IDs and alert counts |
| Annotated video decodable | re-probe | PASS |

### End-to-end smoke test (outside Streamlit)

```
$ python scripts/smoke_test.py --frames 30
```

| Check | Result |
|---|---|
| Module A checkpoint verified | PASS |
| 30/30 frames processed | PASS — 26.6 fps on CPU |
| `frame_scores.csv` / `run_summary.json` written | PASS |
| Summary tagged LIVE, calibration mode recorded | PASS |
| 30 rows, 30 unique, monotonic, all scores in [0,1] | PASS |
| Incident clip + 5 key frames written | PASS |
| Incident frame indices unique | PASS |
| Timestamps match source fps | PASS |
| Clip decodable 640×480 @ 30 fps | PASS |
| Module D checkpoint verified | PASS |
| 30/30 frames processed | PASS — 2.0 fps on CPU |
| `alerts.csv`, `grouped_incidents.csv`, run summary written | PASS |
| Annotated video written, decodable, H.264 | PASS |
| Summary tagged LIVE with heuristic disclaimer | PASS |
| Corrupt file rejected | PASS |

**Result: ALL CHECKS PASSED.**

---

## 6. Application tests

| Test | Result |
|---|---|
| All 9 pages render without an exception (`AppTest`) | PASS — parametrised over every page |
| Navigation state switches pages | PASS |
| Overview reads live checkpoint status | PASS — 2/2 verified |
| Evidence page loads the checkpoint, shows calibration warning | PASS |
| Zone page shows checkpoint metadata and rule disclosure | PASS |
| Module B page renders archived case data | PASS — 3 cases |
| Module C page parses and renders 723 log events | PASS |
| Model Performance reads `accuracy_summary.json` dynamically | PASS — 91.59% / 93.18% / AUC 0.76 |
| Performance derives precision/recall/F1 from the stored CM | PASS |
| Evidence Explorer lists both historical and live records | PASS |
| Documentation page renders all tabs | PASS |
| Diagnostics self-test executes | PASS — see §7 |
| Report downloads produce non-empty bytes | PASS (exercised in the smoke test) |
| Run button hidden until an input is chosen | PASS — nothing can be run against nothing |
| Clicking **Run Analysis** completes inference and renders the verdict panel | PASS — verdict THEFT, fused 0.681, CNN 0.816, flow 0.141, vote PASS |
| Clicking **Run Detection** completes detection and renders statistics | PASS — 20 frames, 3 alerts, 8.7 fps |
| Zone result exposes an absolute source path | PASS (regression test for defect #2) |
| Diagnostics self-test button executes from the UI | PASS — both checkpoints load |
| Every page renders substantive content (>1500 chars) | PASS |

---

## 7. Diagnostics self-test result

```
$ python -c "from modules.diagnostics import run_diagnostics_suite; run_diagnostics_suite()"
34 checks: 32 ok, 2 informational, 0 defects
```

The two non-passing entries are **environment facts, not defects**, and are tagged
`informational` in the UI so they are not counted as failures:

| Check | Observed | Classification |
|---|---|---|
| CUDA available | 0 devices (torch CPU run) | Environment fact — CPU inference is the supported fallback |
| Calibration artefacts | none found | Documented limitation — runs uncalibrated by design |

Everything else passed, including: both checkpoints loading, both forward passes,
inference on real tensors, decoding three repository videos, rejecting a deliberately
corrupted file, and **both checkpoints loading with all outbound sockets blocked**
(0 blocked calls attempted — see `RELOCATION_AND_OFFLINE.md`).

Three offline checks were added in the final pass, taking diagnostics from 31 to 34:
a static scan of the inference code for download constructs, a scan of the run log for
evidence a download was attempted, and the socket-blocked checkpoint load.

---

## 7a. Windows runtime, playback, privacy and UI acceptance pass

The final correction pass added `tests/test_runtime_acceptance.py` — **71 tests** that
cover the ten sections of the acceptance brief. Every one observes a real outcome
rather than asserting that something was configured.

### Dependency interoperability (executed, not imported)

| Check | What is actually done | Result |
|---|---|---|
| NumPy → PyTorch | `torch.from_numpy` on a `(2,3,4)` float32 array; shape, dtype and shared-memory aliasing asserted | pass |
| PyTorch → NumPy | `torch.linspace(0,1,16).numpy()` compared element-wise | pass |
| Pandas → PyArrow | `pa.Table.from_pandas` then `to_pandas`, values compared | pass |
| NumPy line | asserts the **1.x** major version, because NumPy 2.x is what breaks the PyArrow 19 / Pandas 2.2 pairing | pass |

The same four conversions run inside **System Diagnostics** on demand, so the check is
visible in the product and not only in the test suite.

### Playback root cause, measured

`ffprobe` was run against every clip the application can play.

| Clip | Codec | Browser-native |
|---|---|---|
| `incident_01.mp4` (generated) | h264 | **yes** |
| `annotated.mp4` (generated) | h264 | **yes** |
| `Robbery020_incident_clip.mp4` (repository) | mpeg4 / yuv420p | **no** |
| `SN_68_incident_clip.mp4` (repository) | mpeg4 / yuv420p | **no** |
| `Stealing101_incident_clip.mp4` (repository) | mpeg4 / yuv420p | **no** |
| `Burglary066_annotated.mp4` (repository) | mpeg4 / yuv420p | **no** |
| `NS_26_annotated.mp4` (repository) | mpeg4 / yuv420p | **no** |

Encoding was therefore *not* the defect: the repository deliberately ships MPEG-4 Part 2,
which Chromium and Edge cannot decode, so `st.video` painted a black box at 0:00 while
OpenCV decoded the file happily. `core/video_preview.py` probes each source and converts
only what needs it.

Verified on a real 57.6 MB repository clip: source `mpeg4/yuv420p` 834×388 57.2 s
(57,565,119 B, unchanged) → preview `h264/yuv420p` 834×388 57.2 s (15.4 MB), **moov atom
before mdat** (faststart confirmed by reading the file header), conversion 7 s, second
`prepare()` served from cache in **0.031 s**. An already-H.264 generated clip is passed
through with no re-encode and the exact same path is returned.

### Live inference re-verified through the new players

| Workflow | Result |
|---|---|
| Zone Violation Detection, `Burglary066_annotated` (683 s) | no `Page error` / `Run error`; **3 video players**; exports `Raw alerts CSV`, `Grouped incidents CSV`, `Full run JSON`, `annotated.mp4 (1.3 MB)` |
| Evidence Capture, fast mode, `SN_68_incident_clip` | no error callouts; 1 player, 2 charts; verdict reads **SUSPECTED THEFT**; uncalibrated-score warning shown |
| Evidence Capture, full capture, `SN_68_incident_clip` | no error callouts; honest zero-incident path; 5 report downloads |

Chart specs were read back out of the rendered Plotly payloads:

* timeline annotations: `trigger 0.50` **and** `decision 0.58` (threshold and decision
  boundary drawn separately), y-range `[0, 1.08]` so values at 1.0 are not clipped;
* composition chart traces: `raw component score` + `weighted contribution`, x-range
  `[0, 1.12]`. The weighted CNN bar is `0.8 × 0.979 = 0.783`, the flow bar
  `0.2 × 0.144 = 0.029`, fused `0.812` — the documented arithmetic, unchanged.

### Privacy

`core/privacy.py` reduces absolute paths to repository-relative form, redacts the
interpreter, the FFmpeg binary, home directories and usernames, and collapses processor
brand strings to a logical core count. It is applied to the diagnostics tables, the
application log view, the page-error path, device names and the Evidence Explorer's raw
JSON.

A scan of **all nine pages** for `/home/user`, `/tmp/venv`, `Uptoskills_Internship/`,
`C:\Users`, `Python311`, `imageio_ffmpeg/binaries`, and the Intel/AMD/Ryzen brand strings
returns **zero hits**. That scan is itself a parametrised test.

`modules/diagnostics.py` previously ran `_import_version("scikit-learn")`, which can never
succeed because the importable module is `sklearn`; it now imports `sklearn` and reports
the real outcome for every one of twelve libraries. Tautologies were removed:
`add(..., True, ...)` remains only for two measurement rows, both flagged
`informational=True`.

Live self-test after the fixes: **48 checks, 46 pass, 2 informational environment facts,
0 defects**.

### Evidence Explorer export

`_zip_case` previously filtered a fixed suffix allow-list that **excluded `.mp4`**, and
`break`-ed out of the loop past 120 MB without saying so. It now:

* includes video, images, CSV, JSON and documentation;
* never walks outside the selected case folder (a sibling case is proven absent by test);
* writes an `EXPORT_MANIFEST.txt` **inside** the archive listing every included file and
  every exclusion with its reason;
* returns a report, and the UI renders a **Partial export** warning naming each excluded
  file, so a partial archive can never look complete.

Verified on a synthetic case: `clip.mp4`, `frame_001.jpg`, `scores.csv`, `run.json` and
`notes.txt` included; `.DS_Store`, a zero-byte log and an unsupported `.bin` listed as
exclusions in the manifest.

### UI

The button defect was the global prose rule `p, li, .stMarkdown p …` setting
`color: var(--text-soft)`. Streamlit renders a button caption as a `<p>` *inside* the
`<button>`, so primary buttons got grey text on blue. The prose rule is now scoped to
markdown containers, and the button block pins the colour on the element **and** on every
nested text node, with explicit `:hover`, `:active`, `:focus-visible` and `:disabled`
states. Contrast is asserted numerically: white on `#2563B5` is **5.95:1**.

`human_size()` no longer renders a valid small file as `0 KB`: sizes below 1 KB are shown
in bytes (`300 B`), and a non-zero value that would round to zero shows `<0.1 KB`.

## 7b. Zone Violation Detection — detection and tracking correctness

Reported symptom on Windows: the module processed Robbery020 and showed **zero
persons, zero track IDs, zero alerts** while people were visible in later frames.
Two independent defects were confirmed, and one of them means part of the reported
zero was *correct*.

### Reproduction: what the model actually returns

`ffprobe` on the clip: 640×480, 12 fps, 3841 frames (320 s). Frames were fed
directly to the loaded checkpoint (`model.predict`, conf 0.25, imgsz 640,
classes=[0]) with no pipeline code involved:

| Frame (t) | Detections at 0.25 | Note |
|---|---|---|
| 1 (0.0 s) | 0 | empty corridor |
| 30 (2.5 s) | 0 | empty corridor |
| 60 (5.0 s) | 0 | empty corridor |
| 90 (7.5 s) | 0 | empty corridor |
| 120 (9.9 s) | 0 | empty corridor |

Sweeping all 3841 frames at conf 0.10, sampling every 40th frame: **60 of 96
sampled frames contain a detectable person**, from frame 240 onward. So a
120-frame limit from frame 1 analyses an empty room — the zero count was *correct
for that segment*. That is the first finding: the analysis window, not the model,
was the primary reason nothing was seen.

### Defect 1 — counting (confirmed by direct measurement)

Running `model.track(persist=True)` on frames 290–300:

| Frame | Boxes returned | `boxes.id` | Tracker output |
|---|---|---|---|
| 294 | 1 @ conf **0.27** | **None** | nothing |
| 295 | 1 @ 0.318 | `[3]` | 1 track |

The old code read boxes **only** when `boxes.id is not None`, then recorded
`len(tracks)` as the person count. Frame 294 — a real person at 0.27 — was
discarded entirely, and the remaining frames were recorded as *tracked* counts
rather than detections. Two separate quantities had been collapsed into one.

Mechanism, from the installed ultralytics 8.4.53 source
(`trackers/track.py: on_predict_postprocess_end`): the callback replaces the
result's boxes with tracker output, and when the tracker returns nothing the
result keeps the **raw** boxes, whose `id` is `None`. So `boxes.id is None` means
*"the tracker had nothing to say this frame"*, not *"nothing was detected"*.

### Defect 2 — tracker lifecycle

`model.predictor = None` to force a reset causes ultralytics to re-register its
tracker callbacks on every subsequent `track()` call. Measured growth over three
consecutive calls: 2 → 3 → 4 registered `on_predict_postprocess_end` callbacks.
Each extra callback runs tracking post-processing again for the same frame, which
produced **duplicate boxes for one person** (visible in the annotated video as the
same person drawn as both `ID:10` and a dashed `UNTRACKED` box) and inflated the
ID counter. `reset_tracker()` now resets tracker instances without discarding the
predictor, and deduplicates any accumulated callbacks.

Also confirmed: tracker callbacks persist after `track()` returns, so a later
`predict()` on the cached model returns **tracked** results. Any "raw count" path
must strip them first. This is pinned by a regression test.

### Before and after, same clip, same checkpoint, same settings

| Run | Range | Raw dets | Tracked | Untracked | Unique IDs | Report |
|---|---|---|---|---|---|---|
| **Before** (120 frames, t=0) | 0–9.9 s | **0** | **0** | *(not modelled)* | **0** | "zero persons" |
| **After** (120 frames, t=0) | 0–9.9 s | 1 | 0 | 1 | 0 | outcome **B** — detected, not tracked |
| **After** (600 frames, conf 0.15) | 0–49.9 s | 162 | 100 | 62 | 8 | is populated, partly tracked |
| **After** (140 frames, from 150 s) | 150–161.6 s | many | tracked | — | >0 | outcome **C** |

The "before" row is the reported defect. The "after" rows show the same footage
now reporting the quantities separately, including the case where a person is
detected but the tracker assigns no ID — which previously read as "zero persons".

### Fixes

* `inference/zone_violation/detection_capture.py` (new) — captures raw detector
  output **before** tracker post-processing via a callback registered ahead of
  ultralytics', so one forward pass yields both views. No second inference.
* `pipeline.py` — reads boxes without requiring `boxes.id`; keeps raw, tracked and
  untracked counts separate; only tracker-confirmed identities enter the temporal
  rules; resets tracker state per run; accepts a start offset; records the
  analysed window.
* `renderer.py` — draws every real detection; untracked ones as dashed white
  `UNTRACKED <conf>` boxes; no fabricated IDs; header/zone/alert bands no longer
  overlap.
* `diagnostics.py` (new) — pre-run frame sampling at 0.10/0.15/0.25/0.35 with
  boxes, confidences, IDs and the tracker config, plus the three-outcome message.
* `modules/zone_violation.py` — diagnostics panel, start-timestamp control,
  five distinct counters, three distinct outcome callouts, per-frame table and
  CSV download, detection trace on the alert chart.

### Measured output consistency

For a 140-frame run from t=150 s: `run_summary.json` `raw.total_detections` ==
`detection_metrics.csv` column sum == the UI counter; and
`raw == tracked + untracked` on every frame, so nothing vanishes between layers.
`analysis_window.first_source_frame` == 1801 (150 s × 12 fps + 1).

### Tracker configuration — reported, never altered

Read from `ultralytics/cfg/trackers/botsort.yaml`: `tracker_type: botsort`,
`track_high_thresh 0.25`, `track_low_thresh 0.1`, `new_track_thresh 0.25`,
`track_buffer 30`, `match_thresh 0.8`, `fuse_score True`, `gmc_method sparseOptFlow`.
These are the library defaults and were left untouched; they are displayed in the
UI and written into every report.

### Not claimed

No detection accuracy is claimed: the clip has no per-frame ground truth. The
numbers above are detector output and tracker behaviour, which is exactly what an
examiner can re-verify from the per-frame CSV.

---

## 7c. Zone Violation Detection — final correctness pass

Four residual defects found while auditing §7b. Each was reproduced first, then
fixed, then re-measured. No threshold, weight, UI design or dependency changed.

### 7c.1 `frames_processed` described the source index, not the run

When a start offset is selected, `frame_idx` walks the **absolute** source frame
number. It was used for `frames_processed`, for processing FPS, for the progress
bar and for the on-video FPS readout. A 140-frame run beginning at 150 s in a
12 fps clip therefore reported **1801 frames processed** and an FPS figure
inflated by the same factor (~13×).

| Quantity | Before (140 frames from 150 s) | After |
|---|---|---|
| `frames_processed` | 1801 | **140** |
| progress first → last | 1801 → 1940 | **1 → 140** |
| progress fraction last | ≪ 1.0 | **1.0** |
| `processing_fps` | index-derived, ~13× high | **1.83** (real) |

Frames are now counted by a dedicated `processed_count` that increments once per
decoded frame (and is rolled back when the frame limit rejects a frame), and a
`_progress_args()` helper supplies `(fraction, done, total, elapsed)` with the
denominator being the frame limit, or the frames *remaining from the offset* when
no limit is set. Absolute indices are retained for evidence filenames and
timestamps: `start_frame` 1801 → `end_frame` 1940, with
`analysis_window.first_source_frame == 1801` and `start_time_sec == 150.0`.

### 7c.2 Per-detection records carried no tracking ID

`reconcile()` matched raw detections against tracker output to produce the
aggregate counts but never wrote the association back, so every per-frame JSON
record read `"track_id": null` even when the tracker had identified that person.
The aggregates were right while the individual evidence was wrong — the opposite
of what an examiner needs.

`reconcile()` now stamps the genuinely associated ID onto the matched raw record
(the same `_overlap_score > 0.3` match that decides the counts). Verified on a
3-detection/2-track frame: IDs `1` and `2` assigned, the third stays `None`;
records-with-an-ID equals `n_tracked`, records-without equals `n_untracked`, and
`n_raw == n_tracked + n_untracked`. A test asserts this agreement frame by frame
across a 120-frame run, and separately that the exported `track_ids` string equals
the set of non-null IDs in that frame's detail records. **No ID is ever invented
for an unmatched detection.**

### 7c.3 The capture hook landed *after* the tracker from run 2 onward

Tracker callbacks stay registered on the model after `track()` returns (§7b), so
at the start of the second run the post-process chain is already
`[base, tracker]`. `add_callback` appends, so the capture hook went in **last** —
the hook then observed results the tracker had already rewritten, and the "raw"
counts silently became tracked counts. Tracker callbacks accumulate, so the hook
kept sliding further back: measured positions **`[1, 2, 2, 2]`** across four runs.

`attach()` now removes any existing hook and `insert(0, ...)`s it ahead of every
tracker registration. Measured on runs 1–4: **`[0, 0, 0, 0]`**, with the hook
observed executing before the tracker callbacks.

Cleanup was also moved from after the loop into the loop's `finally`. Previously a
cancelled, failed or frame-limited run left the hook attached and contaminated the
next run. `detach()` is now identity-based and idempotent, so the `finally` path is
safe on every exit. Verified in three separate runs: normal completion, a
simulated mid-run `RuntimeError`, and a mid-run cancel — **leaked hooks: 0** in all
three, and the model remained usable afterwards.

`_dedupe_tracker_callbacks` was also keyed on the underlying function's
`__module__.__qualname__` rather than the callback's repr, because the tracker
registration is a `functools.partial` whose repr differs per instance. Verified
collapsing a corrupted chain of 2 tracker callbacks back to 1.

### 7c.4 Regression tests

`tests/test_zone_frame_accounting_and_callbacks.py` — **16 tests**, all on the real
checkpoint and real repository footage where inference is involved:

* relative frame count, absolute indices preserved, FPS from the relative count,
  progress `1..N` reaching exactly 1.0, `_progress_args` with and without a limit,
  wall-clock duration;
* matched detection receives its ID, unmatched detection does not, per-frame
  records agree with aggregates, CSV agrees with JSON;
* hook position 0 on the first run, position 0 on four consecutive
  `reset_tracker` + `attach` + `track` cycles, detach after a successful run, after
  an exception, after a cancel, and stable counts across repeated identical runs.

Each test was verified to **fail** when the corresponding old behaviour is
reinstated (append instead of insert → positions `[1,2,2,2]`; absolute-index
frame count → 1940 instead of 140; unstamped records → `track_id` `None` where a
genuine ID exists).

### Suite status after this pass

| Check | Result |
|---|---|
| `pytest tests/ -q` | **269 passed** in 575 s (253 before + 16 new) |
| `pyflakes` over `inference/ modules/ core/ tests/ scripts/ app.py` | clean |
| `scripts/smoke_test.py` | **ALL CHECKS PASSED** (video decodable, H.264, browser-compatible) |
| 140-frame run from 150 s | 140 processed, 44 records with IDs, IDs `[1,2,5]`, 0 leaked hooks |

## 7d. Final acceptance-testing corrections

Re-reported from the Windows laptop: all nine pages were exercised and both live
inference pipelines worked. Three presentation/accounting defects remained. Each was
reproduced on real repository artefacts before being changed, and no threshold,
weight, dependency or UI design was altered.

### 7d.1 Module A — a suspected incident on an empty room

Reproduced exactly as reported: **40 frames of Burglary066** produced one episode with
peak score 0.995 while the visible footage was an empty laundromat.

**Frame 1 was inspected directly — it is an empty room.** The trigger is therefore a
genuine model output, not an artefact of the harness:

| Test frame (t) | Mean | Std | Raw P(suspected) |
|---|---|---|---|
| 1 (0.00 s) | 99.8 | 53.5 | **0.9954** |
| 11 (0.33 s) | 99.8 | 53.6 | 0.9951 |
| 31 (1.00 s) | 99.5 | 53.8 | 0.9949 |
| 61 (2.00 s) | 97.9 | 54.9 | 0.9948 |

**The checkpoint saturates.** Feeding it inputs that contain no scene content at all:

| Input | Raw P(suspected) |
|---|---|
| Pure black | 0.928 |
| Pure white | 0.813 |
| Mid grey | 0.790 |
| Uniform noise | 1.000 |
| Empty-room frame, domain 0 / 1 / 2 | 0.9925 / 0.9939 / 0.9954 |

Scaling the real empty-room tensor toward zero: `x0.0 → 0.824`, `x0.25 → 0.985`,
`x0.5 → 0.992`, `x1.0 → 0.995`. A very high constant bias sits on the positive class,
so the score cannot separate an empty room from an incident. Sampled across the
archived clips:

| Clip | min | median | max | frames ≥ 0.50 |
|---|---|---|---|---|
| SN_64 | 0.872 | 0.913 | 0.934 | **100 %** |
| Burglary066 | 0.992 | 0.997 | 0.999 | **100 %** |
| NS_26 | 0.025 | 0.058 | 0.111 | 0 % |

**Was the pipeline different from the original?** Checked before blaming anything:
`base_transform()` is `_tta[0]` verbatim (resize 224 → ToTensor → ImageNet normalise),
BGR→RGB conversion matches, `theft_probability` is `softmax(logits)[:,1]` on the shared
domain-conditional head, and — importantly — the **original `run_evidence_capture()`
also thresholds the raw CNN score directly**. The 0.20 optical-flow fusion is applied
only in `infer_video()`, not in evidence capture, so this app matches the source. The
difference is that the original ran with a **fitted isotonic calibrator** that was
never saved, which compresses this saturation; this build cannot. That gap remains
documented as L1 and is now stated next to every alert.

**What was actually wrong, and is fixed:**

* **Off-by-one in the trigger attribution.** The original (and this port) did
  `fc += 1; ...; score = model(frame_after_read)`. Reading is sequential, so the score
  labelled "frame N" came from frame N+1 and frame 1 was never classified — every
  score, key frame and trigger was one frame late. The counter is now incremented
  after a frame is decoded, and the score is stored against the frame it came from.
* **Evidence-buffer start vs trigger vs end are now separate fields.**
  `start_frame` (buffer start / earliest pre-roll), `trigger_frame`,
  `trigger_time_sec`, `end_frame`, `pre_roll_frames` — verified on the repro:
  buffer 1, **trigger 6**, trigger score 0.9948, 5 pre-roll frames, end 40.
* **The primary thumbnail is the trigger frame.** Key frames were chosen by
  percentage position, so the first key frame was the earliest pre-roll frame — the
  one frame guaranteed *not* to show the trigger. `trigger_frame_image` is now
  `incident_01_frame000006.jpg` (frame 6) and is the first key frame.
* **Pre-roll is labelled.** The CSV phase column was written as `"event"` on every
  row, erasing the PRE/DURING/POST distinction it had just computed, and the overlay
  said `[PRE]`. Phases now read `PRE-ROLL`, `START`, `DURING`, `POST-ROLL`.
* **Frame limit ≠ end of video.** A 40-frame limit on a 1940-frame clip reported
  `truncated_at_video_end: true`. There is now a `truncation_reason` of
  `frame_limit` / `video_end` / `cancelled`, and `truncated_at_video_end` is false
  for a limit. The UI says "cut by frame limit" and states how much was not examined.
* **Timestamp origin.** `source_time = frame_index / fps` put frame 1 at 0.0333 s, so
  a player seek to the reported time showed the *next* frame. Now
  `(frame_index - 1) / fps`; frame 1 is exactly 0.000 s (verified).
* **Wording.** The overlay drew `[START] THEFT`. It now draws
  `[TRIGGER] SUSPECTED INCIDENT score=… thr=…` with the line
  "(score raises suspicion only)". The label vocabulary is now
  `suspected_incident` / `no_suspicion`.
* **Disclosures.** Each finished run now states, next to the alert: that this is a
  suspected incident and not a proven offence; the original confusion matrix
  (116 TN / **64 FP** / 10 FN / 690 TP — ~36 % of normal validation frames labelled
  positive); the measured score-saturation figures for this clip; that calibration is
  unavailable so the historical accuracy does not transfer; and that laundromat /
  store-room footage from this angle was never in the training domain.

A condensed copy of the disclosures in the machine report:

```
score_distribution: n=40 min=0.9934 median=0.9949 max=0.9957 std=0.0004
                    fraction_at_or_above_threshold=1.0 saturation_warning=true
stop_reason: frame_limit   frame_limit_applied: 40
```

No alert was suppressed and no threshold changed. The saturated classifier still
fails to discriminate on this clip; that is now visible instead of concealed.

### 7d.2 Module D — timeline axes and the reason for zero alerts

The Windows run reported 78 raw / 44 tracked / 34 untracked / **0 alerts** over 140
frames from 150 s. Reproduced exactly on this host:

```
frames_processed 140   start_frame 1801   fps 1.79     <- 7c fix confirmed intact
raw 78   tracked 44   untracked 34   alerts 0   unique ids [1, 2, 5]
frames with >=1 tracked id      : 44 / 140
frames with >=2 ids at once     : 0        <- pairwise rules need this
id lifetimes (frames)           : id1 32, id2 7, id5 5
```

**Is a defect preventing alerts?** No. The engine fires deterministically on
synthetic motion — a fast close approach produces `bike` alerts, and a fast exit
after a 2–12 frame contact produces `grab_run`. Sweeping the contact length:

| In-zone frames before fleeing | grab_run alerts |
|---|---|
| 2, 4, 6, 8, 10, 12 | **fires** |
| 14, 20 | none (exceeds the rule's 2–12 window bound) |

Controls stay silent: two stationary distant people, and a single fast walker (one
identity cannot form a pair). So the zero-alert result is explained by the rule
precondition: **two identities never coexisted in a single frame.** The page now
reports this as four measured stages — Detector → Tracker → Rule precondition →
Interaction rules — and states which one stopped the alert. For this run it
distinguishes a genuine rule-condition outcome from a detector or tracker failure.

**Chart defects fixed:**

| Defect | Before | After |
|---|---|---|
| X axis | whole 320 s source | analysed range only (≈149.5–162.1 s) |
| Person-count axis | hard-coded `range=[0, 1.05]` | `[0, max(1, peak × 1.15)]`, dtick 1 |
| Counts vs confidences | one axis, "alerts plotted as confidence" | separate `alert confidence (%)` chart |
| Input preview | always opened at 0:00 | opens at the selected analysis start |

The fixed 1.05 ceiling flattened every detection to a spike of height 1 and clipped
any count above it; it is removed. The confidence chart uses percentage units so the
two quantities can never be confused again.

### 7d.3 Module B — six empty cards replaced

The original page rendered the six keys of `metrics_summary.json`, which are all
`NaN` because `gt_csv_used` is `null` for every archived run — six cards that told an
examiner nothing. They are replaced by six descriptive values computed from the
archived CSVs that genuinely exist:

| Case | Events | Mean dur. | Longest | High-suspicion (≥0.62) | Frame rows | GT |
|---|---|---|---|---|---|---|
| SN_64 | 6 | 0.333 s | 0.600 s | 0 | 66 | not available |
| Burglary066 | 1 | 0.367 s | 0.367 s | 0 | 19 | not available |
| NS_26 | 7 | 0.448 s | 1.067 s | 0 | 116 | not available |

The five unavailable supervised metrics (precision, recall, F1, accuracy, duration
MAE) moved into an expander labelled *"Evaluation details — why no precision /
recall / F1 / accuracy / MAE"*, which prints each value as `unavailable (NaN)`
exactly as recorded. **No supervised score is synthesised.**

**"0 KB" formatting.** A 366-byte JSON was rendered with `{:.0f}` over `/1024`,
yielding `0 KB`. The page now uses the shared `human_size()` helper (`366 B`), a
test guards every page against `/ 1024:.0f}`, and `human_size` never collapses a
non-zero file to `0 KB`.

### 7d.4 Tests and status

`tests/test_final_acceptance_corrections.py` — **23 tests**: trigger frame recorded
and labelled, trigger thumbnail is the trigger, pre-roll counted and labelled, frame
limit not reported as video end, frame 1 at t=0, CSV phase preserved, suspected
wording, saturation disclosure, analysed window in the summary, timeline X axis
clamped, 1.05 ceiling absent, counts and confidences separated, four-stage rule
diagnosis in all three cases, alert engine fires on bike and grab_run, stays silent
on controls, respects the 2–12 bound, descriptive Module B metrics, no invented
supervised scores, small files never "0 KB", and both pages rendering.

Each was checked to fail when the old behaviour is reinstated (fixed ceiling → axis
1.05; whole-video axis → `(0, 320)`; mixed axis → a `confidence` trace on the
person-count chart; old formatting → `'0 KB'`).

| Check | Result |
|---|---|
| `pytest tests/ -q` | **292 passed** in 535 s (269 + 23) |
| `pyflakes` over `inference/ modules/ core/ tests/ scripts/ app.py` | clean |
| `scripts/smoke_test.py` | **ALL CHECKS PASSED** (extended with timestamp-origin, trigger-frame and truncation-reason checks) |

## 8. Tests NOT executed on this host

These are honest gaps. They could not be run in this environment and are **not**
claimed as passing.

| Area | Reason | How to run it yourself |
|---|---|---|
| **Windows execution** of `setup.bat` / `run.bat` | Verification host is Linux | Run `setup.bat` then `run.bat` on the target laptop; both scripts print clear errors if a precondition fails |
| **CUDA inference** | No GPU on the host | CUDA is selected automatically; force CPU with `set CCTV_VISION_DEVICE=cpu` to compare |
| **Relocated project opened on a second machine** | Verified by renaming a copy twice within this host, not by opening it on another PC | Copy the repository to a USB drive, plug it into another machine and open `RELOCATION_AND_OFFLINE.md` §2 for what to check |
| **Interface physically disconnected** | Outbound sockets were blocked instead, which is the stricter test — the attempt is recorded rather than merely failing | Disable Wi-Fi after `setup.bat` and open System Diagnostics; the network-blocked check should still pass |
| **Browser video playback** | No browser could be installed on the verification host (Playwright/Chromium download blocked; no system Chrome or Firefox). Playback is therefore verified at the **codec/container level**: the converted files were re-probed as h264/yuv420p and the moov atom was read from the file header. That is not the same as watching a player in Chromium. | See the Windows browser checklist in §8a |
| **Multi-GPU / large-video soak** | Host has 2 vCPU and 3.8 GB RAM | Use a longer clip with `--frames 600` in the smoke test |
| **Interaction of two modules on one video simultaneously** | Not a supported workflow (each module runs independently) | n/a |

---

## 8a. Windows browser acceptance checklist

No browser was available on the verification host, so the following must be confirmed by
hand before an external audit. Every item is a visual outcome, not a log line.

**Setup**

1. Run `setup.bat`, then `run.bat`. The app opens at `http://localhost:8501`.
2. Open it in **both** Chrome/Edge and, if available, Firefox.

**Playback — the defect this pass fixes**

3. *Immediate Evidence Capture* → choose `A · archived evidence clip — SN_68_incident_clip`
   → the preview must show a **visible first frame**, not a black box at 0:00. Press play:
   it must advance, and the caption must say `Preview shown as H.264, converted from
   mpeg4 / yuv420p`.
4. Play the *whole* clip through. It must not stall halfway (the faststart check).
5. Reload the page and select the same clip again. The second load must be **immediate**
   with no progress bar — that is the cache working.
6. *Zone Violation Detection* → select `Burglary066 interaction analysis` → press
   **Run Detection**. When it finishes, **three** players must render: input preview,
   source clip, annotated output. All three must show a first frame.
7. *Interaction Duration Analysis* → each historical case's video must show a first frame.
8. *Evidence Explorer* → select a newly generated record → the evidence clip must play.
9. *Occlusion Recovery* → the reference footage must show a first frame.

**Buttons**

10. Every blue primary button (**Run Analysis**, **Run Detection**, **Run full
    diagnostics**) must show **white** text. Hover → darker blue. Click → darker still.
    Tab to one → visible focus ring. None may show dark-on-blue text.
11. Grey secondary buttons must show dark text on white, and a disabled button must be
    legible but obviously inert.

**Privacy — confirm by screen-sharing the window**

12. *System Diagnostics* → Environment tab. It must show Python/dependency **versions**,
    CPU/GPU inference mode, CUDA availability, checkpoint verification and encoder
    availability. It must **not** show the Windows username, a `C:\Users\…` path, a
    `python.exe` path or an FFmpeg binary path.
13. Logs tab: no absolute paths; the caption explains they are reduced.
14. Evidence Explorer → *Raw record JSON* on a **historical** record: paths appear
    repository-relative.
15. Press `Ctrl+F` in the browser and search each page for `C:\Users` and your username.
    Nothing should match.

**Evidence Explorer export**

16. Select one case → **Export whole case (.zip)** → unzip it. It must contain the
    `.mp4`, the evidence `.jpg` frames, the CSV/JSON reports **and**
    `EXPORT_MANIFEST.txt`. Open the manifest: it must list what was included, and if
    anything was left out it must say so.
17. Confirm a *different* case's files are **not** in the archive.

**Layout**

18. No text clipped at a card edge, no chart label cut off at 1.0, no "0 KB" beside a file
    that has content, no sidebar badge chopped off, no oversized empty player.

---

## 9. Known issues and behavioural notes

1. **CPU speed on Module D.** Full-resolution 1080p processing runs at ~2 fps on this
   2-core host. The UI exposes *frame stride* and *processing width* to make demos
   practical; both are disclosed in the run notes and in the exported JSON, and the
   output video still keeps every source frame.
2. **No raw footage.** All repository videos are annotated outputs, so new inference
   draws over existing overlays. Every such clip is labelled as a historical output
   in the UI. Uploading a clean clip removes this entirely.
3. **Uncalibrated scores.** Module A thresholds raw softmax at 0.50. Scores are not
   calibrated probabilities and are labelled as such throughout.
4. **Module B/C cannot run live.** Their original pipelines need weights downloaded
   at run time (`yolov8n.pt`, COCO YOLO) plus `torchreid`; none are bundled, and
   substituting a different model would misrepresent the original work.
5. **Zone alerts are rules, not accuracy.** On the historical 30-video report, alerts
   also fire on NonSnatching and Crowded clips. Nothing in the UI presents alert
   counts as detection accuracy.

---

## 10. How to re-run everything

```bat
setup.bat
.venv\Scripts\activate
python -m pytest tests\ -v
python scripts\verify_environment.py
python scripts\inspect_checkpoints.py
python scripts\smoke_test.py --frames 60
```

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -v
python scripts/smoke_test.py --frames 60
```

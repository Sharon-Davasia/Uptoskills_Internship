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
| **Total** | **161** | **161** | **0** | **0** |

```
$ python -m pytest tests/ -q
161 passed in 51.44s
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

## 8. Tests NOT executed on this host

These are honest gaps. They could not be run in this environment and are **not**
claimed as passing.

| Area | Reason | How to run it yourself |
|---|---|---|
| **Windows execution** of `setup.bat` / `run.bat` | Verification host is Linux | Run `setup.bat` then `run.bat` on the target laptop; both scripts print clear errors if a precondition fails |
| **CUDA inference** | No GPU on the host | CUDA is selected automatically; force CPU with `set CCTV_VISION_DEVICE=cpu` to compare |
| **Relocated project opened on a second machine** | Verified by renaming a copy twice within this host, not by opening it on another PC | Copy the repository to a USB drive, plug it into another machine and open `RELOCATION_AND_OFFLINE.md` §2 for what to check |
| **Interface physically disconnected** | Outbound sockets were blocked instead, which is the stricter test — the attempt is recorded rather than merely failing | Disable Wi-Fi after `setup.bat` and open System Diagnostics; the network-blocked check should still pass |
| **Browser video playback** | Verified only that outputs are H.264/yuv420p/faststart MP4 | Open the generated clip in Chrome/Edge; `browser_compatible` is reported per run |
| **Multi-GPU / large-video soak** | Host has 2 vCPU and 3.8 GB RAM | Use a longer clip with `--frames 600` in the smoke test |
| **Interaction of two modules on one video simultaneously** | Not a supported workflow (each module runs independently) | n/a |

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

# CCTV Vision AI

**Intelligent Surveillance & Incident Analysis System**

A local, offline-capable application that runs the four computer-vision research
modules from an industrial training internship at **Uptoskills**, using the original
trained checkpoints — with no retraining, no substituted models and no simulated
predictions.

---

## Contents

1. [Requirements](#1-requirements)
2. [Windows installation — exact steps](#2-windows-installation--exact-steps)
3. [Windows execution](#3-windows-execution)
4. [Verifying the installation](#4-verifying-the-installation)
5. [Windows troubleshooting](#5-windows-troubleshooting)
6. [Linux / macOS](#6-linux--macos)
7. [What the application does](#7-what-the-application-does)
8. [Interface and navigation](#8-interface-and-navigation)
9. [Honesty rules the app enforces](#9-honesty-rules-the-app-enforces)
10. [Important limitations](#10-important-limitations)
11. [Project layout](#11-project-layout)
12. [Documentation index](#12-documentation-index)

---

## 1. Requirements

| Item | Requirement |
|---|---|
| Operating system | Windows 10 or Windows 11, 64-bit |
| **Python** | **3.11 exactly** — see the warning below |
| Disk space | ~8 GB free (the dependency install is ~6 GB) |
| RAM | 4 GB minimum, 8 GB comfortable |
| GPU | Optional. CUDA is used automatically when present; CPU always works |
| Internet | **Required once**, during `setup.bat`. Not needed afterwards |
| Administrator rights | **Not required** |

> **Python 3.11 is mandatory, not a preference.**
> Five pinned packages (numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, pillow 13.0.0,
> streamlit 1.68.0) publish no Python 3.10 wheels. `setup.bat` checks this and stops
> immediately with a clear message if the version is wrong.
> Python 3.12+ is untested because torch 2.3.1 has no cp312 wheels.

Download Python 3.11: <https://www.python.org/downloads/release/python-3119/>
Choose **Windows installer (64-bit)** and tick **"Add python.exe to PATH"** during
installation. Full per-package compatibility detail: `WINDOWS_COMPATIBILITY.md`.

---

## 2. Windows installation — exact steps

### Step 1 — Put the project in the right place

The application must stay **inside** the repository, because it reads the trained
checkpoints from their original locations one level up. Do not copy
`CCTV-Vision-AI/` out on its own.

```
Uptoskills_Internship\            <- repository root
├── CCTV-Vision-AI\               <- the application (run the scripts from here)
├── TASK-1 T_ID20_IMMEDIATE_EVIDENCE_CAPTURE\   <- holds best_model.pth
├── TASK-2 T_ID26_Victim_Attacker_Interaction_Duration_Analysis\
├── TASK-3 T_ID24_Occlusion_Recovery_&_Identity_Re-Attachment\
└── New folder\                   <- holds best_model (2).pt
```

Keep the path short. Deep nesting can hit the Windows 260-character limit — prefer
`D:\Uptoskills_Internship\` over a long OneDrive path, and avoid syncing this folder
while it runs.

### Step 2 — Confirm Python 3.11 is visible

Open **Command Prompt** (not PowerShell) and run:

```bat
py -3.11 --version
```

Expected: `Python 3.11.x`. If this fails, try `python --version`. If that also fails,
Python is not on PATH — reinstall it with "Add python.exe to PATH" ticked.

### Step 3 — Run setup.bat

```bat
cd /d D:\Uptoskills_Internship\CCTV-Vision-AI
setup.bat
```

You can also double-click `setup.bat` in Explorer. What it does, in order:

| Step | Action |
|---|---|
| 1/6 | Verifies Python is present and **is 3.11** |
| 2/6 | Creates `.venv\` inside `CCTV-Vision-AI\` |
| 3/6 | Upgrades pip inside the venv |
| 4/6 | Installs `requirements.txt` (the long step — often 5–15 minutes) |
| 5/6 | Runs `scripts\verify_environment.py`: imports every package, loads **both** checkpoints, runs a forward pass on each, checks write access and the video encoder |
| 6/6 | Prints **READY** or **NOT READY** with the exact failure |

Do not close the window during step 4. A correct run ends with:

```
============================================================
  READY

  Start the application with:   run.bat
  Then open:                    http://localhost:8501

  This installation now works without internet access.
============================================================
```

If it ends any other way, go to [Troubleshooting](#5-windows-troubleshooting).

### Step 4 — Disconnect the internet (optional but recommended)

After `setup.bat` completes, the application needs no network. Disabling Wi-Fi is the
clearest possible demonstration that nothing is being fetched at run time.

---

## 3. Windows execution

### Start the application

```bat
run.bat
```

Double-clicking it in Explorer works too.

`run.bat`:

1. Checks that `.venv\` and `app.py` exist, and warns if the original internship
   folders are missing from the parent directory.
2. **Finds a free port.** It never terminates any process. If 8501 is busy it uses the
   next free port and tells you which.
3. Prints whether CUDA was detected.
4. Opens your browser at `http://127.0.0.1:<port>`.
5. Runs the server **bound to 127.0.0.1 only** — not reachable from other machines.

Expected output:

```
============================================================
  CCTV Vision AI - Intelligent Surveillance & Incident Analysis
============================================================
[1/2] Looking for a free port starting at 8501 ...
      Using port 8501.
[2/2] Starting the server ...
      Device: CPU (no CUDA device detected)

  URL: http://127.0.0.1:8501
  Bound to 127.0.0.1 only - not reachable from the network.
  Close this window or press Ctrl+C to stop the server.
```

### Stop the application

Press **Ctrl+C** in the console window, then close it. Nothing is left running.

### What you should see

The header shows four live status items:

| Badge | Meaning |
|---|---|
| `Offline capable` | No network required |
| `CPU · …` or `CUDA · …` | The device actually selected this session |
| `Models 2/2 verified` | Both checkpoints loaded and executed |
| `Uncalibrated mode` | Module A is thresholding raw scores (expected — see limitations) |

If `Models` shows less than 2/2, the header is reporting a genuine load failure. Open
**System Diagnostics → Self-test** to see which step failed.

### Running a demonstration

1. **Immediate Evidence Capture** → pick a video → **Run Analysis**.
2. **Zone Violation Detection** → pick a video → **Run Detection**.
3. `DEMO_GUIDE.md` contains the full 6-minute audit walkthrough.

---

## 4. Verifying the installation

Run these from `CCTV-Vision-AI\` with the venv active, or prefix each with
`.venv\Scripts\python.exe`.

```bat
.venv\Scripts\activate

python scripts\verify_environment.py     :: packages, checkpoints, encoder, write access
python scripts\inspect_checkpoints.py    :: hashes, metadata, strict load, forward pass
python scripts\smoke_test.py             :: real inference end-to-end + artefact checks
python -m pytest tests -q                :: the full regression suite
```

Expected results:

| Command | Expected |
|---|---|
| `verify_environment.py` | `RESULT: READY` |
| `inspect_checkpoints.py` | `Total : 2 / 2` |
| `smoke_test.py` | `RESULT: ALL CHECKS PASSED` |
| `pytest tests -q` | `269 passed` |

---

## 5. Windows troubleshooting

### `setup.bat` stops at "Checking Python version"

Python 3.11 is not on PATH, or a different version is taking priority.

```bat
py -3.11 --version
where python
```

Install 3.11 from <https://www.python.org/downloads/release/python-3119/> with
"Add python.exe to PATH" ticked, then open a **new** Command Prompt and rerun
`setup.bat`. If another Python is first on PATH, using `py -3.11` avoids the conflict —
`setup.bat` already prefers it.

### `setup.bat` fails at "Installing dependencies"

| Message / symptom | Cause | Fix |
|---|---|---|
| `Could not find a version that satisfies the requirement …` | No internet, or a proxy blocking pypi.org | Reconnect and rerun; the venv is reused so it resumes |
| `No space left on device` / `[Errno 28]` | Under ~8 GB free | Free space, or move the project to another drive |
| `Microsoft Visual C++ 14.0 is required` | pip tried to compile from source | Confirm you are on Python 3.11 — every pin is a prebuilt wheel there. On 3.12 this error is expected; use 3.11 |
| Download stalls at 0% for minutes | Antivirus or corporate proxy scanning | Allow the project folder in Defender, or retry |
| `ERROR: Cannot install … conflicting dependencies` | A previous partial install | Delete `.venv\` and rerun `setup.bat` |

### `setup.bat` reaches step 5 and says NOT READY

The verification output names the failing item.

| Failing check | Meaning | Fix |
|---|---|---|
| `Module A checkpoint … FAILED` | `TASK-1 …\FULL_FILES\best_model.pth` not found | The app folder was moved out of the repository — restore the layout in §2 Step 1 |
| `Module D checkpoint … FAILED` | `New folder\best_model (2).pt` not found | Same as above |
| `torch not importable` | The venv install did not complete | Delete `.venv\`, rerun `setup.bat` |
| `not writable` | The folder is read-only or on a locked drive | Move the project to a normal local folder (not a read-only USB or a synced OneDrive folder) |

### `run.bat` says "The virtual environment is missing"

`setup.bat` has not completed successfully. Run it first.

### `run.bat` starts but the browser shows nothing

1. Wait up to 20 seconds on first launch — Streamlit compiles the app.
2. Check the console for the actual URL. If 8501 was busy, `run.bat` silently chose
   another port and the browser was opened at the right one.
3. Try the address manually: `http://127.0.0.1:8501`.
4. If the console shows a Python traceback, the message names the module that failed.

### Port 8501 is already in use

Nothing to do. `run.bat` starts on the next free port and prints which one, without
terminating the other program. To pin a different starting port, edit
`set "FIRST_PORT=8501"` near the top of `run.bat`.

### "Missing ScriptRunContext" or similar warnings in the console

Harmless Streamlit notices. They do not affect inference or results.

### A video shows a black box at 0:00

This was a genuine defect and is fixed. It was **not** an encoding bug: every video that
ships with the repository is MPEG-4 Part 2 (`mpeg4`), which Chromium and Edge cannot
decode — so `st.video` painted a black frame while OpenCV read the file without complaint.

The app now probes each source with the bundled ffmpeg and converts anything a browser
cannot play to H.264 + yuv420p + faststart, caching the result under the ignored
`outputs/_preview_cache/`. The first play of a repository clip takes a few seconds and
shows a progress bar; every later play is instant. The original file is never modified and
is always what the model analyses.

If a clip still will not play, the player is replaced by an explanation and a
**Download original video** button. Play that file in a local player; it is unmodified.

### Zone Violation Detection reports zero persons

Two separate things cause this, and the app now tells you which one happened.

**1. The analysed range contains nobody.** Robbery020's first ~10 seconds are an
empty corridor — a 120-frame limit at 12 fps is 10 seconds. Use the **Start at
(seconds)** control to jump to a populated segment (150 s works for that clip), or
**Detection diagnostics** to sample frames first. The run report records the
analysed window.

**2. The detector genuinely cannot see them.** This checkpoint is trained on
street-level CCTV and is weak on steep overhead views. At frame 600 of Robbery020 a
person is plainly visible and the model scores only 0.12 — below the 0.25 operating
threshold. The threshold is not lowered automatically to manufacture a result.

Persons detected but no tracking IDs is the third case: the detector succeeded and
BoT-SORT did not associate the boxes (its `new_track_thresh` is 0.25). Those boxes
are counted and drawn as dashed `UNTRACKED` boxes with their real confidence, and
they cannot enter the interaction rules, which compare identified people over time.

A run with **zero alerts** after people were tracked is a valid result and says so.

### Inference is slow

Expected on CPU. Module D runs ~2 fps on a 2-core laptop at full resolution. Reduce it
in the Zone page:

- set **Processing width** to 640,
- set **Frame stride** to 2 or 3 — but read the amber warning: striding changes the
  temporal alert rules, not just speed.

### A page shows a red error panel

The panel names the exception and the app keeps running. Note the message, then run
`scripts\verify_environment.py`. If it concerns a checkpoint, §2 Step 1 is the usual
cause.

### Windows Defender flags or slows something

Add an exclusion for the project folder. Freshly created `.exe` and `.pyd` files inside
a new venv are a common false-positive trigger.

### Everything fails and you need to start over

```bat
rmdir /s /q .venv
setup.bat
```

The venv is disposable; no trained model, report or output lives inside it. Run
outputs are under `outputs\` and are not removed.

---

## 6. Linux / macOS

```bash
cd CCTV-Vision-AI
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/verify_environment.py
streamlit run app.py
```

On a headless Linux server without a display, `opencv-python` needs system GL
libraries (`apt install libgl1 libglib2.0-0`). This does not affect Windows.

---

## 7. What the application does

| Module | Task | Mode | Status |
|---|---|---|---|
| **A** — Immediate Evidence Capture | EfficientNet-B0 binary frame classifier streaming a video and extracting evidence packages | **Live** | Verified |
| **D** — Zone Violation Detection | Trained YOLO person detector + tracking + fixed ROI zones + temporal rules | **Live** | Verified |
| **B** — Interaction Duration Analysis | Victim–attacker proximity and interaction-duration analysis | Historical | Archived outputs |
| **C** — Occlusion Recovery | Appearance-embedding identity re-attachment across occlusions | Historical | Archived outputs |

Both live checkpoints are verified by execution, not by filename:

| Checkpoint | Architecture | Strict load | Forward pass |
|---|---|---|---|
| `FULL_FILES/best_model.pth` (19.85 MB) | `EvidenceModelV8` — EfficientNet-B0, 4,929,492 params | ✅ 380/380 tensors | ✅ `(2,2)` output, 75.8 ms |
| `New folder/best_model (2).pt` (52.28 MB) | Ultralytics `DetectionModel` — 1 class `person`, 25,856,899 params | ✅ Ultralytics loader | ✅ executes |

See `MODEL_VERIFICATION.md` for hashes, metadata and the exact commands used.

### The nine pages

1. **Overview** — status dashboard, module cards, real checkpoint counts
2. **Immediate Evidence Capture** — upload, domain selection, inference, evidence gallery
3. **Zone Violation Detection** — upload, config, annotated output, alert timeline
4. **Interaction Duration Analysis** — archived cases, event tables, duration charts
5. **Occlusion Recovery** — tracking video, parsed recovery log, architecture
6. **Model Performance** — historical metrics read live from the repository reports
7. **Evidence Explorer** — unified browser, LIVE vs HISTORICAL always separated
8. **Technical Documentation** — architectures, preprocessing, provenance, glossary
9. **System Diagnostics** — environment facts and an executable self-test

---

## 8. Interface and navigation

### Light design system

The interface is a light, document-like theme: white cards on an off-white page,
one restrained blue accent, generous spacing and low-contrast shadows. Every colour
is defined once in `core/theme.py` (charts) and `assets/styles.css` (chrome); there
are no hardcoded dark surfaces left anywhere.

| Token | Value | Role |
|---|---|---|
| Page | `#F7F9FC` | main background |
| Card | `#FFFFFF` | panels, module cards, charts |
| Surface | `#EEF3F8` | secondary fills, code chips, expanders |
| Text | `#17263B` | primary text (14.5:1 on the page) |
| Text (soft) | `#475569` | secondary text (7.2:1 on the page) |
| Border | `#DCE3ED` | hairlines, card outlines |
| Accent | `#2563B5` | the one accent colour |
| Success / Warning / Error | `#167548` / `#9A5A0B` / `#B42332` | status only |

All thirteen text pairings meet **WCAG AA (≥ 4.5:1)**, asserted by a test. Charts use
`plotly_white` with explicit white plot surfaces, `#E8EDF5` gridlines and the same
text tokens, so a chart cannot drift from the page it sits on. The sidebar and its
collapse control stay visible and keyboard-reachable.

### Navigation

`st.session_state["page"]` is the single source of truth. The sidebar radio is a
*view* of it. Every navigation — sidebar and Quick Launch alike — runs in a widget
callback (`on_click` / `on_change`), which Streamlit executes **before** the next
render, so it updates both `page` and `nav_radio` and no widget can overwrite the
choice afterwards.

> This replaced a real defect: Quick Launch used to assign `page` and call
> `st.rerun()`, but the radio still held its old value and wrote it straight back, so
> all four buttons silently returned you to Overview. `tests/test_ui_navigation.py`
> drives all four buttons and fails against the previous implementation.

---

## 9. Honesty rules the app enforces

These are implemented behaviours visible in the interface, not documentation claims.

- **No fabricated outputs.** Every LIVE score, box and alert comes from a forward pass
  executed in that run.
- **No accuracy without ground truth.** The app computes no live accuracy, because it
  has no labels for uploaded videos.
- **LIVE vs HISTORICAL is never blurred.** Historical records carry an amber badge and
  a banner; live records carry a green one.
- **Calibration status is stated plainly.** Isotonic regressors were never saved, so
  Module A runs uncalibrated and says so in the header, on the page, and in every
  exported JSON.
- **Neural vs heuristic is labelled.** Module D's network detects persons; the zone,
  proximity and motion logic is hand-written.
- **Stride changes semantics, not just speed.** Any frame stride above 1 displays a
  warning that the temporal rules stretch, speed triggers compare longer intervals,
  and alert counts stop being comparable with stride 1.
- **Missing data is shown as missing.** NaN metrics display "not available".
- **No network at inference.** All weights are local; System Diagnostics proves it by
  loading both checkpoints with outbound sockets blocked.
- **Detections, tracks and alerts are counted separately.** The number of raw
  network detections, the number of them the tracker identified, the number left
  without an ID, unique track IDs and alert firings are five different numbers and
  are never collapsed into one.
- **No fabricated tracking IDs.** A detection the tracker did not associate is
  drawn as `UNTRACKED` with its real confidence and is excluded from the temporal
  rules. It is counted, not silently dropped.
- **The analysis window is stated.** Every run records the first and last source
  frame analysed and the requested start time, so "zero detections" can be read
  against what was actually looked at.
- **Suspicion is not asserted as fact.** A positive video-level result reads
  **SUSPECTED THEFT**, not "THEFT", and an uncalibrated score is labelled as a ranking
  signal rather than a probability.
- **Sampled means sampled.** The fast-mode timeline is titled *Sampled-frame scores* and
  states how many frames were actually classified out of the total.
- **Threshold and decision boundary are shown separately**, because the fused score must
  clear the threshold *plus* the margin — drawing one line hid the margin.
- **Raw scores and weighted contributions are drawn side by side**, so the 80/20 fusion is
  visible arithmetic rather than an implied number.
- **A zero result is not dressed up as a failure.** A run with no alerts explains that
  detection still ran and reports how many persons it found. Fast classification states
  that it produces no evidence clips.
- **Partial exports announce themselves.** A case ZIP carries an `EXPORT_MANIFEST.txt`
  listing every included and excluded file; anything left out is named.
- **No personal information on screen.** Paths are repository-relative, and the Windows
  username, interpreter path, FFmpeg binary path and processor brand string are removed
  from every view and export. A scan of all nine pages for eight leak patterns finds zero
  hits — and that scan is a test.
- **Repository originals are untouched.** All 269 tests pass; `git status` shows only
  changes inside `CCTV-Vision-AI/`.

---

## 10. Important limitations

Read `KNOWN_LIMITATIONS.md` for the full list. The three that matter most:

1. **No raw footage is in the repository.** Every available clip is an annotated
   output of the original pipelines, so new detections appear over existing overlays.
   Supply clean clips in `samples/raw/` for a proper live demo.
2. **Module A is uncalibrated.** The original per-domain isotonic regressors were not
   serialised. Historical accuracy figures do not transfer to this build.
3. **Modules B and C are not live.** They need weights downloaded at run time
   (`yolov8n.pt`, COCO YOLO) plus `torchreid`; substituting other models would
   misrepresent the original work.

Additionally: this project has **never been executed on Windows**. All 269 tests and
all inference verification ran on Linux with the same Python 3.11 interpreter. Windows
wheel availability was verified from PyPI metadata. Run `setup.bat` on the actual audit
laptop before the examiners arrive.

---

## 11. Project layout

```
CCTV-Vision-AI/
├── app.py                     Streamlit entry point and router
├── requirements.txt           pinned, tested dependency set
├── setup.bat / run.bat        Windows setup and launcher
├── .streamlit/config.toml     light theme, 127.0.0.1 binding, upload limit
│
├── core/                      config, portable paths, device selection, video I/O,
│                              UI kit, design tokens + chart palette, navigation,
│                              historical readers, registry, diagnostics, offline guard
├── inference/
│   ├── evidence_capture/      architecture, loader, preprocessing,
│   │                          calibration status, classifier, evidence generator
│   └── zone_violation/        detector, tracker, zone manager, alert manager,
│                              renderer, pipeline
├── modules/                   the nine pages
├── models/registry.json       machine-readable verification record
│
├── scripts/
│   ├── inspect_checkpoints.py     hashes, metadata, load + forward pass
│   ├── verify_environment.py      package/checkpoint/encoder readiness
│   ├── smoke_test.py              end-to-end real inference + artefact checks
│   ├── build_registry.py          regenerates models/registry.json
│   └── make_demo_backup.py        pre-generates the fallback demonstration set
│
├── tests/                     99 pytest tests over real artefacts
├── outputs/                   generated runs (evidence_capture/ + zone_violation/)
├── samples/raw/               ← put clean demonstration clips here
├── demo_backup/               pre-generated outputs for a fallback demo
└── docs/VIVA_REFERENCE.md     examination answers
```

Original internship folders live **one level above** this directory and are read in
place. Nothing is copied, moved or modified.

### Moving the project

The whole repository folder can be copied to another drive or a USB pendrive.
All paths are derived from the application's own location, every path written into a
report is stored repository-relative, and readers re-anchor old absolute paths if the
project has moved. See `RELOCATION_AND_OFFLINE.md`.

---

## 12. Documentation index

| File | Contents |
|---|---|
| `REPOSITORY_AUDIT.md` | Full inventory of the original work and how it was classified |
| `MODEL_VERIFICATION.md` | Checkpoint hashes, metadata, strict-load and forward-pass evidence |
| `WINDOWS_COMPATIBILITY.md` | Per-package Windows status: verified wheel vs verified runtime vs untested |
| `RELOCATION_AND_OFFLINE.md` | Portability and the no-download guarantee, with how each was tested |
| `TEST_REPORT.md` | All 99 test results, plus what could not be tested and why |
| `KNOWN_LIMITATIONS.md` | Every limitation, with impact and mitigation |
| `DEMO_GUIDE.md` | 6-minute audit walkthrough with likely viva questions |
| `DELIVERY_SUMMARY.md` | Final development summary |
| `docs/VIVA_REFERENCE.md` | Concise technical answers for the examination |

---

## Provenance

The four modules, their architectures, training procedures and evaluation results are
the internship work, originally developed in Kaggle notebooks. This application is a
demonstration and analysis layer built afterwards to make that research executable and
examinable on ordinary hardware, without internet access.

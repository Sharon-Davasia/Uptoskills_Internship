# FINAL DEVELOPMENT SUMMARY

**Project:** CCTV Vision AI — Intelligent Surveillance & Incident Analysis System
**Built:** 2026-12-09 · **Branch:** `arena/39125b63-uptoskills-internship`
**Target:** external industrial training audit, 11 December 2026

---

## 1. What was delivered

A complete, locally executable Streamlit application inside a new isolated directory,
`CCTV-Vision-AI/`, built around the four original internship research modules. The
original repository content is untouched — verified in §9.

| # | Deliverable | Status |
|---|---|---|
| 1 | Executable application source | ✅ 49 Python files, 9 pages |
| 2 | Verified checkpoint integration | ✅ **2 / 2 verified by execution** |
| 3 | Working local inference pipelines | ✅ Module A and Module D |
| 4 | Professional user interface | ✅ light design system, WCAG AA text contrast, no external assets |
| 5 | Historical research modules | ✅ Module B and Module C, fully browsable |
| 6 | Generated output videos and reports | ✅ plus a pre-generated backup set |
| 7 | Original research files preserved | ✅ byte-identical, verified by hash |
| 8 | Windows setup and launch scripts | ✅ `setup.bat`, `run.bat` (self-verifying) |
| 9 | Tested dependency requirements | ✅ exact pins, dry-run resolved |
| 10 | Model verification report | ✅ `MODEL_VERIFICATION.md` |
| 11 | Application test report | ✅ `TEST_REPORT.md` — 253/253 passing |
| 12 | Known limitations document | ✅ `KNOWN_LIMITATIONS.md` — 19 items |
| 13 | Demonstration guide | ✅ `DEMO_GUIDE.md` — 6-minute walkthrough |
| 14 | Viva preparation reference | ✅ `docs/VIVA_REFERENCE.md` |
| 15 | Pendrive-ready project folder | ✅ portable paths, verified by moving the tree |
| 16 | Windows compatibility review | ✅ `WINDOWS_COMPATIBILITY.md` — per-package wheel + runtime status |
| 17 | Browser-playable video previews | ✅ `core/video_preview.py` — probes, converts to H.264/yuv420p/faststart, caches; originals untouched |
| 18 | Privacy-safe presentation | ✅ `core/privacy.py` — zero leaks across all nine pages; originals preserved on disk |
| 19 | Complete case export | ✅ whole-case ZIP includes video, frames, reports and an `EXPORT_MANIFEST.txt` |
| 19a | Module D detection correctness | ✅ raw / tracked / untracked counted separately; pre-run diagnostics; per-frame CSV |
| 20 | Relocation & offline evidence | ✅ `RELOCATION_AND_OFFLINE.md` |
| 21 | Navigation correctness | ✅ Quick Launch fixed; all 4 buttons drive page + sidebar |
| 22 | Light theme across all 9 pages | ✅ tokens, charts, native widgets |

---

## 2. Verified model architectures

### Module A — `EvidenceModelV8`

| Property | Value |
|---|---|
| Checkpoint | `TASK-1 .../FULL_FILES/best_model.pth`, 19.85 MB |
| SHA-256 | `24f65552c9434d0744d4028ba36a2af01fdbdf83da5add0501f27b3985bc0fcd` |
| Backbone | torchvision EfficientNet-B0 `.features` (ImageNet-initialised during training) |
| Feature dim | 1280 via `AdaptiveAvgPool2d(1)` |
| Domain conditioning | `feat · dom_scale[d] + dom_bias[d]`, 3 × 1280 embeddings |
| Head | Dropout .55 → 1280→384 → BN → SiLU → Dropout .35 → 384→128 → BN → SiLU → Dropout .20 → 128→2 |
| Aux head | 1280→256 → ReLU → Dropout .30 → 256→3, gradient-reversal (training only) |
| Parameters | 4,929,492 across 380 tensors |
| **Strict load** | **PASS** — 0 missing, 0 unexpected |
| **Forward pass** | **PASS** — `(2,2)` logits, 75.8 ms CPU |
| Output | Binary: 0 = Normal, 1 = Theft-related |

### Module D — YOLO person detector

| Property | Value |
|---|---|
| Checkpoint | `New folder/best_model (2).pt`, 52.28 MB |
| SHA-256 | `d7695d0f22b147f8fdb69493f5aeef176638055aeabed6505e9fcb6b61687f15` |
| Class | `ultralytics.nn.tasks.DetectionModel` |
| Classes | `nc = 1`, `names = {0: 'person'}` — class-0 filter **verified valid** |
| Parameters | 25,856,899 · stride `[8,16,32]` |
| Training base | `yolov8m.pt`, imgsz 640, 50 epochs, AdamW |
| **Forward pass** | **PASS** on real frames |
| Stored metrics | precision 0.905 · recall 0.907 · mAP50 0.965 · mAP50-95 0.826 |

---

## 3. Successful inference tests

All executed on real repository video, on CPU, on 2026-12-09.

| Test | Result |
|---|---|
| Module A video-level (24 frames, 3× TTA + optical flow) | theft, fused 0.8119 (CNN 0.9788, flow 0.1444), 2.6 s |
| Module A from the UI (SN_68 clip) | theft, fused 0.681, vote PASS, verdict panel rendered |
| Module A full evidence capture, 120 frames | 27.5 fps, 1 incident package, clip + 5 key frames + CSV + JSON |
| Module D, 150 frames @ 1280×720 | 812 detections, 23 track IDs, 13 raw alerts, 2.05 fps |
| Module D, 300 frames @ 960×540, stride 2 | 886 detections, 17 raw alerts, 2 grouped incidents, 4.56 fps |
| Module D from the UI | 20 frames, 3 alerts, 8.7 fps |
| Diagnostics self-test | 29 PASS / 2 environment facts / 0 defects |
| End-to-end smoke test | **ALL CHECKS PASSED** |
| Test suite | **253 / 253 passed** |

---

## 4. Live vs archived modules

| Module | Mode | Why |
|---|---|---|
| **A** — Immediate Evidence Capture | **Live** | Checkpoint verified, pipeline recovered, runs on any upload |
| **D** — Zone Violation Detection | **Live** | Checkpoint verified, inference extracted from the training script |
| **B** — Interaction Duration | Archived | Needs a `yolov8n.pt` COCO weight downloaded at run time; not bundled |
| **C** — Occlusion Recovery | Archived | Needs a run-time COCO YOLO weight plus `torchreid`/OSNet |

Module B and C remain fully useful as demonstrations: annotated videos, event and
frame CSVs, metrics JSON (honestly showing NaN), timelines, and 723 parsed recovery-log
events with search and export.

---

## 5. Changes made to the original inference logic

Ten documented items in `REPOSITORY_AUDIT.md` §8. The four that affected output
integrity, each with a regression test:

1. **Duplicate trigger frame** — the START frame was appended to a buffer that already
   contained it, producing duplicate `frame_index` rows (visible in the archived
   Robbery020 JSON, frame 6 twice). Fixed.
2. **Wrong timestamps** — frames were stamped with `datetime.now()` (processing wall
   clock) instead of source-video time. Fixed to `frame_index / source_fps`.
3. **Wrong playback speed** — clips were written at a hardcoded 12 fps. Fixed to the
   source frame rate.
4. **Unflagged truncated incident** — a trailing open incident was saved without
   post-roll and without a flag. Fixed.

Plus: unique run directories, `TemporalZoneViolationDetector` now honours its
`window` argument (was hardcoded `maxlen=20`), fresh tracker state per video, alert
evidence capture, and grouped-incident reporting. **No source threshold was retuned
and no model was altered.**

---

## 6. Missing artifacts and blockers

| # | Item | Impact | Action required |
|---|---|---|---|
| 1 | **Isotonic calibrators** | Module A runs uncalibrated at a provisional 0.50 threshold; historical accuracy does not transfer | None possible — never serialised. Documented and labelled throughout. |
| 2 | **Raw unannotated footage** | Live demos run over existing overlays | **User must supply** 3 clean clips into `samples/raw/` (see that folder's README) |
| 3 | **Module B/C runtime weights** | Those modules stay archived | None — substituting models would misrepresent the work |
| 4 | **Windows execution untested** | Host was Linux | Run `setup.bat` once on the demo laptop and confirm it ends `READY` |
| 5 | **CUDA path untested** | No GPU on host | Automatic; force CPU with `set CCTV_VISION_DEVICE=cpu` to compare |

---

## 7. Known issues

| Severity | Issue | Mitigation |
|---|---|---|
| Medium | Module D ~2 fps on a 2-core CPU at 1080p | Frame stride and processing-width controls; both disclosed in run notes and JSON |
| Medium | Annotated repository clips carry pre-existing overlays | Every clip labelled as a historical output; supply clean footage to remove it |
| Low | `mp4v` fallback if ffmpeg missing | `imageio-ffmpeg` is in requirements; the run summary records which encoder was used |
| Low | Domain must be chosen manually | Documented as a deviation; no validated automatic domain recognition is claimed |
| Low | Live accuracy is never computed | By design — no ground truth exists for uploaded video |

---

## 8. Exact startup instructions

### Windows (the delivery target)

```bat
:: 1. Copy the whole repository folder to the demonstration laptop.
::    CCTV-Vision-AI/ must stay INSIDE the repository: it reads the
::    checkpoints from their original paths one level up.

:: 2. First time only — needs internet
cd CCTV-Vision-AI
setup.bat
::    ends with "READY"

:: 3. Every time — works offline
run.bat
::    opens http://localhost:8501
```

### Linux / macOS

```bash
cd CCTV-Vision-AI
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Verification commands

```bat
.venv\Scripts\python.exe scripts\verify_environment.py
.venv\Scripts\python.exe scripts\inspect_checkpoints.py
.venv\Scripts\python.exe scripts\smoke_test.py
.venv\Scripts\python.exe -m pytest tests\ -q
```

Expected: `READY` · `Total: 2 / 2` · `ALL CHECKS PASSED` · `253 passed`.

---

## 9. Repository protection — final verification

```
$ git status --porcelain
?? CCTV-Vision-AI/

$ git diff --name-only HEAD
(empty)

$ git diff --name-only --diff-filter=D HEAD
(empty)

$ git ls-files --others --exclude-standard | grep -v "^CCTV-Vision-AI/"
(empty)

$ sha256sum "TASK-1 .../FULL_FILES/best_model.pth" "New folder/best_model (2).pt"
24f65552c9434d0744d4028ba36a2af01fdbdf83da5add0501f27b3985bc0fcd  best_model.pth
d7695d0f22b147f8fdb69493f5aeef176638055aeabed6505e9fcb6b61687f15  best_model (2).pt
```

Both hashes match the values recorded at the start of the audit. **No pre-existing
file was created, modified, renamed or deleted.** Checkpoints are referenced at their
original paths and never copied.

---

## 10. How honesty is enforced in the product

These are implemented behaviours, not documentation claims:

- **Checkpoint status is read from live state.** The header badge reflects an actual
  load attempt in the current session; it is never hardcoded.
- **Run buttons are disabled** when a checkpoint fails verification, and the page
  explains why instead of simulating output.
- **Every export carries `execution_mode`**: `"LIVE — generated by this run"` or a
  historical marker.
- **Calibration status appears in three places**: header pill, page warning, and every
  evidence JSON.
- **Missing metrics render as "not available"**, never as zero.
- **The AUC gap (0.9757 → 0.76) and specificity (0.644) are displayed prominently**,
  not buried.
- **Neural vs heuristic is stated on the page**, not just in the docs.
- **Diagnostics distinguishes defects from environment facts** (29 pass, 2 facts,
  0 defects).
- **The demo backup states in its own manifest** that it is pre-generated.

---

## 11. Remaining user actions

| # | Action | Needed for |
|---|---|---|
| 1 | Run `setup.bat` on the demonstration laptop and confirm `READY` | Guarantees the Windows path works before the audit |
| 2 | Add 2–3 clean, unannotated clips to `samples/raw/` | A visually clean live demo without old overlays on top |
| 3 | Read `DEMO_GUIDE.md` once and rehearse the 6-minute flow | Smooth delivery |
| 4 | Decide whether to present Modules B/C as "historical demonstration" or omit them | Sets expectations early, before examiners ask |
| 5 | Optionally record a screen capture as a second fallback | Insurance on the day |
| 6 | Confirm `py -3.11 --version` works before running `setup.bat` | The five newest pins publish no 3.10 wheels |

---

## 12. One-paragraph summary

Both original checkpoints were recovered and verified by execution — the V8
EfficientNet-B0 classifier strict-loads all 380 tensors and runs forward passes, and
the YOLO person detector confirms class 0 is `person` before the `classes=[0]` filter
is trusted. Two complete inference pipelines were rebuilt from the training scripts,
stripped of dataset and Kaggle machinery, and wired to a nine-page local Streamlit
application that runs offline after a one-time setup. Modules B and C are presented as
fully browsable archived demonstrations because their runtime weights are not
available locally, and substituting other models would have misrepresented the work.
The uncalibrated scoring mode, the missing raw footage, the validation/test AUC gap,
the class imbalance and the untested Windows path are all disclosed in the interface
and in seven accompanying reports. 253 tests pass against the real repository artifacts,
no metric is fabricated anywhere, and the original repository is byte-for-byte intact.

# REPOSITORY AUDIT — CCTV Vision AI

**Audit date:** 2026-12-09
**Repository:** `Sharon-Davasia/Uptoskills_Internship`
**Branch audited:** `arena/39125b63-uptoskills-internship` (from `bd36b1f`)
**Auditor role:** Phase 1 inspection performed before any UI code was written.

This document records what is actually in the repository, what each artifact is,
and whether it can drive live inference. Every status below was determined by
loading the file and executing code — not by reading filenames.

---

## 1. Module classification summary

| Module | Task | Classification | Evidence |
|---|---|---|---|
| **A** — Immediate Evidence Capture | Binary frame classification (normal / theft) | **Verified live inference capable** | Checkpoint strict-loads, 380/380 state tensors matched, forward pass executes |
| **D** — Zone Violation Detection | Person detection + tracking + rule-based alerts | **Verified live inference capable** | YOLO checkpoint loads, class 0 = person confirmed, forward pass executes |
| **B** — Interaction Duration Analysis | Proximity/duration analysis of tracked pairs | **Archived demonstration only** | Archived outputs present; no local detector weights for a fresh run |
| **C** — Occlusion Recovery | Appearance-based identity re-attachment | **Archived demonstration only** | Archived video + log present; runtime-downloaded weights and `torchreid` absent |

**Verified checkpoints: 2 of 2.**

---

## 2. Checkpoint inventory

### 2.1 Module A — `TASK-1 T_ID20_IMMEDIATE_EVIDENCE_CAPTURE/FULL_FILES/best_model.pth`

| Property | Value |
|---|---|
| Size | 19.85 MB (20,811,325 bytes) |
| SHA-256 | `24f65552c9434d0744d4028ba36a2af01fdbdf83da5add0501f27b3985bc0fcd` |
| Format | torch zip archive, 386 members, prefix `best_model/` |
| Not an LFS pointer | Confirmed — real binary, decodes as a zip |
| Top-level keys | `epoch`, `model_state_dict`, `val_acc`, `version` |
| `version` | `v8` |
| `epoch` | 22 |
| `val_acc` | 0.9387931034482758 |
| State tensors | 380 |
| Parameters | 4,929,492 |
| Matching architecture | `EvidenceModelV8` from `evidence_capture_FINALISED_CODE_OF_THE_TASK.py` (line 225) |
| **Strict load** | **PASS** — 0 missing, 0 unexpected keys |
| **Forward pass** | **PASS** — input `(2,3,224,224)` + domain ids → output `(2,2)`, 75.8 ms on CPU |
| Output format | 2 logits → softmax → `P(normal), P(theft)` |

Architecture confirmed by tensor shapes: `backbone.*` (EfficientNet-B0 `features`),
`dom_scale.weight` `(3,1280)`, `dom_bias.weight` `(3,1280)`, `cls.1/2/5/6/9.*`
(1280→384→128→2 with BatchNorm), `dom_cls.0/3.*` (1280→256→3). No V5 keys
(`arcface`, `frame_classifier`, `lstm`, `domain_embed`) are present, so this
checkpoint is **not** the V5 architecture that lives in `TASK1_KAGGLE CODE FINAL1.txt`.

### 2.2 Module D — `New folder/best_model (2).pt`

| Property | Value |
|---|---|
| Size | 52.28 MB |
| SHA-256 | `d7695d0f22b147f8fdb69493f5aeef176638055aeabed6505e9fcb6b61687f15` |
| Format | Ultralytics training checkpoint (torch zip), 485 members, prefix `best/` |
| Checkpoint version | `8.4.53` |
| Model class | `ultralytics.nn.tasks.DetectionModel` |
| Task | `detect` |
| Classes | `nc = 1`, `names = {0: 'person'}` |
| Parameters | 25,856,899 |
| Stride | `[8, 16, 32]` |
| Training base | `yolov8m.pt` (from `train_args`) |
| Train imgsz | 640 |
| Date in checkpoint | `2026-05-23T16:14:01` |
| **Class-0 check** | **PASS** — class 0 really is `person`, so `classes=[0]` is correct |
| **Forward pass** | **PASS** — synthetic frame through `predict()` |

Metrics stored inside the checkpoint (from its own validation split):
`precision 0.90541`, `recall 0.90687`, `mAP50 0.96467`, `mAP50-95 0.82649`.

> Note: the architecture is a YOLOv8-magnitude model, but this was established from
> the loaded model's parameter count and `train_args.model`, **not** from the 52 MB
> file size or the filename.

---

## 3. Source file inventory

| File | Lines | Role | Status |
|---|---:|---|---|
| `TASK-1 .../evidence_capture_FINALISED_CODE_OF_THE_TASK.py` | 1,694 | Module A: training + `infer_video` + evidence capture | Source of truth for architecture and inference recipe |
| `TASK-1 .../TASK1_KAGGLE CODE FINAL1.txt` | 1,577 | **Different generation** (`EvidenceCaptureModelV5`) | Not used — does not match the checkpoint |
| `TASK-1 .../FULL_FILES/__notebook_source__.ipynb` | — | Kaggle notebook export | Reference only |
| `zone_violation_detection_cleaned.py` (root) | 1,116 | Module D: dataset prep, pseudo-labelling, training, detection | Inference portion extracted |
| `New folder/zone_violation_detection_cleaned.py` | 1,116 | Byte-identical to the root copy | Verified with `diff` |
| `TASK-2 .../Task2_Main_Finalised_Pipleine_Code.txt` | 1,140 | Module B pipeline | Read for methodology and config |
| `TASK-3 .../CODE..txt` | 662 | Module C tracker/ReID pipeline | Read for methodology and config |
| `New folder/CODE.py` | — | Zone training driver | Not executed |

### Training vs inference boundaries

**Module A (`evidence_capture_FINALISED_CODE_OF_THE_TASK.py`)**
- Training (not used): `FrameDS`, `build_tfs`, `make_loader`, `mine_hard_examples`,
  `run_epoch`, `train_model`, `domain_aware_split`, `extract_frames`, `mixup`,
  `AsymmetricFocalLoss`.
- Calibration (partially recovered): `calibrate` — threshold search recovered, fitted
  isotonic objects **not** recoverable (see §6).
- Inference (adapted): `infer_video`, `compute_flow_score`, `annotate`, `save_clip`,
  `save_incident_structured`, `run_evidence_capture`.
- Kaggle-only (removed): `pip_install`, `/kaggle/working` paths, `get_videos`,
  `plot_history`, `main` orchestration.

**Module D (`zone_violation_detection_cleaned.py`)**
- Training (not used): `extract_frames`, `extract_all_videos`, `prepare_yolo_structure`,
  `three_pass_annotate`, `write_data_yaml`, `safe_epoch_count`, `train_model`,
  `evaluate_accuracy`, `wbf_merge`, teacher/student selection by VRAM.
- Inference (extracted): `TrackInterpolator`, `PersonZoneTracker`,
  `AlertPersistenceManager`, `TemporalZoneViolationDetector`, `build_pixel_zones`,
  `zone_for_point`, `draw_frame`, `run_detection`.
- Kaggle-only (removed): hardcoded `/kaggle/...` paths, dataset discovery, the
  30-video batch loop, package installs.

---

## 4. Preprocessing and output semantics (verified against source)

### Module A
- Decode with OpenCV (BGR) → `cv2.cvtColor(..., BGR2RGB)` → `PIL.Image`.
- Resize to 224×224, `ToTensor()`, ImageNet normalise
  (`mean [0.485,0.456,0.406]`, `std [0.229,0.224,0.225]`).
- Video-level inference applies three TTA transforms: base, deterministic horizontal
  flip, and resize-240 + centre-crop-224.
- Classes: **0 = Normal, 1 = Theft-related**. Binary frame classifier — no boxes, no
  identities.

### Module D
- YOLO `track()` at `conf 0.25`, `iou 0.70`, `imgsz 640`, `classes=[0]`, `persist=True`.
- ROI bands ENTRY `0.00–0.35`, CENTER `0.30–0.70`, EXIT `0.65–1.00` (full height).
  Bands overlap deliberately; `zone_for_point` returns the first match, so ENTRY wins
  in `0.30–0.35` and CENTER wins in `0.65–0.70`.
- Alerts are **heuristic pair rules**, not network output.

---

## 5. Artifacts, media and reports

### Historical reports (all read dynamically by the app)
| Artifact | Content | Status |
|---|---|---|
| `FULL_FILES/accuracy_summary.json` | V8 frame acc 91.59%, video acc 93.18% (41/44), AUC test 0.76 / val 0.9757, CM TN 116 / FP 64 / FN 10 / TP 690, thresholds 0.50/0.44/0.38 | Present, parsed |
| `New folder/accuracy_report.csv` | 30 videos × 10 columns of zone-run statistics | Present, parsed |
| `New folder/video_accuracy_summary.json` | Per-video zone summary | Present, parsed |
| `New folder/alert_log.json` | 24,627 raw historical alert records | Present, parsed |
| `TASK-2 .../batch_run_summary.csv` | 156 rows of Module B batch results | Present, parsed |
| `SN_64/Burglary066/NS_26 *_metrics_summary.json` | Module B metrics | Present — **all NaN**, no ground-truth CSV was used |
| `TASK-3 .../occlusion_recovery_log (7).txt` | 723 log lines → 335 re-attachments, 354 track-lost, 34 new IDs | Present, parsed |

### Media inventory — **all annotated outputs**
| File | Size | Origin |
|---|---|---|
| `TASK-1 .../Robbery020_incident_clip.mp4` | 16.5 MB | V8 evidence capture output (annotated banner) |
| `TASK-1 .../SN_68_incident_clip.mp4` | 1.9 MB | V8 evidence capture output |
| `TASK-1 .../Stealing101_incident_clip.mp4` | 9.8 MB | V8 evidence capture output |
| `TASK-2 .../Burglary066_annotated.mp4` | 5.3 MB | Module B annotated output (320×240) |
| `TASK-2 .../NS_26_annotated.mp4` | 57.6 MB | Module B annotated output |
| `TASK-2 .../SN_64_annotated.mp4` | 18.1 MB | Module B annotated output (3840×2160) |
| `TASK-3 .../output (9).mp4` | 57.4 MB | Module C annotated output (1920×1080) |

### 🔴 BLOCKER — no raw, unannotated source footage

**Every video file in the repository is an output of the original pipelines**, with
overlays already burned in. A repository scan for files without annotation markers
(`annotated`, `incident_clip`, `output`, `final`, `_vis`) returned **zero** results.

Consequences, enforced in the application:
1. Running live inference on these clips is genuine inference on genuine pixels, but
   the existing overlays belong to the earlier run. They are never presented as the
   new run's output.
2. The UI labels these clips as annotated historical outputs wherever they appear.
3. Requested from the user: at least one raw incident clip, one raw normal-activity
   clip and one multi-person clip, to be placed in `CCTV-Vision-AI/samples/raw/`.
   The app will use them automatically through the upload control.

---

## 6. Calibration artifacts — searched, not found

The V8 pipeline fitted one `sklearn.isotonic.IsotonicRegression` **per domain** inside
`calibrate()` and then searched per-domain thresholds. Neither the fitted regressors
nor their parameters were written to `best_model.pth`, which stores only
`epoch / model_state_dict / val_acc / version`.

Search performed across the whole repository for `*isotonic*`, `*calib*`,
`*calibrat*`, `*threshold*`, `*.pkl`, `*.joblib`, `*.pickle` (excluding `.git` and the
application directory): **no fitted calibration object exists**. The only surviving
evidence is the threshold numbers in `accuracy_summary.json`.

**Decision:** the application runs in an explicitly labelled **uncalibrated mode** with
a provisional raw-softmax threshold of 0.50. The historical thresholds are displayed
as historical context and are **not** applied to raw scores. Every result carries a
calibration-status indicator.

---

## 7. Kaggle-specific dependencies found

| Dependency | Where | Resolution |
|---|---|---|
| `pip install` calls at import time | Both training scripts | Not executed; dependencies pinned in `requirements.txt` |
| `/kaggle/working/...` paths | Both scripts; `best_model_path` in the zone script | Replaced by project-relative `outputs/` |
| Kaggle dataset discovery (`/kaggle/input/...`) | Both scripts | Removed; domain is user-selected |
| Runtime download of `yolov8n.pt` (Module B) | `Task2` pipeline | Not available offline → Module B stays historical |
| Runtime download of COCO YOLO + `torchreid` (Module C) | `CODE..txt` | Not available offline → Module C stays historical |
| GPU-first device logic (`device 0`) | Zone script | Replaced with automatic CUDA detection + CPU fallback |

---

## 8. Bugs identified in the original code

| # | Location | Problem | Treatment |
|---|---|---|---|
| 1 | `save_incident_structured` / `run_evidence_capture` | START frame appended twice (`list(roll) + [annotate(frame,...)]` where `roll` already held that frame), producing duplicate `frame_index` rows — visible in `Robbery020` JSON where `frame_index: 6` appears twice | **Fixed** — the buffered frame is replaced, never duplicated |
| 2 | `run_evidence_capture` | `ts_frame = datetime.now()` used as the frame timestamp | **Fixed** — source time `frame_index / source_fps` |
| 3 | `save_clip` | Fixed `fps=12` regardless of source fps → wrong playback speed | **Fixed** — source fps |
| 4 | `run_evidence_capture` | Trailing open incident saved without post-roll and without a flag | **Fixed** — saved and flagged `truncated` |
| 5 | `run_evidence_capture` | Output folder/`stem` could collide across runs (`stem[:35]`) | **Fixed** — unique run ids |
| 6 | `TemporalZoneViolationDetector.__init__` | `window`/`threshold` arguments ignored; deque hardcoded `maxlen=20` | **Fixed** — arguments honoured (default 15 from CONFIG) |
| 7 | `run_detection` | Module-level tracker/persistence state reused across a 30-video loop | **Fixed** — fresh instances per video |
| 8 | `run_detection` | `vid_acc` reported `alerts` only; no per-frame statistics exported | **Extended** — richer statistics + CSV/JSON exports |
| 9 | `compute_per_video_accuracy` | `video_score` computed and reported as if it were performance | **Unchanged numerically**, but relabelled in the UI as a heuristic detection-quality score, not accuracy |
| 10 | Both scripts | Windows-hostile absolute paths and side-effectful imports | **Isolated** — nothing outside `CCTV-Vision-AI/` executes |

---

## 9. Conflicting or duplicated implementations

| Item | Conflict | Resolution |
|---|---|---|
| `EvidenceModelV8` vs `EvidenceCaptureModelV5` | Two generations in the same task folder | V8 used; proven by checkpoint metadata and tensor shapes |
| `zone_violation_detection_cleaned.py` (root) vs `New folder/` copy | Byte-identical (verified) | Root copy used as the reference source |
| `CODE.py` vs `zone_violation_detection_cleaned.py` | Training driver vs full pipeline | Not needed — both are training-side |

---

## 10. Live inference test results (Phase 1 exit gate)

| Test | Result |
|---|---|
| V8 strict state-dict load | PASS (0 missing / 0 unexpected) |
| V8 forward pass on real tensor | PASS — `(2,2)` output |
| V8 video-level inference on `Robbery020_incident_clip.mp4` | PASS — 24 frames, fused score 0.812 → theft, 2.6 s |
| V8 full evidence capture (120 frames) | PASS — 1 incident package, 27.5 fps on CPU |
| YOLO checkpoint load and class check | PASS — `{0: 'person'}`, `nc=1` |
| YOLO forward pass | PASS |
| YOLO full pipeline on `output (9).mp4` (150 frames) | PASS — 812 person detections, 13 raw alerts, 2.05 fps at 1280×720 |
| YOLO full pipeline, stride 2 + 960 px (300 frames) | PASS — 4.56 fps, 17 raw alerts |

**Phase 1 exit condition satisfied: two checkpoints perform verified inference.**
UI development began only after this gate.

---

## 11. Repository protection verification

```
$ git status --porcelain
?? CCTV-Vision-AI/

$ git diff --name-only --diff-filter=D HEAD
(empty)

$ git diff --stat HEAD -- . ':!CCTV-Vision-AI'
(empty)
```

No pre-existing file was created, modified, renamed or deleted. All application
code, outputs and documentation live inside the new `CCTV-Vision-AI/` directory.
Original checkpoints and media are referenced in place and never copied.

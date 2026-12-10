# MODEL VERIFICATION REPORT

**Verified:** 2026-12-09
**Environment:** Python 3.11.2 · PyTorch 2.3.1+cu121 · torchvision 0.18.1 · Ultralytics 8.4.53 · OpenCV 5.1.0 · CPU-only (no CUDA device)
**Device used for verification:** `cpu`

This report records what was actually executed. Commands to reproduce are given at
the end. A model is marked verified only where the checkpoint was loaded with strict
tensor matching and a forward pass completed.

---

## Result summary

| # | Checkpoint | Architecture | Strict load | Forward pass | Verdict |
|---|---|---|---|---|---|
| 1 | `FULL_FILES/best_model.pth` | `EvidenceModelV8` (EfficientNet-B0) | ✅ PASS | ✅ PASS | **VERIFIED** |
| 2 | `New folder/best_model (2).pt` | `DetectionModel` (YOLOv8-magnitude, 1 class) | n/a (Ultralytics loader) | ✅ PASS | **VERIFIED** |

**2 / 2 checkpoints verified. Both fully local, both CPU-capable, both CUDA-compatible.**

---

## 1. Module A — EvidenceModelV8

### Identity

| Field | Observed |
|---|---|
| Path | `TASK-1 T_ID20_IMMEDIATE_EVIDENCE_CAPTURE/FULL_FILES/best_model.pth` |
| Size | 20,811,325 bytes (19.85 MB) |
| SHA-256 | `24f65552c9434d0744d4028ba36a2af01fdbdf83da5add0501f27b3985bc0fcd` |
| Container | zip; 386 members; pickle at `best_model/data.pkl` |

### Metadata read from the checkpoint

```
epoch   = 22
version = 'v8'
val_acc = 0.9387931034482758
keys    = ['epoch', 'model_state_dict', 'val_acc', 'version']
```

The presence of `version: 'v8'` plus EfficientNet-shaped tensor keys confirms this
belongs to `EvidenceModelV8`, not to `EvidenceCaptureModelV5`.

### Architecture verification

Reconstructed in `inference/evidence_capture/architecture.py` directly from the class
definition at line 225 of the original source:

| Component | Structure | Confirmed by |
|---|---|---|
| Backbone | `torchvision.models.efficientnet_b0().features` | `backbone.*` keys |
| Pool | `AdaptiveAvgPool2d(1)` → flatten | — |
| Feature dim | 1280 | `cls.1.weight` shape `(384, 1280)` |
| Domain scale | `Embedding(3, 1280)`, init ones | `dom_scale.weight` `(3, 1280)` |
| Domain bias | `Embedding(3, 1280)`, init zeros | `dom_bias.weight` `(3, 1280)` |
| Classification head | Dropout .55 → Linear 1280→384 → BN → SiLU → Dropout .35 → Linear 384→128 → BN → SiLU → Dropout .20 → Linear 128→2 | `cls.1/2/5/6/9.*` |
| Domain head | Linear 1280→256 → ReLU → Dropout .30 → Linear 256→3 | `dom_cls.0/3.*` |

Total parameters in the checkpoint: **4,929,492** (the ImageNet classifier head is
correctly absent — only `features` was kept).

### Load test

```python
model = EvidenceModelV8(num_classes=2, num_domains=3)
result = model.load_state_dict(state_dict, strict=True)
```

```
missing_keys    = []
unexpected_keys = []
result          = <All keys matched successfully>
```

No `strict=False` is used anywhere in the codebase. If the architecture ever drifts
from the checkpoint, loading raises and the UI reports the mismatch.

### Forward pass

```
input  : torch.zeros(2, 3, 224, 224), domain ids [0, 1]
output : (2, 2) logits
latency: 75.8 ms (CPU, batch 2)
finite : True
```

Gradient checking: the model is created with `weights=None` for the backbone because
the trained checkpoint supplies all 380 tensors. This removes any ImageNet download
and makes loading work offline.

### Live inference executed on real video

| Test | Video | Result |
|---|---|---|
| Video-level classification | `Robbery020_incident_clip.mp4` | 24 frames sampled, CNN trimmed 0.9788, flow 0.1444, fused 0.8119 → **theft**, vote PASS, 2.6 s |
| Full evidence capture (120 frames) | same | 27.5 fps, 1 incident package written, clip + 5 key frames + CSV + JSON |
| Evidence capture, 40 frames | `Burglary066_annotated.mp4` | Completed; outputs validated by tests |

### Calibration status — NOT RECOVERED

| Aspect | Finding |
|---|---|
| What the original did | Fitted `IsotonicRegression` per domain, then searched a threshold in `[0.20, 0.92]` maximising `√(Fβ_normal · Fβ_theft)`, floored at `MIN_THRESH` |
| What was serialised | Nothing — the checkpoint holds only weights and three scalars |
| Search performed | `*isotonic*`, `*calib*`, `*calibrat*`, `*threshold*`, `*.pkl`, `*.joblib`, `*.pickle` across the repository |
| Artifacts found | **0** |
| Consequence | The app runs **uncalibrated**: raw softmax compared against a provisional threshold of **0.50** |
| Historical thresholds retained | gaurav 0.50 · kipshidze 0.44 · dcsass 0.38 — displayed as historical context only, never applied to raw scores |

The interface shows an amber "Uncalibrated mode" indicator in the global header and a
warning panel on the Module A page. The historical accuracy figures are explicitly
stated **not** to transfer to this configuration.

---

## 2. Module D — Zone violation YOLO detector

### Identity

| Field | Observed |
|---|---|
| Path | `New folder/best_model (2).pt` |
| Size | 54,822,050 bytes (52.28 MB) |
| SHA-256 | `d7695d0f22b147f8fdb69493f5aeef176638055aeabed6505e9fcb6b61687f15` |
| Container | zip; 485 members; pickle at `best/data.pkl` |
| Ultralytics checkpoint version | `8.4.53` |
| Date stamp | `2026-05-23T16:14:01.805315` |

### Architecture verification — determined from the loaded object, not the filename

| Field | Observed | How established |
|---|---|---|
| Task | `detect` | `YOLO(...).task` |
| Model class | `ultralytics.nn.tasks.DetectionModel` | `type(model.model)` |
| Classes | `nc = 1`, `names = {0: 'person'}` | `model.names` |
| Parameters | 25,856,899 | summed over `model.model.parameters()` |
| Stride | `[8, 16, 32]` | `model.model.stride` |
| Training base | `yolov8m.pt` | `ckpt['train_args']['model']` |
| Train imgsz | 640 | `ckpt['train_args']['imgsz']` |
| Batch / epochs | 32 / 50 | `ckpt['train_args']` |
| Optimiser | AdamW, lr0 3e-4 | `ckpt['train_args']` |

Model summary printed by Ultralytics: `170 layers, 25,856,899 parameters, 79.1 GFLOPs`.

The parameter count and `train_args.model` establish the YOLOv8-magnitude
architecture. The `.pt` extension and 52 MB size alone would not have been sufficient
evidence, and were not used as such.

### Class-0 correctness check

The original pipeline calls `model.track(..., classes=[0])`. This is only valid if
class 0 is a person.

```
model.names == {0: 'person'}   →  classes=[0] is CORRECT
```

Verification is automated: `person_class_is_zero` is recorded in the registry and a
diagnostics check fails loudly if it ever becomes false.

### Forward pass

```
input  : np.zeros((480, 640, 3), uint8) with a grey rectangle
output : 1 Results object, boxes tensor shape (0, 6) — no persons on a blank frame, as expected
latency: ~734 ms first call (includes warm-up), then ~600 ms per frame at imgsz 640 on CPU
```

### Live pipeline executed on real video

| Test | Video | Result |
|---|---|---|
| 150 frames, 1280×720, stride 1 | `output (9).mp4` | 812 person detections, 23 unique track IDs, max 15 concurrent, 13 raw alerts, 2.05 fps |
| 300 frames, 960×540, stride 2 | same | 886 detections, 151 of 300 frames analysed, 17 raw alerts, 2 grouped incidents, 4.56 fps |

### Metrics stored inside the checkpoint

Reported by Ultralytics on the model's own validation split during training:

| Metric | Value |
|---|---|
| precision(B) | 0.90541 |
| recall(B) | 0.90687 |
| mAP50(B) | 0.96467 |
| mAP50-95(B) | 0.82649 |

**Scope:** these measure **person detection** quality. They say nothing about whether
the zone-violation rules produce correct alerts. The application presents them with
that caveat attached.

---

## 3. What is *not* verified and why

| Item | Status | Reason |
|---|---|---|
| Module B live inference | **Not enabled** | The pipeline expects a generic `yolov8n.pt` COCO weight downloaded at run time. No such weight ships with the repository, and substituting another detector would not be the same experiment. |
| Module C live inference | **Not enabled** | Needs a run-time COCO YOLO weight plus `torchreid`/OSNet. Neither is bundled. |
| CUDA execution | **Not executed** | The verification host has no GPU. Device selection is implemented and unit-tested for the CPU path; the CUDA path uses the same code with `device='cuda'`. |
| Windows execution | **Not executed** | Verification ran on Linux. `setup.bat` / `run.bat` were written and syntax-reviewed but not run on Windows. This limitation is restated in `TEST_REPORT.md` and `KNOWN_LIMITATIONS.md`. |
| Historical accuracy reproduction | **Not attempted** | Requires the original Kaggle datasets plus the lost isotonic calibrators. Nothing is re-measured or re-derived. |

---

## 4. Reproducing this verification

```bat
REM Windows, from CCTV-Vision-AI\
setup.bat
.venv\Scripts\activate
python scripts\inspect_checkpoints.py
python scripts\build_registry.py
python scripts\smoke_test.py
python -m pytest tests\test_checkpoint_loading.py -v
```

```bash
# Linux / macOS
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/inspect_checkpoints.py
python scripts/build_registry.py
python scripts/smoke_test.py
```

`scripts/inspect_checkpoints.py` prints hashes, metadata, key counts and load results
without executing the UI. `scripts/build_registry.py` regenerates
`models/registry.json` from live verification.

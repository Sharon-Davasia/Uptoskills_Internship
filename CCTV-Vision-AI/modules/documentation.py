"""Technical Documentation — architecture, preprocessing, workflow, provenance."""
from __future__ import annotations

import streamlit as st

from core import config, ui
from core.historical import discover_media
from core.model_registry import load_registry
from inference.evidence_capture.preprocessing import describe_preprocessing


def _pipeline_diagram() -> str:
    return """
    <div style="font-family:var(--mono);font-size:.735rem;line-height:1.75;
                background:rgba(13,20,32,.75);border:1px solid var(--line);
                border-radius:10px;padding:.95rem 1.1rem;overflow-x:auto;white-space:pre;color:#c3cfdd">
<span style="color:#8adcf2">SOURCE VIDEO</span>  ──▶  OpenCV VideoCapture (BGR)
                    │
      ┌─────────────┴──────────────┐
      ▼                            ▼
<span style="color:#8adcf2">MODULE A · classifier</span>            <span style="color:#8adcf2">MODULE D · detector</span>
BGR → RGB → PIL              frame (≤1280px wide)
resize 224×224               │
ImageNet normalise           YOLO person boxes (cls 0)
│                            │
3× TTA: base / flip / crop   BoT-SORT persistent IDs
│                            │
P(theft) per frame           TrackInterpolator (gap ≤ 8)
│                            │
10% trimmed mean             ROI zone assignment
+ optical flow (20%)         │
│                            pair distance + motion rules
temporal vote (6-frame)      │
+ ensemble margin            alert persistence (60 frames)
│                            │
<span style="color:#2fbf71">▼</span>                            <span style="color:#2fbf71">▼</span>
video verdict                annotated video + alert CSV/JSON
│
incident episodes ──▶ clip + key frames + evidence CSV/JSON
    </div>
    """


def render(device) -> None:
    ui.page_title(
        "Technical Documentation",
        "Architectures, preprocessing, inference workflow and provenance of every component",
    )

    registry = load_registry()
    models = {m["id"]: m for m in registry.get("models", [])}
    ev = models.get("evidence_capture_v8", {})
    zv = models.get("zone_violation_yolo", {})

    tabs = st.tabs([
        "Data flow", "Module A", "Module D", "Modules B & C",
        "Provenance", "Glossary",
    ])

    # ------------- data flow -------------
    with tabs[0]:
        ui.section("End-to-end pipeline")
        ui.html_block(_pipeline_diagram())
        ui.callout(
            "Module A and Module D are independent. A runs a classification model on whole "
            "frames and produces no bounding boxes. D runs a person detector and then applies "
            "hand-written rules. Neither module consumes the other's output.",
            "info",
        )
        ui.section("What is neural, what is algorithmic")
        ui.kv_table([
            ("Trained network", "EfficientNet-B0 classifier (Module A) · YOLO detector (Module D)"),
            ("Learned post-processing", "domain embeddings, classifier head, aux domain head"),
            ("Deterministic post-processing", "TTA averaging, trimmed mean, optical flow fusion, "
                                              "temporal voting, margin check"),
            ("Hand-written rules", "ROI zone bands, pairwise proximity, motion triggers, "
                                   "alert persistence, interaction-duration scoring"),
            ("Third-party tracking", "Ultralytics BoT-SORT (Module D), Kalman + IoU gating (Module C)"),
        ])

    # ------------- module A -------------
    with tabs[1]:
        ui.section("EvidenceModelV8")
        ui.kv_table([
            ("Source definition", ev.get("architecture_source", "—")),
            ("Backbone", "torchvision EfficientNet-B0, `.features` only, ImageNet initialisation "
                         "in the original training run"),
            ("Pooling", "AdaptiveAvgPool2d(1) → flatten → 1280-d"),
            ("Domain conditioning", "feat = feat · dom_scale[d] + dom_bias[d]"),
            ("Classifier", "1280 → 384 → 128 → 2 with BatchNorm, SiLU, dropout 0.55/0.35/0.20"),
            ("Auxiliary head", "1280 → 256 → 3 with a gradient-reversal layer (training only)"),
            ("Parameters", f"{ev.get('parameter_count', 0):,}"),
            ("Checkpoint metadata", str(ev.get("checkpoint_metadata", {}))),
            ("Strict load", str(ev.get("strict_load_ok"))),
            ("Forward pass", str(ev.get("forward_pass_ok"))),
        ])

        ui.section("Preprocessing at inference")
        pp = describe_preprocessing()
        ui.kv_table([
            ("Decode", pp["decode"]),
            ("Colour", pp["colour"]),
            ("Resize", pp["resize"]),
            ("Mean", str(pp["normalise_mean"])),
            ("Std", str(pp["normalise_std"])),
            ("Evidence transform", pp["evidence_capture_transform"]),
        ])
        st.markdown('<div class="cva-tiny">TTA variants applied during video-level scoring:</div>',
                    unsafe_allow_html=True)
        for t in pp["tta"]:
            st.markdown(f'<div class="cva-tiny">· {ui.esc(t)}</div>', unsafe_allow_html=True)

        ui.section("Scoring recipe")
        ui.kv_table([
            ("Frame sampling", f"{config.EVIDENCE_N_FRAMES} evenly spaced frames"),
            ("Per-frame score", "mean of the 3 TTA softmax outputs"),
            ("Trimmed mean", "sorted scores, drop 10% at each end, average → CNN score"),
            ("Optical flow", "Farneback magnitude on 6 frame pairs, sigmoid-mapped → flow score"),
            ("Fusion", f"({1 - config.EVIDENCE_FLOW_WEIGHT:.2f} × CNN) + "
                       f"({config.EVIDENCE_FLOW_WEIGHT:.2f} × flow) → fused score"),
            ("Temporal vote", f"any {config.EVIDENCE_VOTE_WINDOW}-frame window with ≥ "
                              f"{config.EVIDENCE_VOTE_REQUIRED[0]} positives (domain 0)"),
            ("Ensemble margin", f"{config.EVIDENCE_ENS_MARGIN[0]:.2f} on top of the threshold"),
            ("Decision", "alert only when vote passes AND fused score ≥ threshold + margin"),
        ])

        ui.section("Evidence extraction")
        ui.kv_table([
            ("Streaming", "every frame, resized to 640×480 as in the original"),
            ("Pre-roll buffer", f"{config.EVIDENCE_PRE_EVENT_FRAMES} frames"),
            ("Post-roll", f"{config.EVIDENCE_POST_EVENT_FRAMES} frames"),
            ("Episode rule", "trigger opens an episode; it closes after the post-roll elapses"),
            ("Clip encoding", "H.264 via ffmpeg when available, else OpenCV mp4v (disclosed)"),
            ("Timestamps", "frame_index / source_fps — source time, never wall-clock"),
            ("Bug fixes", "duplicate START frame removed, source-fps playback, unique indices, "
                          "unique output folders"),
        ])

    # ------------- module D -------------
    with tabs[2]:
        ui.section("YOLO detector")
        meta = zv.get("checkpoint_metadata", {})
        ui.kv_table([
            ("Source pipeline", zv.get("architecture_source", "—")),
            ("Task", str(zv.get("task", "detect"))),
            ("Classes", str(meta.get("class_names", {}))),
            ("Parameters", f"{meta.get('parameter_count', 0):,}"),
            ("Training base", str(meta.get("trained_from"))),
            ("Stride", str(meta.get("stride"))),
            ("Inference size", f"{config.ZONE_IMGSZ} px"),
            ("Thresholds", f"conf {config.ZONE_CONFIDENCE} · NMS IoU {config.ZONE_IOU}"),
            ("Class filter", "classes=[0] — verified that class 0 is person"),
        ])

        ui.section("Zones and rules")
        ui.kv_table([
            ("ROI bands", " · ".join(f"{z['name']} {z['x1']:.2f}–{z['x2']:.2f}"
                                     for z in config.ZONE_ROI)),
            ("Overlap policy", "first match in list order wins, so ENTRY beats CENTER in the "
                               "0.30–0.35 overlap"),
            ("Proximity radius", f"(box width / 2) × {config.ZONE_SCALE}"),
            ("bike trigger", "in-zone for 1–12 frames, max speed > 7 px, approach > 1.5 px, "
                             "≥1 window hit"),
            ("grab_run trigger", "just left the zone, max speed > 12 px, 2–12 window hits"),
            ("Alert persistence", f"{config.ZONE_ALERT_HOLD_FRAMES} frames with EMA α "
                                  f"{config.ZONE_CONF_EMA_ALPHA}"),
            ("ID semantics", "tracker IDs are temporary within-video identifiers"),
        ])

        ui.section("Behavioural changes from the original")
        for change in [
            ("Tracker state reset", "fresh interpolator, zone tracker, detector and persistence "
                                    "manager per video; the original reused module-level objects."),
            ("Temporal detector window", "the constructor arguments window/threshold were ignored "
                                         "(hardcoded deque maxlen=20); they are now honoured."),
            ("Frame stride option", "optional, off by default. When enabled, the network runs every "
                                    "Nth frame while the output video keeps every source frame, and "
                                    "the run summary states the stride."),
            ("Processing downscale", "frames wider than the configured cap are resized for "
                                     "annotation and encoding only; detection still runs at imgsz "
                                     f"{config.ZONE_IMGSZ}. The source resolution is recorded."),
            ("Alert evidence capture", "every alert stores max speed, approach, frames-in-zone and "
                                       "window hits so a rule firing can be audited."),
            ("Grouped incidents", "raw per-frame alerts are additionally grouped into incidents "
                                  "(90-frame gap) without altering the raw records."),
        ]:
            st.markdown(
                f'<div class="cva-callout info"><span class="ttl">{ui.esc(change[0])}</span>'
                f'{ui.esc(change[1])}</div>',
                unsafe_allow_html=True,
            )

    # ------------- modules B/C -------------
    with tabs[3]:
        ui.section("Module B · Interaction Duration Analysis")
        ui.kv_table([
            ("Detector", "YOLOv8n (COCO) at conf 0.25 — downloaded at runtime in the original"),
            ("Tracking", "persistent multi-person IDs"),
            ("Normalisation", "centre distance ÷ frame height"),
            ("Smoothing", "5-frame window, 0.6 majority ratio"),
            ("Event end", "4 grace frames of separation"),
            ("Suspicion score", "0.30·approach + 0.30·separation + 0.20·motion + 0.20·short_duration"),
            ("Score threshold", "0.62"),
            ("Suspicious duration", "1.6 s"),
            ("Execution mode here", "historical demonstration (archived outputs)"),
        ])
        ui.callout(
            "The original pipeline evaluates precision/recall only when a ground-truth CSV is "
            "provided. None was provided for the archived cases, so their metrics files contain "
            "NaN. The application reports those as unavailable.",
            "warn",
        )

        ui.section("Module C · Occlusion Recovery")
        ui.kv_table([
            ("Detector", "YOLO, imgsz 1280, conf 0.10, high-confidence gate 0.35"),
            ("ReID", "OSNet via torchreid (preferred), ResNet50 fallback"),
            ("Similarity", "0.62 (OSNet) / 0.48 (ResNet) with 0.05 margin, EMA α 0.4"),
            ("Track lifetime", "MAX_AGE 90, LONG_TTL 300, N_INIT 3"),
            ("Association", "stage 1 IoU 0.7 + cosine 0.45 at cost ≤ 0.35; stage 2 IoU 0.6"),
            ("Constraints", "max re-attach distance 260 px, max motion mismatch 180"),
            ("Feature bank", "20 descriptors per identity"),
            ("Execution mode here", "historical demonstration (archived output + parsed log)"),
        ])

    # ------------- provenance -------------
    with tabs[4]:
        ui.section("Original research artefacts (read-only)")
        media = discover_media()
        ui.kv_table([
            ("Module A source", config.rel(config.EVIDENCE_SOURCE)),
            ("Module A checkpoint", config.rel(config.EVIDENCE_CHECKPOINT)),
            ("Module A report", config.rel(config.EVIDENCE_ACCURACY_SUMMARY)),
            ("Module D source", config.rel(config.ZONE_SOURCE)),
            ("Module D checkpoint", config.rel(config.ZONE_CHECKPOINT)),
            ("Module D report", config.rel(config.ZONE_ACCURACY_REPORT)),
            ("Module B source", config.rel(config.TASK2_SOURCE)),
            ("Module C source", config.rel(config.TASK3_SOURCE)),
            ("Module C log", config.rel(config.TASK3_LOG)),
        ])

        ui.section("Available media", "Every clip is an output of the original pipelines")
        rows = [(a.label, f"{a.module} · {a.size_bytes / 1e6:.1f} MB · {a.kind}") for a in media]
        if rows:
            ui.kv_table(rows)
        ui.callout(
            "No unannotated source footage exists in this repository. Every available video "
            "already has overlays burned in by the original pipelines. Running new inference on "
            "them is genuine inference — but the existing overlays belong to the earlier run and "
            "must not be read as output of the current one. To demonstrate on clean footage, "
            "supply a raw clip and place it in <span class='cva-mono'>samples/raw/</span>.",
            "warn", title="Raw footage is missing",
        )

        ui.section("Application layer")
        ui.callout(
            "This Streamlit application, the inference harness, the calibration-status module, "
            "the report generators, the evidence browser and the diagnostics were written after "
            "the internship to make the research executable and examinable. The models, data "
            "pipelines, training procedures and evaluations are the internship work.",
            "info",
        )

    # ------------- glossary -------------
    with tabs[5]:
        terms = [
            (".pth / .pt",
             "PyTorch serialisation formats. `.pth` here is a plain dict saved by torch.save "
             "containing epoch/model_state_dict/val_acc/version. `.pt` here is an Ultralytics "
             "training checkpoint with model, EMA, optimizer state and training args. The "
             "extension alone tells you nothing — both are zip archives with a pickle inside."),
            ("EfficientNet-B0",
             "A convolutional backbone using compound-scaled MBConv blocks. Here only its "
             "feature extractor is used; the original ImageNet classifier head is discarded."),
            ("Binary classification",
             "The Module A network outputs two logits, normal and theft-related. It labels a "
             "whole frame — it does not locate anything."),
            ("Domain adaptation",
             "The classifier carries three learned domain embeddings. A domain index selects "
             "which scale/bias pair is applied to the 1280-d feature, compensating for dataset "
             "differences. A gradient-reversal auxiliary head discouraged domain-specific "
             "features during training."),
            ("Temporal voting",
             "A decision is only taken if enough of the recent frames individually cross the "
             "threshold. This suppresses isolated spurious high scores."),
            ("Optical flow",
             "Farneback dense flow estimates pixel motion between frames. Its magnitude enters "
             "the fused score at 20%, so low-motion misses can still be caught."),
            ("Tracking",
             "Assigning a persistent ID to each detected person across frames. IDs are local to "
             "one video and reset on every run."),
            ("Occlusion recovery",
             "When a track disappears behind an obstacle, appearance embeddings let the tracker "
             "re-attach the same identity when the person reappears, instead of creating a new "
             "one."),
            ("Calibration",
             "Mapping raw model scores onto empirically meaningful probabilities, here via "
             "per-domain isotonic regression. It changes scores, not weights — and it is absent "
             "from this build because the fitted objects were never saved."),
            ("Inference without retraining",
             "Loading trained weights and running forward passes only. No gradients, no weight "
             "updates, no data required beyond the input video."),
            ("Historical vs live metrics",
             "Historical metrics were measured once, during the internship, with ground truth. "
             "Live output here has no ground truth, so it reports scores and rule firings — "
             "never accuracy."),
        ]
        for term, definition in terms:
            st.markdown(
                f'<div style="margin-bottom:.75rem">'
                f'<div style="font-size:.84rem;font-weight:600;color:#e8eef6">{ui.esc(term)}</div>'
                f'<div class="cva-tiny" style="margin-top:.15rem">{ui.esc(definition)}</div></div>',
                unsafe_allow_html=True,
            )

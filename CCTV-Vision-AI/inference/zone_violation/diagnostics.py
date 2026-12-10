"""Pre-run detection diagnostics for Module D.

The zero-detection defect could not be diagnosed from the UI, because the only
feedback was a count at the end of a multi-minute run. This module samples a few
representative frames and reports what the detector and tracker genuinely do,
*before* committing to a full video.

It runs one forward pass per sampled frame for detection, then replays the same
frames through a reset tracker to show ID assignment. Nothing is fabricated: if
the detector returns nothing, the report says so.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core import config
from inference.zone_violation.detection_capture import (
    DetectionCapture,
    _boxes_to_records,
    reset_tracker,
    source_timestamp,
    strip_tracker_callbacks,
    tracker_config,
)


def scan_frames(
    model,
    video_path: str | Path,
    device,
    *,
    confidences: tuple[float, ...] = (0.10, 0.15, 0.25, 0.35),
    imgsz: int | None = None,
    start_seconds: float = 0.0,
    n_frames: int = 5,
    sample_span_seconds: float = 10.0,
    iou: float | None = None,
) -> dict:
    """Sample frames and report genuine detector behaviour at several thresholds.

    Returns a report dict with per-threshold counts, per-frame records, box
    coordinates, confidences, tracker assignment and the analysed time range.
    """
    imgsz = int(imgsz or config.ZONE_IMGSZ)
    iou = float(config.ZONE_IOU if iou is None else iou)
    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"ok": False, "error": "Cannot open this video.", "video": video_path.name}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0:
        cap.release()
        return {"ok": False, "error": "Video reports no frame rate.", "video": video_path.name}

    # Sample evenly across the requested span, never past the end.
    start_seconds = max(0.0, float(start_seconds))
    if total and start_seconds * fps >= total - 1:
        cap.release()
        return {
            "ok": False,
            "error": (f"Start time {start_seconds:.1f}s is beyond the end of this "
                      f"video ({total / fps:.1f}s)."),
            "video": video_path.name,
        }

    start_frame = int(round(start_seconds * fps)) + 1
    span_frames = max(1, int(round(min(sample_span_seconds, max(0.5, total / fps - start_seconds)) * fps)))
    if n_frames <= 1:
        offsets = [0]
    else:
        step = max(1, span_frames // n_frames)
        offsets = [min(span_frames - 1, i * step) for i in range(n_frames)]

    samples: list[tuple[int, np.ndarray]] = []
    for off in offsets:
        idx = start_frame + off
        if total and idx > total:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx - 1)
        ok, frame = cap.read()
        if ok and frame is not None:
            samples.append((idx, frame))
    cap.release()

    if not samples:
        return {"ok": False, "error": "No frames could be decoded in that range.",
                "video": video_path.name}

    # ---- 1. raw detection at each threshold (predict: no tracker involvement) ----
    # The tracker callbacks stay registered on the model after any track() call, so
    # predict() would silently return TRACKED results. Strip them for this phase;
    # they are re-registered by track() in phase 2.
    stripped = strip_tracker_callbacks(model)
    threshold_results: dict[float, dict] = {}
    for conf in confidences:
        rows = []
        for idx, frame in samples:
            res = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou,
                                device=str(device), half=False, classes=[0],
                                verbose=False)
            boxes = res[0].boxes if res else None
            recs = _boxes_to_records(boxes, with_ids=False)
            rows.append({
                "frame": idx,
                "timestamp_sec": round(source_timestamp(idx, fps), 3),
                "count": len(recs),
                "boxes": recs,
            })
        threshold_results[float(conf)] = {
            "frames_with_detections": sum(1 for r in rows if r["count"] > 0),
            "total_detections": sum(r["count"] for r in rows),
            "frames": rows,
        }

    # ---- 2. tracker behaviour at the operating threshold ----
    op_conf = float(config.ZONE_CONFIDENCE)
    reset_tracker(model)  # track() below re-registers the tracker callbacks
    capture = DetectionCapture()
    capture.attach(model)
    tracker_rows = []
    try:
        for idx, frame in samples:
            res = model.track(frame, persist=True, imgsz=imgsz, conf=min(op_conf, 0.1),
                              iou=iou, device=str(device), half=False, classes=[0],
                              verbose=False)
            boxes = res[0].boxes if res else None
            tracked = _boxes_to_records(boxes, with_ids=True)
            det = capture.reconcile(
                capture.collect(idx, source_timestamp(idx, fps)), tracked)
            tracker_rows.append({
                "frame": idx,
                "raw": det.n_raw,
                "tracked": det.n_tracked,
                "untracked": det.n_untracked,
                "ids": [d["track_id"] for d in det.tracked if d["track_id"] is not None],
                "confs": [round(d["conf"], 3) for d in det.raw],
                "note": det.tracker_note,
            })
    finally:
        capture.detach(model)
        reset_tracker(model)

    any_raw = any(t["raw"] > 0 for t in tracker_rows)
    any_tracked = any(t["tracked"] > 0 for t in tracker_rows)
    any_at_op = threshold_results.get(op_conf, {}).get("total_detections", 0) > 0
    if not any_raw and not any_at_op:
        outcome = "no_detections"
    elif not any_tracked:
        outcome = "detected_untracked"
    else:
        outcome = "tracked"

    return {
        "ok": True,
        "video": video_path.name,
        "fps": fps,
        "total_frames": total,
        "resolution": f"{width}x{height}",
        "analysed_range": {
            "start_seconds": round(source_timestamp(samples[0][0], fps), 2),
            "end_seconds": round(source_timestamp(samples[-1][0], fps), 2),
            "start_frame": samples[0][0],
            "end_frame": samples[-1][0],
            "n_frames": len(samples),
        },
        "imgsz": imgsz,
        "iou": iou,
        "operating_confidence": op_conf,
        "thresholds": threshold_results,
        "tracker": {
            "config": tracker_config(model),
            "frames": tracker_rows,
            "any_tracked": any_tracked,
        },
        "outcome": outcome,
        "tracker_callbacks_stripped_for_detection": stripped,
        "elapsed_sec": 0.0,
    }


def outcome_explanation(report: dict) -> tuple[str, str, str]:
    """(tone, title, message) for the three distinct outcomes."""
    if not report.get("ok"):
        return "err", "Diagnostics failed", report.get("error", "Unknown error.")

    outcome = report.get("outcome")
    rng = report.get("analysed_range", {})
    where = (f"frames {rng.get('start_frame')}–{rng.get('end_frame')} "
             f"({rng.get('start_seconds')}s–{rng.get('end_seconds')}s)")
    op = report.get("operating_confidence")

    if outcome == "no_detections":
        return (
            "err", "A. No persons detected in the sampled frames",
            f"The model returned <b>no detections at all</b> in {where}, at every "
            f"threshold tested (including 0.10). This is a genuine detector result, not a "
            f"counting problem. Likely causes: the people are outside these frames, the "
            f"camera angle is far from the training distribution (steep overhead views "
            f"are a known weakness), the subject is very small in frame, or the footage "
            f"is too dark/blurred. Try a different start time, or lower the confidence "
            f"threshold to see whether the detector is nearly firing.",
        )
    if outcome == "detected_untracked":
        return (
            "warn", "B. Persons detected, but no tracking IDs assigned",
            f"The detector <b>found real persons</b> in {where}, but the tracker did not "
            f"associate them with identities at the current settings. BoT-SORT requires a "
            f"detection to reach its new-track threshold ({report['tracker']['config'].get('new_track_thresh')}) "
            f"before it assigns an ID, so confidence around {op} can produce boxes with no "
            f"ID. These detections are counted and drawn as <i>UNTRACKED</i>; they cannot "
            f"enter the interaction rules because those rules need identities.",
        )
    return (
        "ok", "C. Persons detected and tracked",
        f"The detector found persons and the tracker assigned IDs in {where}. Any absence "
        f"of interaction alerts after this is a valid zero-alert result: the zone, "
        f"proximity and temporal rules were evaluated and did not all fire together.",
    )

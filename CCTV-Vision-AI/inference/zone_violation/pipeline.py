"""
Module D live pipeline — inference-only extraction of
`zone_violation_detection_cleaned.run_detection()`.

REMOVED from the original file (all training/dataset machinery):
  extract_frames, extract_all_videos, prepare_yolo_structure, three_pass_annotate,
  write_data_yaml, safe_epoch_count, train_model, evaluate_accuracy, wbf_merge,
  Kaggle path discovery, pip installs, the 30-video batch loop.

RETAINED and used: YOLO track() with classes=[0], TrackInterpolator,
PersonZoneTracker, TemporalZoneViolationDetector, AlertPersistenceManager,
build_pixel_zones / zone_for_point, draw_frame.

PER-VIDEO STATE: every call constructs fresh instances, so tracking state never
leaks between videos (the original reused globals across a 30-video loop and never
reset the tracker; a new YOLO(track) call implicitly reset IDs, but the
AlertPersistenceManager/zone state were re-created per video too — the freshness is
now guaranteed by construction rather than by accident).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core import config
from core.video_utils import VideoWriterH264, save_jpeg
from inference.zone_violation.alert_manager import (
    AlertPersistenceManager,
    TemporalZoneViolationDetector,
)
from inference.zone_violation.detection_capture import (
    DetectionCapture,
    _boxes_to_records,
    reset_tracker,
    source_timestamp,
    tracked_boxes,
    tracker_config,
    tracker_state_note,
)
from inference.zone_violation.renderer import (
    draw_frame,
    draw_scale_indicator,
    draw_stale_overlay,
)
from inference.zone_violation.tracker import PersonZoneTracker, TrackInterpolator
from inference.zone_violation.zone_manager import build_pixel_zones, overlaps

# Working resolution cap. YOLO runs at imgsz=640 regardless; capping the decoded
# frame only affects annotation size and disk/CPU cost, not detection accuracy.
# Source 4K clips would otherwise produce multi-hundred-MB outputs.
MAX_PROC_WIDTH = 1280

# Frames are processed at `imgsz` inside YOLO regardless of the decoded size, so
# downscaling only cuts annotation/encode/disk cost. Default 960 keeps IDs legible
# and roughly doubles CPU throughput versus native 1080p/4K frames.


@dataclass
class ZoneRunResult:
    run_id: str
    video_name: str
    source_video_path: str
    source_width: int
    source_height: int
    proc_width: int
    proc_height: int
    source_fps: float
    total_frames: int
    frames_processed: int
    processing_seconds: float
    processing_fps: float
    frames_analysed: int
    frame_stride: int
    #: frames where the NETWORK returned >=1 person (raw, pre-tracker)
    detection_frames: int
    #: every person the network returned, summed over frames (raw, pre-tracker)
    total_detections: int
    unique_track_ids: list[int]
    max_concurrent_persons: int
    mean_persons_when_present: float
    mean_confidence: float

    alerts: list[dict]
    grouped_incidents: list[dict]
    trigger_counts: dict
    zone_occupancy: dict
    output_video: str | None
    output_video_info: dict
    snapshots: list[str]
    preview_frames: list[str]
    run_dir: str
    device: str
    model_info: dict
    config_used: dict
    #: first and last SOURCE frame index actually analysed (1-based)
    start_frame: int = 0
    end_frame: int = 0
    #: the requested start offset in seconds
    start_seconds: float = 0.0
    # ---- distinct counts added by the detection-correctness pass ----
    #: frames where the tracker reported >=1 identified person
    tracked_frames: int = 0
    #: tracker-associated persons, summed over frames
    tracked_detections: int = 0
    #: raw detections the tracker did not report at all
    untracked_detections: int = 0
    #: frames that had raw detections but no tracking IDs
    untracked_only_frames: int = 0
    #: per-frame detection records (frame, counts, confidences, ids)
    frame_records: list = field(default_factory=list)
    #: the tracker configuration actually used, as observed
    tracker_info: dict = field(default_factory=dict)
    #: explicit statement of whether the tracker was reset before this run
    tracker_reset: bool = False
    #: diagnostics produced before the run, if any
    preflight: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    cancelled: bool = False

    def _portable_video_info(self) -> dict:
        """Video encoder facts with the recorded path made relocation-safe."""
        info = dict(self.output_video_info or {})
        if info.get("path"):
            info["path"] = config.portable(info["path"])
        return info

    def stride_semantics(self) -> dict:
        """Machine-readable statement of how striding changes temporal rules."""
        st = int(self.frame_stride)
        return {
            "applies": st > 1,
            "temporal_rules_scale": f"{st}x more source time per rule window",
            "pair_history_window_source_frames": config.ZONE_TEMPORAL_WINDOW * st,
            "alert_hold_source_frames": config.ZONE_ALERT_HOLD_FRAMES * st,
            "interpolation_gap_source_frames": config.ZONE_INTERP_MAX_GAP * st,
            "speed_thresholds_note": (
                "pixel-speed triggers are evaluated between analysed frames, i.e. over "
                f"{st}x the real interval" if st > 1 else "per source frame (unmodified)"
            ),
            "brief_event_risk": (
                "in-zone visits of 1-12 analysed frames can be missed entirely"
                if st > 1 else "none"
            ),
            "alert_counts_comparable_to_stride_1": st == 1,
        }

    def summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "execution_mode": "LIVE — generated by this run",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "video": self.video_name,
            "source_video_path": config.portable(self.source_video_path),
            "source_resolution": f"{self.source_width}x{self.source_height}",
            "processed_resolution": f"{self.proc_width}x{self.proc_height}",
            "source_fps": round(self.source_fps, 3),
            "total_frames_in_video": self.total_frames,
            "frames_processed": self.frames_processed,
            "analysis_window": {
                "requested_start_seconds": round(self.start_seconds, 3),
                "first_source_frame": self.start_frame,
                "last_source_frame": self.end_frame,
                "start_time_sec": round(source_timestamp(self.start_frame, self.source_fps), 3),
                "end_time_sec": round(source_timestamp(self.end_frame, self.source_fps), 3),
            },
            "processing_seconds": round(self.processing_seconds, 2),
            "processing_fps": round(self.processing_fps, 2),
            # Each of these measures something different; conflating raw detector
            # output with tracker output was the original counting defect.
            "frames_analysed_by_network": self.frames_analysed,
            "frame_stride": self.frame_stride,
            "stride_semantics": self.stride_semantics(),
            "raw": {
                "frames_with_detections": self.detection_frames,
                "frame_detection_rate": round(
                    self.detection_frames / max(1, self.frames_analysed), 4),
                "total_detections": self.total_detections,
                "max_concurrent": self.max_concurrent_persons,
                "mean_persons_when_present": round(self.mean_persons_when_present, 2),
                "mean_confidence": round(self.mean_confidence, 4),
                "source": "network output before tracker post-processing",
            },
            "tracking": {
                "frames_with_tracked_persons": self.tracked_frames,
                "tracked_detections": self.tracked_detections,
                "detections_without_track_id": self.untracked_detections,
                "frames_detected_but_untracked": self.untracked_only_frames,
                "unique_track_ids": self.unique_track_ids,
                "tracker_reset_before_run": self.tracker_reset,
                "tracker_config": self.tracker_info,
            },
            # Kept for compatibility with historical records and older readers.
            "detection_frames": self.detection_frames,
            "total_person_detections": self.total_detections,
            "unique_track_ids": self.unique_track_ids,
            "max_concurrent_persons": self.max_concurrent_persons,
            "mean_persons_when_present": round(self.mean_persons_when_present, 2),
            "mean_detection_confidence": round(self.mean_confidence, 4),
            "raw_alerts": len(self.alerts),
            "grouped_incidents": len(self.grouped_incidents),
            "trigger_counts": self.trigger_counts,
            "zone_occupancy_frames": self.zone_occupancy,
            "device": self.device,
            "annotated_video": config.portable(self.output_video) if self.output_video else None,
            "annotated_video_info": self._portable_video_info(),
            "cancelled": self.cancelled,
            "notes": self.notes,
            "disclaimer": (
                "Person detections are neural-network output. Track IDs, zone assignment "
                "and suspected-interaction alerts are heuristic post-processing, not "
                "ground-truth classifications."
            ),
        }


def _progress_args(done: int, max_frames: int | None, start_frame: int,
                   total_frames: int, elapsed: float) -> tuple[float, int, int, float]:
    """Progress as (fraction, frames_done, frames_total, elapsed).

    ``frames_done`` counts only frames processed since the selected start offset,
    so a run beginning at 150 s in a 320 s clip reports 1..N, not 1801..N. The
    denominator is the frame limit when one is set, otherwise the number of
    frames remaining from the start offset.
    """
    total = int(max_frames) if max_frames else max(0, int(total_frames) - int(start_frame) + 1)
    total = max(total, 1)
    frac = min(1.0, done / total) if total > 0 else 0.0
    return frac, int(done), int(total), float(elapsed)


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _group_incidents(alerts: list[dict], gap_frames: int = 90) -> list[dict]:
    """Merge raw per-frame alerts into distinct incidents for reporting."""
    if not alerts:
        return []
    ordered = sorted(alerts, key=lambda a: a["frame"])
    groups: list[list[dict]] = [[ordered[0]]]
    for a in ordered[1:]:
        if a["frame"] - groups[-1][-1]["frame"] <= gap_frames:
            groups[-1].append(a)
        else:
            groups.append([a])

    out = []
    for i, g in enumerate(groups, 1):
        triggers = sorted({x["trigger"] for x in g})
        pairs = sorted({(x["victim_id"], x["suspect_id"]) for x in g})
        out.append({
            "incident_id": i,
            "start_frame": g[0]["frame"],
            "end_frame": g[-1]["frame"],
            "start_time_sec": g[0]["timestamp"],
            "end_time_sec": g[-1]["timestamp"],
            "duration_sec": round(g[-1]["timestamp"] - g[0]["timestamp"], 2),
            "alert_frames": len(g),
            "triggers": triggers,
            "pairs": [f"{a}->{b}" for a, b in pairs],
            "peak_confidence": round(max(x["confidence"] for x in g), 2),
            "zones": sorted({z for x in g for z in x.get("zones", [])}),
        })
    return out


def run_zone_detection(
    model,
    video_path: str | Path,
    device,
    run_dir: Path,
    run_id: str,
    max_frames: int | None = None,
    start_seconds: float = 0.0,
    confidence: float = config.ZONE_CONFIDENCE,
    iou: float = config.ZONE_IOU,
    imgsz: int = config.ZONE_IMGSZ,
    save_video: bool = True,
    frame_stride: int = 1,
    max_proc_width: int = MAX_PROC_WIDTH,
    progress_cb=None,
    cancel_cb=None,
    model_info: dict | None = None,
) -> ZoneRunResult:
    video_path = Path(video_path)
    run_dir = Path(run_dir)
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open video.")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Seek to the requested start so a run can target a segment that contains
    # people. Frame indices and timestamps stay expressed in SOURCE frames, so a
    # segment analysed from 150 s still reports its true source time.
    first_frame_index = 1
    if start_seconds and start_seconds > 0:
        seek_to = int(round(float(start_seconds) * src_fps))
        if total and seek_to >= total:
            seek_to = max(0, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
        first_frame_index = seek_to + 1

    scale = min(1.0, max_proc_width / src_w) if src_w > 0 else 1.0
    proc_w = int(src_w * scale) // 2 * 2
    proc_h = int(src_h * scale) // 2 * 2

    pixel_zones = build_pixel_zones(proc_w, proc_h)
    interpolator = TrackInterpolator(max_gap=config.ZONE_INTERP_MAX_GAP)
    zone_tracker = PersonZoneTracker()
    detector = TemporalZoneViolationDetector(
        window=config.ZONE_TEMPORAL_WINDOW, threshold=config.ZONE_TEMPORAL_THRESH
    )
    persistence = AlertPersistenceManager(hold_frames=config.ZONE_ALERT_HOLD_FRAMES)

    out_path = run_dir / "annotated.mp4" if save_video else None
    writer = VideoWriterH264(out_path, fps=src_fps, size=(proc_w, proc_h)) if save_video else None

    alerts: list[dict] = []
    snapshots: list[str] = []
    preview_frames: list[str] = []
    notes: list[str] = []
    zone_occupancy = {"ENTRY": 0, "CENTER": 0, "EXIT": 0, "UNKNOWN": 0}
    track_ids: set[int] = set()
    # Raw (network) counts — what the detector really returned.
    raw_per_frame: list[int] = []
    raw_confidences: list[float] = []
    # Tracker counts — what the identity layer actually associated.
    tracked_per_frame: list[int] = []
    untracked_total = 0
    untracked_only_frames = 0
    tracked_total = 0
    frame_records: list[dict] = []
    prev_annotation_bgr = None
    prev_zone_info: dict = {}
    last_analysis_frame = 0
    frame_idx = first_frame_index - 1
    analysed_since_start = 0
    #: frames decoded and written by this run (relative count, not a source index)
    processed_count = 0
    analysed_frames = 0
    cancelled = False

    # ---- tracker lifecycle: state must never leak between independent runs ----
    # model.track(persist=True) keeps BoT-SORT state (tracks, lost buffer, ID
    # counter) alive on the cached predictor. Reset it, and drop the predictor so
    # the next run builds trackers from scratch.
    reset_done = reset_tracker(model)
    notes.append(
        "Tracker state explicitly reset before this run "
        f"({tracker_state_note(model)})" if reset_done
        else "Tracker state reset: no live tracker existed, a fresh predictor was created"
    )
    tinfo = tracker_config(model)

    # Pre-tracker capture: one forward pass, two views of it.
    capture = DetectionCapture()
    capture.attach(model)  # detached in the finally block of the run loop
    t0 = time.perf_counter()

    try:
        while True:
            if cancel_cb is not None and cancel_cb():
                cancelled = True
                notes.append("Run cancelled by user.")
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            analysed_since_start += 1
            processed_count += 1
            if max_frames and analysed_since_start > max_frames:
                frame_idx -= 1
                analysed_since_start -= 1
                processed_count -= 1
                notes.append(
                    f"Frame limit reached ({max_frames} frames from the start offset); "
                    f"remaining video not analysed."
                )
                break

            if scale < 1.0:
                frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

            # Frame stride: run the network + heuristics every Nth frame. In
            # between, the output must keep the CURRENT source frame — re-writing
            # the previous annotated image froze the video for stride-1 frames.
            # The previous boxes/tracks are re-drawn as a visibly stale overlay so
            # nothing is passed off as a fresh detection.
            run_detection_this_frame = (frame_stride <= 1) or (frame_idx % frame_stride == 0)

            if not run_detection_this_frame:
                if prev_annotation_bgr is not None:
                    stale = draw_stale_overlay(
                        frame, prev_annotation_bgr, prev_zone_info, pixel_zones,
                        frame_idx, analysis_frame=last_analysis_frame,
                        stride=frame_stride,
                    )
                    stale = draw_scale_indicator(stale, scale)
                    if writer is not None:
                        writer.write(stale)
                    if progress_cb is not None:
                        progress_cb(*_progress_args(
                            analysed_since_start, max_frames, first_frame_index,
                            total, time.perf_counter() - t0))
                    continue
                # nothing processed yet — fall through and process this frame
                run_detection_this_frame = True

            results = model.track(
                frame, persist=True, imgsz=imgsz, conf=confidence, iou=iou,
                device=str(device), half=False, classes=[0], verbose=False,
            )

            # ---- detection: read the result WITHOUT requiring tracking IDs ----
            boxes = results[0].boxes if (results and results[0].boxes is not None) else None
            tracker_view = _boxes_to_records(boxes, with_ids=True)

            det = capture.collect(frame_idx, source_timestamp(frame_idx, src_fps))
            det = capture.reconcile(det, tracker_view)
            # If the capture hook did not run (older ultralytics), fall back to the
            # tracker view rather than reporting nothing.
            if not det.raw and not det.tracked and tracker_view:
                det.raw = [{**t, "track_id": None, "source": "detector"} for t in tracker_view]

            analysed_frames += 1
            raw_confs = [d["conf"] for d in det.raw]
            raw_per_frame.append(det.n_raw)
            raw_confidences.extend(raw_confs)
            tracked_per_frame.append(det.n_tracked)
            tracked_total += det.n_tracked
            untracked_total += det.n_untracked
            if det.n_raw > 0 and det.n_tracked == 0:
                untracked_only_frames += 1

            for d in det.tracked:
                if d["track_id"] is not None:
                    track_ids.add(int(d["track_id"]))

            frame_records.append({
                **det.to_row(),
                "detections": [
                    {"track_id": d["track_id"], "conf": round(d["conf"], 4),
                     "x1": d["x1"], "y1": d["y1"], "x2": d["x2"], "y2": d["y2"],
                     "tracked": d["track_id"] is not None}
                    for d in det.raw
                ],
                "tracker_note": det.tracker_note,
            })

            # ONLY tracker-confirmed identities may enter the temporal/zone rules.
            # A detection without an ID is drawn and counted, never given a fake ID.
            tracks = tracked_boxes(det)
            # Interpolation must still advance its internal frame counter when no
            # tracks come back, otherwise gap bookkeeping drifts.
            tracks = interpolator.update(tracks)

            zone_info = zone_tracker.update(tracks, pixel_zones)
            for info in zone_info.values():
                zone_occupancy[info["zone"]] = zone_occupancy.get(info["zone"], 0) + 1

            violations = detector.detect(tracks)
            display_violations, cooldown_frac = persistence.update(violations)

            for v in violations:
                alerts.append({
                    **v,
                    "frame": frame_idx,
                    # 1-based frame index -> presentation time of that frame
                    "timestamp": round(source_timestamp(frame_idx, src_fps), 3),
                    "zones": sorted({
                        zone_info.get(v["victim_id"], {}).get("zone", "?"),
                        zone_info.get(v["suspect_id"], {}).get("zone", "?"),
                    }),
                })
                if len(snapshots) < 12 and frame_idx % config.ZONE_SNAPSHOT_INTERVAL == 0:
                    sp = run_dir / "snapshots" / f"alert_frame{frame_idx:06d}.jpg"
                    save_jpeg(frame, sp)
                    snapshots.append(str(sp))

            # Frames THIS run processed over elapsed time — not the absolute index,
            # which would overstate throughput when starting from an offset.
            fps_now = processed_count / max(time.perf_counter() - t0, 1e-6)
            annotated = draw_frame(
                frame, tracks, display_violations, zone_info, pixel_zones,
                frame_idx, fps_now, cooldown_frac=cooldown_frac,
                smoothed_conf=persistence.smoothed_conf,
                # Only the detections the tracker did NOT identify are drawn as
                # untracked; passing every raw box drew the tracked person twice.
                raw_detections=det.untracked,
            )
            annotated = draw_scale_indicator(annotated, scale)
            prev_annotation_bgr = frame.copy()
            prev_zone_info = dict(zone_info)
            last_analysis_frame = frame_idx

            if writer is not None:
                writer.write(annotated)

            # A few real frames for in-app preview (no video seek needed).
            if len(preview_frames) < 6 and processed_count % max(1, (max_frames or total or 6) // 6) == 0:
                pp = run_dir / "snapshots" / f"preview_frame{frame_idx:06d}.jpg"
                save_jpeg(annotated, pp, quality=85)
                preview_frames.append(str(pp))

            if progress_cb is not None:
                progress_cb(*_progress_args(
                    analysed_since_start, max_frames, first_frame_index,
                    total, time.perf_counter() - t0))
    finally:
        # Cleanup must run on EVERY exit path — normal completion, cancel,
        # exceptions and the frame-limit break. Leaving the capture hook attached
        # would contaminate the next run's raw counts.
        cap.release()
        try:
            capture.detach(model)
        except Exception:
            pass
        video_info = writer.close() if writer is not None else {}

    elapsed = time.perf_counter() - t0
    if processed_count == 0:
        raise ValueError(
            "No frames were decoded from the video"
            + (f" at the start offset of {start_seconds:.1f}s." if start_seconds else ".")
        )

    if frame_stride > 1:
        # Speed is only half the story: striding changes what the heuristics see,
        # because every temporal rule is expressed in FRAMES.
        stretched = config.ZONE_TEMPORAL_WINDOW * frame_stride
        hold_src = config.ZONE_ALERT_HOLD_FRAMES * frame_stride
        max_gap_src = config.ZONE_INTERP_MAX_GAP * frame_stride
        notes.append(
            f"Frame stride = {frame_stride}: the network and the temporal rules ran on "
            f"every {_ordinal(frame_stride)} frame ({analysed_frames} of "
            f"{processed_count} processed frames). "
            "Output video still contains every frame at source fps."
        )
        notes.append(
            "SEMANTIC EFFECT OF STRIDING (not only a speed change): the temporal rules are "
            "expressed in frames, so at stride "
            f"{frame_stride} they span {frame_stride}x more source time. "
            f"The {config.ZONE_TEMPORAL_WINDOW}-frame pair-history window covers "
            f"~{stretched} source frames; the "
            f"{config.ZONE_ALERT_HOLD_FRAMES}-frame alert hold stays visible for "
            f"~{hold_src} source frames; and gap interpolation now bridges up to "
            f"~{max_gap_src} source frames. "
            "Consequences: (a) the fixed pixel-speed triggers (bike >7 px/frame, "
            "grab_run >12 px/frame) compare movement over a longer real interval, so a slow "
            "approach can cross the threshold where stride 1 would not; (b) brief 1-12 frame "
            "in-zone visits can fall entirely between analysed frames and be missed; "
            "(c) clustered per-frame alerts become 'one alert per analysed frame', so raw "
            "alert counts are not comparable with stride 1. "
            "Use stride 1 for any result you intend to compare against the original pipeline."
        )
    if scale < 1.0:
        notes.append(
            f"Frames downscaled {scale:.2f}x to {proc_w}x{proc_h} for annotation and "
            f"encoding (source {src_w}x{src_h}); YOLO still runs at imgsz={imgsz}."
        )
    if not alerts:
        notes.append("No heuristic zone-violation alerts were triggered for this video.")
    if not video_info.get("browser_compatible") and save_video:
        notes.append(
            "Annotated video was written with the OpenCV fallback encoder "
            f"({video_info.get('encoder')}); it may not play inline in every browser."
        )

    # The pre-tracker hook was detached in the finally block above.
    present = [n for n in raw_per_frame if n > 0]
    present_tracked = [n for n in tracked_per_frame if n > 0]
    # A detection without a tracking ID is a genuine detection, not a zero.
    raw_total = int(sum(raw_per_frame))
    if not raw_total:
        notes.append("No person detections at all — check the video and confidence threshold.")
    elif untracked_total and not track_ids:
        notes.append(
            f"{untracked_total} person detection(s) but no tracking IDs: the detector "
            "succeeded and the tracker did not establish identities at these settings."
        )
    elif untracked_total:
        notes.append(
            f"{untracked_total} detection(s) were below the tracker's association "
            "thresholds and carry no ID. They are counted and drawn as untracked but "
            "do not enter the temporal rules."
        )
    if alerts and not track_ids:
        notes.append("Unexpected: alerts exist without track IDs. Please report this.")
    result = ZoneRunResult(
        run_id=run_id,
        video_name=video_path.name,
        source_video_path=str(video_path.resolve()),  # live use within this process
        source_width=src_w,
        source_height=src_h,
        proc_width=proc_w,
        proc_height=proc_h,
        source_fps=src_fps,
        total_frames=total,
        # `frames_processed` is the number of frames this run actually decoded and
        # wrote, NOT the absolute source index. Starting at 150 s used to report
        # 1801 frames processed for a 140-frame run, which also inflated the
        # derived FPS by the same factor.
        frames_processed=processed_count,
        processing_seconds=elapsed,
        processing_fps=processed_count / elapsed if elapsed > 0 else 0.0,
        frames_analysed=analysed_frames,
        frame_stride=int(frame_stride),
        start_frame=int(first_frame_index),
        end_frame=int(max(first_frame_index, frame_idx)),
        start_seconds=float(start_seconds or 0.0),
        detection_frames=len(present),
        total_detections=int(sum(raw_per_frame)),
        unique_track_ids=sorted(track_ids),
        max_concurrent_persons=int(max(raw_per_frame) if raw_per_frame else 0),
        mean_persons_when_present=float(np.mean(present)) if present else 0.0,
        mean_confidence=float(np.mean(raw_confidences)) if raw_confidences else 0.0,
        tracked_frames=len(present_tracked),
        tracked_detections=int(tracked_total),
        untracked_detections=int(untracked_total),
        untracked_only_frames=int(untracked_only_frames),
        frame_records=frame_records,
        tracker_info=tinfo,
        tracker_reset=bool(reset_done),
        alerts=alerts,
        grouped_incidents=_group_incidents(alerts),
        trigger_counts={
            "bike": sum(1 for a in alerts if a["trigger"] == "bike"),
            "grab_run": sum(1 for a in alerts if a["trigger"] == "grab_run"),
        },
        zone_occupancy=zone_occupancy,
        output_video=str(video_info.get("path")) if video_info else None,
        output_video_info=video_info,
        snapshots=snapshots,
        preview_frames=preview_frames,
        run_dir=config.portable(run_dir),
        device=str(device),
        model_info=model_info or {},
        config_used={
            "confidence": confidence,
            "iou": iou,
            "imgsz": imgsz,
            "zone_scale": config.ZONE_SCALE,
            "temporal_window": config.ZONE_TEMPORAL_WINDOW,
            "temporal_threshold": config.ZONE_TEMPORAL_THRESH,
            "alert_hold_frames": config.ZONE_ALERT_HOLD_FRAMES,
            "interp_max_gap": config.ZONE_INTERP_MAX_GAP,
            "roi_zones": config.ZONE_ROI,
            "zone_overlaps": overlaps(),
            "frame_stride": int(frame_stride),
            "max_proc_width": max_proc_width,
            "processed_resolution": f"{proc_w}x{proc_h}",
        },
        notes=notes,
        cancelled=cancelled,
    )

    # ---- exports ----
    import csv

    with open(run_dir / "alerts.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow([
            "alert_index", "frame", "timestamp_sec", "trigger", "victim_id", "suspect_id",
            "zones", "distance_px", "zone_radius", "approach_speed", "confidence",
            "max_speed_px", "frames_in_zone", "window_hits", "rule",
        ])
        for i, a in enumerate(alerts, 1):
            ev = a.get("trigger_evidence", {})
            wr.writerow([
                i, a["frame"], a["timestamp"], a["trigger"], a["victim_id"], a["suspect_id"],
                "|".join(a.get("zones", [])), a["distance_px"], a["zone_radius"],
                a["approach_speed"], a["confidence"], ev.get("max_speed_px"),
                ev.get("frames_in_zone"), ev.get("window_hits"), ev.get("rule"),
            ])

    with open(run_dir / "grouped_incidents.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow([
            "incident_id", "start_frame", "end_frame", "start_time_sec", "end_time_sec",
            "duration_sec", "alert_frames", "triggers", "pairs", "peak_confidence", "zones",
        ])
        for g in result.grouped_incidents:
            wr.writerow([
                g["incident_id"], g["start_frame"], g["end_frame"], g["start_time_sec"],
                g["end_time_sec"], g["duration_sec"], g["alert_frames"],
                "|".join(g["triggers"]), "|".join(g["pairs"]), g["peak_confidence"],
                "|".join(g["zones"]),
            ])

    # Per-frame detection record: lets an examiner verify the detector's real
    # output against the annotated video and the UI counters.
    with open(run_dir / "detection_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow([
            "frame", "timestamp_sec", "raw_detections", "tracked_detections",
            "untracked_detections", "max_confidence", "mean_confidence", "track_ids",
        ])
        for r in frame_records:
            wr.writerow([
                r["frame"], r["timestamp_sec"], r["raw_detections"],
                r["tracked_detections"], r["untracked_detections"],
                r["max_confidence"], r["mean_confidence"], r["track_ids"],
            ])

    payload = {
        **result.summary(),
        "output_video": config.portable(result.output_video) if result.output_video else None,
        "output_video_info": result._portable_video_info(),
        "config_used": result.config_used,
        "model_info": {
            **result.model_info,
            **(
                {"path": config.portable(result.model_info["path"])}
                if result.model_info.get("path") else {}
            ),
        },
        "alerts": result.alerts,
        "grouped_incidents": result.grouped_incidents,
        "frame_detections": result.frame_records,
    }
    with open(run_dir / "reports" / "run_summary.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)

    return result

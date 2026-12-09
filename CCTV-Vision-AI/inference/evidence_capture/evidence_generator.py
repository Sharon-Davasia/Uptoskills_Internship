"""
Full evidence extraction for Module A — the original `run_evidence_capture()` loop,
re-implemented for uploaded videos with the original bugs corrected.

ORIGINAL BEHAVIOUR | FIX APPLIED
------------------|--------------------------------------------------------------
Timestamps        | `datetime.now()` was used as the frame timestamp, so a clip showed
                  | wall-clock time of processing instead of the source video time.
                  | -> fixed: source timestamp = frame_index / source_fps.
Duplicate frames  | On event start the loop did `list(roll) + [annotate(frame,...)]`, and
                  | `roll` already ended with that same frame, so the START frame appeared
                  | twice (this is why Robbery020's JSON has two `frame_index: 6` rows).
                  | -> fixed: the start frame replaces the last buffered frame, never duplicates.
Buffer ordering   | Pre-roll frames were annotated "PRE" while the event ran, so the
                  | clip's pre-roll showed state before the trigger with pre-roll labels.
                  | -> kept faithful to the original (pre-roll genuinely precedes the event)
                  |    but pre-roll and event frames are tracked separately and the buffer
                  |    is never re-ordered.
Case-slipping     | `stem = Path(vp).stem[:35]` could collide between two uploads with
                  | the same prefix. -> run/output folders are now unique per run id.
Playback speed    | Clips were written at a fixed 12 fps regardless of source fps, so
                  | playback was sped up/slowed down. -> fixed: source fps is used.
Kaggle paths      | `/kaggle/working/...` was hardcoded. -> fixed: run directory passed in.
Episode splitting | A new incident folder was started on every re-trigger inside the same
                  | incident, and a trailing incident was saved without post-roll.
                  | -> fixed: one episode per contiguous trigger run, with an explicit
                  |    `truncated` flag when the video ends mid-episode.
"""
from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from core import config
from core.video_utils import VideoWriterH264, save_jpeg
from inference.evidence_capture.architecture import EvidenceModelV8, theft_probability
from inference.evidence_capture.calibration import CalibrationStatus, calibrate_scores
from inference.evidence_capture.preprocessing import base_transform, bgr_to_pil


@dataclass
class IncidentRecord:
    incident_number: int
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    peak_score: float
    mean_score: float
    event_frames: int
    post_frames: int
    truncated: bool = False
    clip: str | None = None
    key_frames: list[str] = field(default_factory=list)
    json_path: str | None = None
    csv_path: str | None = None

    def to_dict(self) -> dict:
        """Serialisable view, every path stored repository-relative.

        ``clip``/``json_path``/``csv_path`` stay absolute on the live object so
        the running UI can open them; only what is *written to disk* is made
        portable, because a report must survive moving the project.
        """
        d = self.__dict__.copy()
        d["clip"] = config.portable(self.clip) if self.clip else None
        d["json_path"] = config.portable(self.json_path) if self.json_path else None
        d["csv_path"] = config.portable(self.csv_path) if self.csv_path else None
        d["key_frames"] = [config.portable(k) for k in self.key_frames]
        return d


@dataclass
class EvidenceRunResult:
    run_id: str
    video: str
    domain_id: int
    domain_label: str
    calibration_mode: str
    threshold: float
    margin: float
    votes_required: int
    vote_window: int
    source_width: int
    source_height: int
    source_fps: float
    total_frames: int
    frames_processed: int
    processing_seconds: float
    processing_fps: float
    processed_frames: list[dict]
    incidents: list[IncidentRecord]
    output_dir: str
    notes: list[str] = field(default_factory=list)
    cancel_requested: bool = False

    @property
    def alert_count(self) -> int:
        return len(self.incidents)

    def summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "video": config.portable(self.video) if self.video else None,
            "domain_id": self.domain_id,
            "domain_label": self.domain_label,
            "calibration_mode": self.calibration_mode,
            "threshold_used": round(self.threshold, 4),
            "ensemble_margin": self.margin,
            "votes_required": self.votes_required,
            "vote_window": self.vote_window,
            "source_resolution": f"{self.source_width}x{self.source_height}",
            "source_fps": round(self.source_fps, 3),
            "total_frames_in_video": self.total_frames,
            "frames_processed": self.frames_processed,
            "processing_seconds": round(self.processing_seconds, 2),
            "processing_fps": round(self.processing_fps, 2),
            "suspected_incidents": self.alert_count,
            "cancelled": self.cancel_requested,
            "notes": self.notes,
            "execution_mode": "LIVE (newly generated by this run)",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }


def annotate_frame(
    frame: np.ndarray,
    label: str,
    score: float,
    phase: str,
    frame_num: int,
    source_ts: str,
    threshold: float,
) -> np.ndarray:
    """Original `annotate()` with source-video time instead of wall-clock time."""
    out = frame.copy()
    colour = (0, 0, 220) if label == "theft" else (0, 180, 0)
    cv2.rectangle(out, (0, 0), (out.shape[1], 52), (0, 0, 0), -1)
    cv2.putText(
        out, f"[{phase}] {label.upper()} score={score:.3f} thr={threshold:.2f}",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 2,
    )
    cv2.putText(
        out, f"frame={frame_num}  src_time={source_ts}",
        (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1,
    )
    return out


def _ts(seconds: float) -> str:
    """HH:MM:SS.mmm in *source video* time."""
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def run_evidence_capture(
    model: EvidenceModelV8,
    video_path: str | Path,
    device: torch.device,
    domain_id: int,
    calibration: CalibrationStatus,
    run_dir: Path,
    run_id: str,
    threshold_override: float | None = None,
    max_frames: int | None = None,
    progress_cb=None,
    cancel_cb=None,
    save_key_frames: int = 5,
) -> EvidenceRunResult:
    """Stream the whole video, capture suspected-incident episodes on trigger."""
    threshold = (
        float(threshold_override) if threshold_override is not None
        else calibration.threshold_for_domain(domain_id)
    )
    margin = config.EVIDENCE_ENS_MARGIN.get(domain_id, 0.05)
    votes_required = config.EVIDENCE_VOTE_REQUIRED.get(domain_id, 3)
    window = config.EVIDENCE_VOTE_WINDOW
    pre_n = config.EVIDENCE_PRE_EVENT_FRAMES
    post_n = config.EVIDENCE_POST_EVENT_FRAMES

    run_dir = Path(run_dir)
    clips_dir = run_dir / "clips"
    frames_dir = run_dir / "evidence_frames"
    reports_dir = run_dir / "reports"
    for d in (clips_dir, frames_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open video.")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # The original resized every frame to 640x480 before inference & annotation.
    proc_w, proc_h = 640, 480
    tf = base_transform()

    roll = deque(maxlen=pre_n)          # (frame_idx, annotated_frame, score)
    vwin: deque[int] = deque(maxlen=window)
    in_event = False
    ev_frames: list[np.ndarray] = []
    ev_meta: list[tuple[int, float]] = []   # (frame_index, score)

    processed: list[dict] = []
    incidents: list[IncidentRecord] = []
    incident_no = 0
    writer: VideoWriterH264 | None = None
    episode = {"start": 0, "scores": [], "post": 0}

    t0 = time.perf_counter()
    frame_idx = 0
    cancelled = False
    notes: list[str] = []

    def finalise_episode(truncated: bool) -> None:
        nonlocal writer, ev_frames, ev_meta, incident_no
        if not ev_frames and not truncated:
            writer = None
            return
        if not ev_frames:
            return
        incident_no += 1
        frames = list(ev_frames)
        meta = list(ev_meta)
        clip_path = clips_dir / f"incident_{incident_no:02d}.mp4"
        w = VideoWriterH264(clip_path, fps=src_fps, size=(proc_w, proc_h))
        for f in frames:
            w.write(f)
        info = w.close()
        if info.get("error"):
            notes.append(f"clip encoder note: {info['error']}")

        # Key frames: start, 25%, 50%, 75%, end — de-duplicated and index-validated.
        n = len(frames)
        wanted = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})[: max(1, save_key_frames)]
        key_paths: list[str] = []
        seen_frames: set[int] = set()
        for ki in wanted:
            if ki >= n:
                continue
            fidx = meta[ki][0]
            if fidx in seen_frames:          # duplicate guard (original bug)
                continue
            seen_frames.add(fidx)
            kp = frames_dir / f"incident_{incident_no:02d}_frame{fidx:06d}.jpg"
            save_jpeg(frames[ki], kp)
            key_paths.append(str(kp))          # live path; portabilised on write

        scores = [s for _, s in meta]
        rec = IncidentRecord(
            incident_number=incident_no,
            start_frame=meta[0][0],
            end_frame=meta[-1][0],
            start_time_sec=meta[0][0] / src_fps,
            end_time_sec=meta[-1][0] / src_fps,
            peak_score=float(max(scores)),
            mean_score=float(np.mean(scores)),
            event_frames=len(frames),
            post_frames=episode.get("post", 0),
            truncated=truncated,
            clip=str(clip_path),   # live object, not persisted
            key_frames=key_paths,
        )

        # --- JSON evidence record ---
        jpath = reports_dir / f"incident_{incident_no:02d}_evidence.json"
        payload = {
            "version": "v8-app",
            "execution_mode": "LIVE — generated by this run",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "run_id": run_id,
            "video": Path(video_path).name,
            "incident_number": incident_no,
            "domain_id": domain_id,
            "domain_label": config.DOMAIN_LABELS.get(domain_id, str(domain_id)),
            "calibration_mode": calibration.mode,
            "threshold_used": round(threshold, 4),
            "ensemble_margin": margin,
            "votes_required": votes_required,
            "vote_window": window,
            "source_fps": round(src_fps, 3),
            "start_frame": rec.start_frame,
            "end_frame": rec.end_frame,
            "start_source_time_sec": round(rec.start_time_sec, 3),
            "end_source_time_sec": round(rec.end_time_sec, 3),
            "total_frames_captured": n,
            "peak_score": round(rec.peak_score, 4),
            "mean_score": round(rec.mean_score, 4),
            "truncated_at_video_end": truncated,
            "clip_path": config.portable(clip_path),
            "clip_encoder": info.get("encoder"),
            "clip_browser_compatible": info.get("browser_compatible"),
            "key_frames": [config.portable(p) for p in key_paths],
            "frame_scores": [
                {
                    "frame_index": fidx,
                    "source_time_sec": round(fidx / src_fps, 3),
                    "score": round(float(sc), 4),
                }
                for fidx, sc in meta
            ],
        }
        with open(jpath, "w", encoding="utf-8") as fh:
            import json

            json.dump(payload, fh, indent=2)

        # --- CSV evidence report (one row per captured frame, no duplicates) ---
        cpath = reports_dir / f"incident_{incident_no:02d}_evidence.csv"
        key_idx = {int(Path(p).stem.split("frame")[-1]) for p in key_paths}
        with open(cpath, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow([
                "row", "frame_index", "source_time_sec", "score", "label",
                "phase", "is_key_frame",
            ])
            for i, (fidx, sc) in enumerate(meta):
                wr.writerow([
                    i + 1,
                    fidx,
                    round(fidx / src_fps, 3),
                    round(float(sc), 4),
                    "theft" if sc >= threshold else "normal",
                    "event",
                    int(fidx in key_idx),
                ])

        rec.json_path = str(jpath)
        rec.csv_path = str(cpath)
        incidents.append(rec)

        ev_frames = []
        ev_meta = []
        writer = None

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
            if max_frames and frame_idx > max_frames:
                frame_idx -= 1
                notes.append(f"Frame limit reached ({max_frames}); remaining video not analysed.")
                break

            frame = cv2.resize(frame, (proc_w, proc_h))
            t = tf(bgr_to_pil(frame)).unsqueeze(0).to(device)
            with torch.inference_mode():
                raw_p = float(theft_probability(model, t, domain_id).item())
            score = float(calibrate_scores([raw_p], calibration)[0])
            pred = 1 if score >= threshold else 0
            label = "theft" if pred else "normal"
            vwin.append(pred)
            trigger = (
                len(vwin) == window
                and sum(vwin) >= votes_required
                and score >= threshold + margin
            )

            src_time = frame_idx / src_fps
            processed.append({
                "frame_index": frame_idx,
                "source_time_sec": round(src_time, 3),
                "raw_score": round(raw_p, 6),
                "score": round(score, 6),
                "threshold": round(threshold, 4),
                "predicted": pred,
                "label": label,
                "trigger": bool(trigger and not in_event),
            })

            if not in_event:
                ann = annotate_frame(frame, label, score, "PRE", frame_idx, _ts(src_time), threshold)
                roll.append((frame_idx, ann, score))
                if trigger:
                    in_event = True
                    episode = {"start": frame_idx, "scores": [score], "post": 0}
                    # FIX: reuse the last buffered frame instead of appending it twice.
                    buffered = list(roll)
                    if buffered and buffered[-1][0] == frame_idx:
                        buffered[-1] = (
                            frame_idx,
                            annotate_frame(frame, label, score, "START", frame_idx, _ts(src_time), threshold),
                            score,
                        )
                    ev_frames = [b[1] for b in buffered]
                    ev_meta = [(b[0], b[2]) for b in buffered]
            else:
                phase = "DURING" if trigger else "POST"
                ann = annotate_frame(frame, label, score, phase, frame_idx, _ts(src_time), threshold)
                if trigger:
                    ev_frames.append(ann)
                    ev_meta.append((frame_idx, score))
                    episode["scores"].append(score)
                    episode["post"] = 0
                else:
                    ev_frames.append(ann)
                    ev_meta.append((frame_idx, score))
                    episode["post"] = episode.get("post", 0) + 1
                    if episode["post"] >= post_n:
                        finalise_episode(truncated=False)

            if progress_cb is not None and (frame_idx % 5 == 0 or frame_idx == total):
                frac = min(1.0, frame_idx / total) if total > 0 else 0.0
                progress_cb(frac, frame_idx, total, time.perf_counter() - t0)

        if in_event and ev_frames:
            notes.append("Video ended while an incident was open — episode saved and flagged truncated.")
            finalise_episode(truncated=True)
    finally:
        cap.release()
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    if not processed:
        raise ValueError("No frames were processed.")

    # ----- run-level frame score report + summary -----
    with open(reports_dir / "frame_scores.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(
            fh,
            fieldnames=[
                "frame_index", "source_time_sec", "raw_score", "score",
                "threshold", "predicted", "label", "trigger",
            ],
        )
        wr.writeheader()
        for row in processed:
            wr.writerow(row)

    result = EvidenceRunResult(
        run_id=run_id,
        video=str(video_path),
        domain_id=domain_id,
        domain_label=config.DOMAIN_LABELS.get(domain_id, str(domain_id)),
        calibration_mode=calibration.mode,
        threshold=threshold,
        margin=margin,
        votes_required=votes_required,
        vote_window=window,
        source_width=src_w,
        source_height=src_h,
        source_fps=src_fps,
        total_frames=total,
        frames_processed=len(processed),
        processing_seconds=elapsed,
        processing_fps=len(processed) / elapsed if elapsed > 0 else 0.0,
        processed_frames=processed,
        incidents=incidents,
        output_dir=config.portable(run_dir),
        notes=notes,
        cancel_requested=cancelled,
    )
    with open(reports_dir / "run_summary.json", "w", encoding="utf-8") as fh:
        import json

        json.dump(
            {
                **result.summary(),
                "incidents": [i.to_dict() for i in result.incidents],
                "calibration_notice": calibration.warning if not calibration.is_calibrated else None,
            },
            fh,
            indent=2,
        )
    return result

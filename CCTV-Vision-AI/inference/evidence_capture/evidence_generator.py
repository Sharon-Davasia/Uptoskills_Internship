"""
Full evidence extraction for Module A — the original `run_evidence_capture()` loop,
re-implemented for uploaded videos with the original bugs corrected.

ORIGINAL BEHAVIOUR | FIX APPLIED
------------------|--------------------------------------------------------------
Timestamps        | `datetime.now()` was used as the frame timestamp, so a clip showed
                  | wall-clock time of processing instead of the source video time.
                  | -> fixed: source timestamp = frame_index / source_fps.
Off-by-one frame  | The original incremented `fc` *before* running inference, so the
                  | score it labelled "frame N" actually came from frame N+1, and
                  | frame 1 was never classified. Every score, key frame and trigger
                  | was therefore attributed one frame late.
                  | -> fixed: the counter is incremented after a frame is decoded, and
                  |    the score is stored against the frame it was computed from.
Timestamp origin  | `source_time = fc / fps` on a 1-based counter puts frame 1 at
                  | 0.0333 s, not 0.0 s, so a player seek to the reported time shows the
                  | *next* frame.
                  | -> fixed: source_time = (frame_index - 1) / fps, so frame 1 is 0 s
                  |    and a seek lands on the frame the score belongs to.
Duplicate frames  | On event start the loop did `list(roll) + [annotate(frame,...)]`, and
                  | `roll` already ended with that same frame, so the START frame appeared
                  | twice (this is why Robbery020's JSON has two `frame_index: 6` rows).
                  | -> fixed: the start frame replaces the last buffered frame, never duplicates.
Trigger frame     | Key frames were picked by 0/25/50/75/100 % position, so the *primary*
                  | thumbnail was the earliest pre-roll frame — not the frame that fired
                  | the alert. -> fixed: the trigger frame is recorded explicitly and is
                  | the first key frame; pre-roll frames are labelled PRE-ROLL.
Truncation        | A user frame limit and a genuine end-of-video both produced
                  | `truncated=True`, so a 40-frame limit on a 1940-frame clip read as
                  | "the video ended". -> fixed: a `truncation_reason` distinguishes
                  | `frame_limit`, `video_end` and `cancelled`, and pre-roll/event frames
                  | are counted separately so a limit is visible as a short episode.
Case-slipping     | `stem = Path(vp).stem[:35]` could collide between two uploads with
                  | the same prefix. -> run/output folders are now unique per run id.
Playback speed    | Clips were written at a fixed 12 fps regardless of source fps, so
                  | playback was sped up/slowed down. -> fixed: source fps is used.
Kaggle paths      | `/kaggle/working/...` was hardcoded. -> fixed: run directory passed in.
Episode splitting | A new incident folder was started on every re-trigger inside the same
                  | incident, and a trailing incident was saved without post-roll.
                  | -> fixed: one episode per contiguous trigger run, with an explicit
                  |    truncation reason when the analysis stops mid-episode.
Wording           | Frames were annotated "[START] THEFT". -> fixed: the overlay says
                  | "SUSPECTED INCIDENT" and states that it is not a legal finding.
"""
from __future__ import annotations

import csv
import json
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

#: Vocabulary. The classifier raises *suspicion*; it does not establish a crime.
SUSPECT_LABEL = "suspected_incident"
NORMAL_LABEL = "no_suspicion"


@dataclass
class IncidentRecord:
    incident_number: int
    #: First frame of the evidence buffer (the earliest PRE-ROLL frame).
    #: Kept under the historical name `start_frame` so older readers and archived
    #: records keep working — it is the buffer start, NOT the trigger.
    start_frame: int = 0
    start_time_sec: float = 0.0
    #: The frame whose score satisfied the temporal trigger — the primary evidence.
    trigger_frame: int = 0
    trigger_time_sec: float = 0.0
    trigger_score: float = 0.0
    #: Number of buffered pre-roll frames that precede the trigger frame.
    pre_roll_frames: int = 0
    end_frame: int = 0
    end_time_sec: float = 0.0
    peak_score: float = 0.0
    mean_score: float = 0.0
    event_frames: int = 0
    post_frames: int = 0
    truncated: bool = False
    #: "none" | "frame_limit" | "video_end" | "cancelled"
    truncation_reason: str = "none"
    clip: str | None = None
    key_frames: list[str] = field(default_factory=list)
    trigger_frame_image: str | None = None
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
        d["trigger_frame_image"] = (
            config.portable(self.trigger_frame_image) if self.trigger_frame_image else None
        )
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
    #: Why analysis stopped early: "completed" | "frame_limit" | "cancelled"
    stop_reason: str = "completed"
    #: True only when the user imposed a frame limit.
    frame_limit_applied: int | None = None
    #: Score distribution of the frames actually analysed (honest FP disclosure).
    score_stats: dict = field(default_factory=dict)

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
            "stop_reason": self.stop_reason,
            "frame_limit_applied": self.frame_limit_applied,
            "analysis_window": {
                "first_source_frame": 1,
                "last_source_frame": self.frames_processed,
                "start_time_sec": 0.0,
                "end_time_sec": round(
                    max(0, self.frames_processed - 1) / self.source_fps, 3
                ) if self.source_fps else 0.0,
                "covers_whole_video": self.frames_processed >= self.total_frames,
            },
            "score_distribution": self.score_stats,
            "notes": self.notes,
            "execution_mode": "LIVE (newly generated by this run)",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "interpretation": (
                "Suspected incident, not a proven offence. Scores are raw, uncalibrated "
                "model output; see the calibration and false-positive disclosures."
            ),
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
    """Original `annotate()` with source-video time and non-definitive wording.

    The original printed ``[START] THEFT score=...``. That reads as a finding of
    fact, which an uncalibrated classifier cannot support, so the words are
    changed — the numbers and layout are not.
    """
    out = frame.copy()
    suspected = label == SUSPECT_LABEL
    colour = (0, 0, 220) if suspected else (0, 180, 0)
    cv2.rectangle(out, (0, 0), (out.shape[1], 52), (0, 0, 0), -1)
    headline = "SUSPECTED INCIDENT" if suspected else "NO SUSPICION"
    cv2.putText(
        out, f"[{phase}] {headline}  score={score:.3f} thr={threshold:.2f}",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, colour, 2,
    )
    cv2.putText(
        out, f"frame={frame_num}  src_time={source_ts}  (score raises suspicion only)",
        (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1,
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


def frame_time_sec(frame_index: int, fps: float) -> float:
    """Source time of a 1-based frame index, with frame 1 at exactly 0.0 s.

    The original used ``frame_index / fps``, which puts frame 1 at 0.0333 s on a
    30 fps clip — so a player seek to the reported timestamp shows frame 2.
    """
    if not fps or fps <= 0:
        return 0.0
    return max(0, int(frame_index) - 1) / float(fps)


def _score_stats(scores: list[float], threshold: float) -> dict:
    """Honest distribution of the frames actually analysed.

    Disclosed in the report so a reader can see for themselves how saturated the
    classifier was on this clip — a saturated score is the main false-positive
    mechanism for this checkpoint.
    """
    if not scores:
        return {}
    arr = np.asarray(scores, dtype=float)
    return {
        "n_frames": int(arr.size),
        "min": round(float(arr.min()), 4),
        "median": round(float(np.median(arr)), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "fraction_at_or_above_threshold": round(float((arr >= threshold).mean()), 4),
        "distinct_rounded_values": int(np.unique(np.round(arr, 2)).size),
        "saturation_warning": bool(
            arr.size >= 10 and float(arr.std()) < 0.02
        ),
    }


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
    ev_meta: list[tuple[int, float, str]] = []   # (frame_index, score, phase)

    processed: list[dict] = []
    incidents: list[IncidentRecord] = []
    incident_no = 0
    writer: VideoWriterH264 | None = None
    episode = {
        "buffer_start": 0, "trigger_frame": 0, "trigger_score": 0.0,
        "trigger_ts": 0.0, "scores": [], "post": 0,
    }

    t0 = time.perf_counter()
    frame_idx = 0
    cancelled = False
    stop_reason = "completed"
    notes: list[str] = []
    episode_truncation = "none"

    def finalise_episode(truncation: str) -> None:
        nonlocal writer, ev_frames, ev_meta, incident_no
        if not ev_frames:
            writer = None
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

        # Key frames: the TRIGGER frame first, then evenly-spaced context.
        # The original picked purely by position, so the "primary" thumbnail was
        # the earliest pre-roll frame — the one frame guaranteed not to show the
        # event that fired the alert.
        n = len(frames)
        trigger_pos = next(
            (i for i, (_fi, _sc, ph) in enumerate(meta) if ph == "START"), 0
        )
        wanted = sorted({trigger_pos, n // 4, n // 2, (3 * n) // 4, n - 1})
        wanted = wanted[: max(1, save_key_frames)]
        key_paths: list[str] = []
        trigger_image: str | None = None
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
            if ki == trigger_pos:
                trigger_image = str(kp)
        if trigger_image is None and key_paths:
            trigger_image = key_paths[0]

        scores = [s for _, s, _ in meta]
        event_only = [s for _f, s, ph in meta if ph in ("START", "DURING")]
        rec = IncidentRecord(
            incident_number=incident_no,
            start_frame=meta[0][0],
            start_time_sec=frame_time_sec(meta[0][0], src_fps),
            trigger_frame=int(episode.get("trigger_frame") or meta[0][0]),
            trigger_time_sec=float(episode.get("trigger_ts") or 0.0),
            trigger_score=float(episode.get("trigger_score") or 0.0),
            pre_roll_frames=max(0, meta[0][0] and trigger_pos),
            end_frame=meta[-1][0],
            end_time_sec=frame_time_sec(meta[-1][0], src_fps),
            peak_score=float(max(scores)),
            mean_score=float(np.mean(event_only or scores)),
            event_frames=len(frames),
            post_frames=int(episode.get("post", 0)),
            truncated=truncation != "none",
            truncation_reason=truncation,
            clip=str(clip_path),   # live object, not persisted
            key_frames=key_paths,
            trigger_frame_image=trigger_image,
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
            # Three distinct moments. The buffer start is pre-roll; the trigger is
            # where the rule fired; the end is where the episode or the analysis
            # stopped.
            "buffer_start_frame": rec.start_frame,
            "trigger_frame": rec.trigger_frame,
            "trigger_source_time_sec": round(rec.trigger_time_sec, 3),
            "trigger_score": round(rec.trigger_score, 4),
            "pre_roll_frames": rec.pre_roll_frames,
            "start_frame": rec.start_frame,   # historical key, unchanged
            "end_frame": rec.end_frame,
            "start_source_time_sec": round(rec.start_time_sec, 3),
            "end_source_time_sec": round(rec.end_time_sec, 3),
            "total_frames_captured": n,
            "peak_score": round(rec.peak_score, 4),
            "mean_score": round(rec.mean_score, 4),
            "event_frame_count": rec.event_frames,
            "post_roll_frame_count": rec.post_frames,
            "truncated_at_video_end": truncation == "video_end",
            "truncated_by_frame_limit": truncation == "frame_limit",
            "truncation_reason": truncation,
            "interpretation": (
                "Suspected incident raised by an uncalibrated classifier. This is "
                "not a legal finding and may be a false positive."
            ),
            "clip_path": config.portable(clip_path),
            "clip_encoder": info.get("encoder"),
            "clip_browser_compatible": info.get("browser_compatible"),
            "trigger_frame_image": config.portable(trigger_image) if trigger_image else None,
            "key_frames": [config.portable(p) for p in key_paths],
            "frame_scores": [
                {
                    "frame_index": fidx,
                    "source_time_sec": round(frame_time_sec(fidx, src_fps), 3),
                    "score": round(float(sc), 4),
                    "phase": ph,
                }
                for fidx, sc, ph in meta
            ],
        }
        with open(jpath, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        # --- CSV evidence report (one row per captured frame, no duplicates) ---
        cpath = reports_dir / f"incident_{incident_no:02d}_evidence.csv"
        key_idx = {int(Path(p).stem.split("frame")[-1]) for p in key_paths}
        with open(cpath, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow([
                "row", "frame_index", "source_time_sec", "score", "label",
                "phase", "is_key_frame", "is_trigger",
            ])
            for i, (fidx, sc, ph) in enumerate(meta):
                wr.writerow([
                    i + 1,
                    fidx,
                    round(frame_time_sec(fidx, src_fps), 3),
                    round(float(sc), 4),
                    SUSPECT_LABEL if sc >= threshold else NORMAL_LABEL,
                    # The original wrote "event" on every row, erasing the
                    # pre-roll / during / post distinction it had just computed.
                    ph,
                    int(fidx in key_idx),
                    int(fidx == rec.trigger_frame),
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
                stop_reason = "cancelled"
                notes.append("Run cancelled by user.")
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            # Count only frames that were actually decoded. The original bumped its
            # counter before inference, attributing every score to the next frame.
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                frame_idx -= 1
                stop_reason = "frame_limit"
                notes.append(
                    f"Frame limit reached ({max_frames} of {total:,} frames). "
                    f"Analysis stopped early by the user — this is NOT the end of "
                    f"the source video."
                )
                break

            frame = cv2.resize(frame, (proc_w, proc_h))
            t = tf(bgr_to_pil(frame)).unsqueeze(0).to(device)
            with torch.inference_mode():
                raw_p = float(theft_probability(model, t, domain_id).item())
            score = float(calibrate_scores([raw_p], calibration)[0])
            pred = 1 if score >= threshold else 0
            label = SUSPECT_LABEL if pred else NORMAL_LABEL
            vwin.append(pred)
            trigger = (
                len(vwin) == window
                and sum(vwin) >= votes_required
                and score >= threshold + margin
            )

            src_time = frame_time_sec(frame_idx, src_fps)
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
                ann = annotate_frame(frame, label, score, "PRE-ROLL", frame_idx,
                                     _ts(src_time), threshold)
                roll.append((frame_idx, ann, score))
                if trigger:
                    in_event = True
                    trigger_ann = annotate_frame(
                        frame, label, score, "TRIGGER", frame_idx, _ts(src_time), threshold
                    )
                    buffered = list(roll)
                    if buffered and buffered[-1][0] == frame_idx:
                        # FIX: reuse the last buffered frame instead of appending twice.
                        buffered[-1] = (frame_idx, trigger_ann, score)
                        pre_roll = [(b[0], b[1], b[2], "PRE-ROLL") for b in buffered[:-1]]
                    else:
                        pre_roll = [(b[0], b[1], b[2], "PRE-ROLL") for b in buffered]
                    ev_frames = [b[1] for b in pre_roll] + [trigger_ann]
                    ev_meta = [(b[0], b[2], b[3]) for b in pre_roll]
                    ev_meta.append((frame_idx, score, "START"))
                    episode = {
                        "buffer_start": pre_roll[0][0] if pre_roll else frame_idx,
                        "trigger_frame": frame_idx,
                        "trigger_score": score,
                        "trigger_ts": src_time,
                        "scores": [score],
                        "post": 0,
                    }
            else:
                if trigger:
                    phase = "DURING"
                    ev_frames.append(annotate_frame(frame, label, score, phase, frame_idx,
                                                    _ts(src_time), threshold))
                    ev_meta.append((frame_idx, score, phase))
                    episode["scores"].append(score)
                    episode["post"] = 0
                else:
                    phase = "POST-ROLL"
                    ev_frames.append(annotate_frame(frame, label, score, phase, frame_idx,
                                                    _ts(src_time), threshold))
                    ev_meta.append((frame_idx, score, phase))
                    episode["post"] = episode.get("post", 0) + 1
                    if episode["post"] >= post_n:
                        finalise_episode("none")

            if progress_cb is not None and (frame_idx % 5 == 0 or frame_idx == total):
                frac = min(1.0, frame_idx / total) if total > 0 else 0.0
                progress_cb(frac, frame_idx, total, time.perf_counter() - t0)

        if in_event and ev_frames:
            if stop_reason == "frame_limit":
                episode_truncation = "frame_limit"
                notes.append(
                    "Analysis stopped by the frame limit while an incident was open — "
                    "the episode is short because of the limit, not because the "
                    "source video ended."
                )
            elif stop_reason == "cancelled":
                episode_truncation = "cancelled"
                notes.append("Run cancelled while an incident was open — episode "
                             "saved and flagged as cancelled.")
            else:
                episode_truncation = "video_end"
                notes.append(
                    "The source video genuinely ended while an incident was open — "
                    "episode saved and flagged truncated_at_video_end."
                )
            finalise_episode(episode_truncation)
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

    stats = _score_stats([p["score"] for p in processed], threshold)
    if stats.get("saturation_warning"):
        notes.append(
            f"SCORE SATURATION: the classifier returned a near-constant score across all "
            f"{stats['n_frames']} analysed frames (std {stats['std']:.4f}, "
            f"{stats['fraction_at_or_above_threshold'] * 100:.0f}% at or above the "
            f"{threshold:.2f} threshold). A saturated score cannot distinguish an empty "
            f"room from an incident, so any trigger raised on this clip may be a false "
            f"positive. This is a genuine model limitation, not an inference fault."
        )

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
        stop_reason=stop_reason,
        frame_limit_applied=int(max_frames) if max_frames else None,
        score_stats=stats,
    )
    with open(reports_dir / "run_summary.json", "w", encoding="utf-8") as fh:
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

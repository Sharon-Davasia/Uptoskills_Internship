"""
Video-level and frame-level inference for Module A.

`infer_video` re-implements the original `infer_video()` exactly:

    24 evenly-spaced frames
      -> 3 TTA transforms each -> softmax P(theft) -> mean per frame
      -> trimmed mean of frame scores (drop 10% from each end) = cnn_score
      -> optical-flow score over 6 frame pairs
      -> trim_score = 0.80*cnn + 0.20*flow
      -> vote: any window of 6 frames with >= VOTE_REQUIRED[domain] positives
      -> pred = vote AND trim_score >= threshold + ENS_MARGIN[domain]

The only substitution is the score mapping: with no serialised isotonic
regressor the raw softmax is used directly (see calibration.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from core import config
from inference.evidence_capture.architecture import EvidenceModelV8, theft_probability
from inference.evidence_capture.calibration import CalibrationStatus, calibrate_scores
from inference.evidence_capture.preprocessing import tta_variants


@dataclass
class FrameScore:
    frame_index: int
    timestamp_sec: float
    raw_score: float
    model_score: float
    predicted: int
    tta_scores: list[float] = field(default_factory=list)

    @property
    def label(self) -> str:
        return "theft" if self.predicted else "normal"


@dataclass
class VideoInferenceResult:
    video: str
    domain_id: int
    domain_label: str
    n_frames_sampled: int
    total_frames: int
    fps: float
    duration_sec: float
    frame_scores: list[FrameScore]
    cnn_score: float
    flow_score: float
    trim_score: float
    threshold: float
    margin: float
    votes_required: int
    vote_window: int
    vote_hit: bool
    predicted_theft: bool
    calibration_mode: str
    elapsed_ms: float
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return "theft" if self.predicted_theft else "normal"

    def to_dict(self) -> dict:
        return {
            "video": self.video,
            "domain_id": self.domain_id,
            "domain_label": self.domain_label,
            "n_frames_sampled": self.n_frames_sampled,
            "total_frames": self.total_frames,
            "fps": round(self.fps, 3),
            "duration_sec": round(self.duration_sec, 3),
            "cnn_score": round(self.cnn_score, 6),
            "flow_score": round(self.flow_score, 6),
            "trim_score": round(self.trim_score, 6),
            "threshold": self.threshold,
            "ensemble_margin": self.margin,
            "votes_required": self.votes_required,
            "vote_window": self.vote_window,
            "vote_hit": self.vote_hit,
            "predicted_theft": self.predicted_theft,
            "label": self.label,
            "calibration_mode": self.calibration_mode,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "notes": self.notes,
            "frame_scores": [
                {
                    "frame_index": f.frame_index,
                    "timestamp_sec": round(f.timestamp_sec, 3),
                    "raw_score": round(f.raw_score, 6),
                    "model_score": round(f.model_score, 6),
                    "predicted": f.predicted,
                    "label": f.label,
                    "tta_scores": [round(x, 6) for x in f.tta_scores],
                }
                for f in self.frame_scores
            ],
        }


def compute_flow_score(video_path: str, sample_pairs: int = 8) -> float:
    """Verbatim port of the original `compute_flow_score()`."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total < 2:
        cap.release()
        return 0.5

    idxs = np.linspace(0, total - 2, min(sample_pairs, total - 1), dtype=int)
    mags = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret1, f1 = cap.read()
        ret2, f2 = cap.read()
        if not ret1 or not ret2:
            continue
        g1 = cv2.cvtColor(cv2.resize(f1, (112, 112)), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.resize(f2, (112, 112)), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mags.append(float(np.percentile(mag, 90)))
    cap.release()
    if not mags:
        return 0.5
    raw = float(np.mean(mags))
    return float(1.0 / (1.0 + np.exp(-0.4 * (raw - 5.0))))


def trimmed_mean(scores: list[float], trim_frac: float = 0.10) -> float:
    """Original: drop 10% of the sorted scores at each end, then average."""
    if not scores:
        return 0.0
    arr = np.array(scores, dtype=float)
    k = max(1, int(len(arr) * trim_frac))
    if len(arr) > 2 * k:
        return float(np.mean(np.sort(arr)[k:-k]))
    return float(np.mean(arr))


def temporal_vote(frame_scores: list[float], threshold: float, votes_required: int, window: int) -> bool:
    """Original vote rule: any window of `window` frames holding >= votes_required."""
    votes = [1 if p >= threshold else 0 for p in frame_scores]
    if not votes:
        return False
    span = min(window, len(votes))
    for i in range(max(1, len(votes) - span + 1)):
        if sum(votes[i:i + span]) >= votes_required:
            return True
    return False


@torch.inference_mode()
def infer_video(
    model: EvidenceModelV8,
    video_path: str,
    device: torch.device,
    domain_id: int,
    calibration: CalibrationStatus,
    n_frames: int = config.EVIDENCE_N_FRAMES,
    use_tta: bool = True,
    use_flow: bool = True,
    threshold_override: float | None = None,
) -> VideoInferenceResult:
    """Fast video-level classification with the original scoring recipe."""
    import time

    t_start = time.perf_counter()
    notes: list[str] = []

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_v = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not cap.isOpened() or total <= 0:
        cap.release()
        raise ValueError("Cannot decode video (unreadable or zero frames).")

    threshold = (
        float(threshold_override) if threshold_override is not None
        else calibration.threshold_for_domain(domain_id)
    )
    margin = config.EVIDENCE_ENS_MARGIN.get(domain_id, 0.05)
    votes_required = config.EVIDENCE_VOTE_REQUIRED.get(domain_id, 3)
    window = config.EVIDENCE_VOTE_WINDOW

    idxs = np.linspace(0, total - 1, min(n_frames, total), dtype=int)
    frame_scores: list[FrameScore] = []

    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        if use_tta:
            scores = [
                float(theft_probability(model, t, domain_id).item())
                for t in tta_variants(frm, device)
            ]
        else:
            from inference.evidence_capture.preprocessing import base_transform, bgr_to_pil

            t = base_transform()(bgr_to_pil(frm)).unsqueeze(0).to(device)
            scores = [float(theft_probability(model, t, domain_id).item())]
        raw = float(np.mean(scores))
        mapped = calibrate_scores([raw], calibration)[0]
        frame_scores.append(
            FrameScore(
                frame_index=int(idx),
                timestamp_sec=float(idx) / fps_v if fps_v else 0.0,
                raw_score=raw,
                model_score=mapped,
                predicted=1 if mapped >= threshold else 0,
                tta_scores=scores,
            )
        )
    cap.release()

    if not frame_scores:
        raise ValueError("No frames could be decoded from the video.")

    cnn_score = trimmed_mean([f.model_score for f in frame_scores])
    if use_flow:
        flow_score = compute_flow_score(str(video_path), sample_pairs=6)
    else:
        flow_score = 0.5
        notes.append("Optical-flow fusion disabled by user; neutral 0.5 substituted "
                     "so the fusion weight is preserved but carries no signal.")
    trim_score = (1 - config.EVIDENCE_FLOW_WEIGHT) * cnn_score + config.EVIDENCE_FLOW_WEIGHT * flow_score

    vote_hit = temporal_vote([f.model_score for f in frame_scores], threshold, votes_required, window)
    predicted = bool(vote_hit and trim_score >= threshold + margin)

    if not calibration.is_calibrated:
        notes.append(
            "Uncalibrated run: raw softmax thresholded at the provisional value "
            f"{threshold:.2f} (isotonic regressors unavailable)."
        )
    if len(frame_scores) < n_frames:
        notes.append(f"Only {len(frame_scores)} of {n_frames} target frames were decodable.")

    return VideoInferenceResult(
        video=str(video_path),
        domain_id=domain_id,
        domain_label=config.DOMAIN_LABELS.get(domain_id, str(domain_id)),
        n_frames_sampled=len(frame_scores),
        total_frames=total,
        fps=fps_v,
        duration_sec=total / fps_v if fps_v else 0.0,
        frame_scores=frame_scores,
        cnn_score=cnn_score,
        flow_score=flow_score,
        trim_score=trim_score,
        threshold=threshold,
        margin=margin,
        votes_required=votes_required,
        vote_window=window,
        vote_hit=vote_hit,
        predicted_theft=predicted,
        calibration_mode=calibration.mode,
        elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
        notes=notes,
    )

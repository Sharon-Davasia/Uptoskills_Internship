"""Live inference correctness: classifier, calibration, zone rules."""
from __future__ import annotations

import pytest
import torch

from core import config
from inference.evidence_capture.classifier import (
    compute_flow_score,
    temporal_vote,
    trimmed_mean,
)
from inference.evidence_capture.calibration import get_calibration_status


# ------------------------- scoring primitives -------------------------
def test_trimmed_mean_drops_tails():
    scores = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    # 10 values -> k = 1 -> drop min and max -> mean of middle eight
    assert trimmed_mean(scores) == pytest.approx(0.875)


def test_trimmed_mean_handles_short_lists():
    assert trimmed_mean([0.4]) == pytest.approx(0.4)
    assert trimmed_mean([0.2, 0.6]) == pytest.approx(0.4)
    assert trimmed_mean([]) == 0.0


def test_temporal_vote_requires_votes_in_window():
    # window 6, need 5: only four positives -> no vote
    assert temporal_vote([0.9] * 4 + [0.1] * 4, 0.5, 5, 6) is False
    # five consecutive positives -> vote
    assert temporal_vote([0.1, 0.9, 0.9, 0.9, 0.9, 0.9], 0.5, 5, 6) is True


def test_temporal_vote_short_video_uses_available_frames():
    # 3 frames, need 5 votes -> impossible
    assert temporal_vote([0.9, 0.9, 0.9], 0.5, 5, 6) is False


def test_vote_thresholds_match_original_source():
    assert config.EVIDENCE_VOTE_REQUIRED == {0: 5, 1: 3, 2: 3}
    assert config.EVIDENCE_VOTE_WINDOW == 6
    assert config.EVIDENCE_ENS_MARGIN == {0: 0.08, 1: 0.05, 2: 0.04}
    assert config.EVIDENCE_FLOW_WEIGHT == 0.20


def test_flow_score_range_on_real_video(sample_video):
    score = compute_flow_score(str(sample_video), sample_pairs=4)
    assert 0.0 <= score <= 1.0


def test_flow_score_returns_neutral_for_unreadable_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk")
    assert compute_flow_score(str(bad)) == 0.5


# ------------------------- model-level inference -------------------------
def test_softmax_probabilities_are_valid(evidence_model):
    model, _ = evidence_model
    batch = torch.rand(4, 3, 224, 224)
    with torch.inference_mode():
        logits = model(batch, torch.tensor([0, 0, 1, 2]))
        probs = torch.softmax(logits, dim=1)
    assert probs.shape == (4, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_domain_embedding_changes_output(evidence_model):
    """The three domain embeddings must not be identical after training."""
    model, _ = evidence_model
    assert not torch.allclose(model.dom_scale.weight[0], model.dom_scale.weight[1])
    x = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        f0 = model.extract_feat(x, torch.tensor([0]))
        f2 = model.extract_feat(x, torch.tensor([2]))
    assert not torch.allclose(f0, f2)


def test_eval_mode_disables_dropout(evidence_model):
    model, _ = evidence_model
    assert model.training is False
    x = torch.rand(2, 3, 224, 224)
    dom = torch.tensor([0, 0])
    with torch.inference_mode():
        a = model(x, dom)
        b = model(x, dom)
    assert torch.allclose(a, b), "dropout must be disabled for reproducible inference"


def test_video_inference_runs_on_real_file(evidence_model, sample_video, calibration):
    from inference.evidence_capture.classifier import infer_video

    model, _ = evidence_model
    res = infer_video(model, str(sample_video), torch.device("cpu"), 0, calibration,
                      n_frames=6, use_tta=True, use_flow=True)
    assert res.n_frames_sampled == 6
    assert 0 <= res.cnn_score <= 1
    assert 0 <= res.flow_score <= 1
    assert 0 <= res.trim_score <= 1
    assert res.trim_score == pytest.approx(
        0.8 * res.cnn_score + 0.2 * res.flow_score, abs=1e-6
    )
    assert res.label in ("theft", "normal")
    assert len(res.frame_scores) == 6


def test_video_inference_rejects_bad_file(evidence_model, tmp_path, calibration):
    from inference.evidence_capture.classifier import infer_video

    model, _ = evidence_model
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        infer_video(model, str(bad), torch.device("cpu"), 0, calibration, n_frames=4)


# ------------------------- calibration honesty -------------------------
def test_calibration_reports_absence_honestly():
    cal = get_calibration_status()
    assert cal.is_calibrated is False
    assert cal.mode == "uncalibrated"
    assert cal.calibrator_source is None
    # historical numbers are retained as context only
    assert cal.historical_thresholds == {0: 0.5, 1: 0.44, 2: 0.38}
    # and must never be used as raw thresholds
    for d in (0, 1, 2):
        assert cal.threshold_for_domain(d) == config.PROVISIONAL_RAW_THRESHOLD


def test_calibration_search_ignores_its_own_source():
    from inference.evidence_capture.calibration import search_calibration_artifacts

    hits = search_calibration_artifacts()
    assert not any("inference/evidence_capture" in h for h in hits)


# ------------------------- zone rule logic -------------------------
def test_zone_for_point_first_match_wins():
    from inference.zone_violation.zone_manager import build_pixel_zones, zone_for_point

    zones = build_pixel_zones(1000, 100, config.ZONE_ROI)
    # x=320 falls in both ENTRY (0-350) and CENTER (300-700); ENTRY is first
    assert zone_for_point(320, 50, zones) == "ENTRY"
    assert zone_for_point(500, 50, zones) == "CENTER"
    assert zone_for_point(900, 50, zones) == "EXIT"


def test_track_interpolator_fills_short_gaps():
    from inference.zone_violation.tracker import TrackInterpolator

    interp = TrackInterpolator(max_gap=5)
    interp.update([(1, 0, 0, 10, 10)])
    interp.update([])   # gap frame
    out = interp.update([(1, 20, 0, 30, 10)])
    ids = [t[0] for t in out]
    assert ids.count(1) >= 2, "gap should be interpolated"
    assert len(out) == 2  # current detection + 1 interpolated


def test_person_zone_tracker_emits_events():
    from inference.zone_violation.tracker import PersonZoneTracker
    from inference.zone_violation.zone_manager import build_pixel_zones

    zones = build_pixel_zones(1000, 100, config.ZONE_ROI)
    tracker = PersonZoneTracker()
    first = tracker.update([(7, 10, 10, 60, 90)], zones)
    assert first[7]["event"] == "ENTRY"
    assert first[7]["zone"] == "ENTRY"
    second = tracker.update([(7, 800, 10, 900, 90)], zones)
    assert second[7]["event"] == "MOVE"
    assert second[7]["zone"] == "EXIT"


def test_alert_persistence_holds_then_clears():
    from inference.zone_violation.alert_manager import AlertPersistenceManager

    mgr = AlertPersistenceManager(hold_frames=2)
    violations = [{"confidence": 0.8}]
    shown, _ = mgr.update(violations)
    assert len(shown) == 1
    shown, _ = mgr.update([])   # 1 frame since
    assert len(shown) == 1
    shown, _ = mgr.update([])   # 2 frames
    assert len(shown) == 1
    shown, _ = mgr.update([])   # 3 frames -> cleared
    assert shown == []


def test_temporal_detector_honours_window_argument():
    from inference.zone_violation.alert_manager import TemporalZoneViolationDetector

    d = TemporalZoneViolationDetector(window=7, threshold=2)
    assert d.pair_history.default_factory().maxlen == 7


def test_no_violation_for_stationary_pair():
    from inference.zone_violation.alert_manager import TemporalZoneViolationDetector

    det = TemporalZoneViolationDetector(window=15, threshold=3)
    tracks = [(1, 100, 100, 160, 300), (2, 400, 100, 460, 300)]
    for _ in range(10):
        assert det.detect(tracks) == []

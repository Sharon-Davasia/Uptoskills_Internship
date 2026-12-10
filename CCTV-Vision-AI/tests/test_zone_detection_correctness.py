"""Acceptance tests for the Zone Violation Detection correctness fix.

Background
----------
On Windows the module processed Robbery020 and reported **zero persons, zero
track IDs, zero alerts** while people were plainly visible in later frames. Two
independent defects were confirmed:

1. **Counting.** ``run_detection`` only read ``boxes`` when ``boxes.id`` was not
   ``None``, and recorded ``len(tracks)`` as the person count. Ultralytics'
   tracker callback replaces result boxes with tracker output and leaves
   ``boxes.id`` as ``None`` whenever the tracker returns nothing — which happens
   on the first sighting of a person. A real detection at confidence 0.27 was
   therefore discarded (verified: frame 294 of the clip).

2. **Analysis window.** The first ~10 seconds of Robbery020 contain no people at
   all; the first detectable person appears around frame 240 at 12 fps. A
   120-frame limit from frame 1 analysed an empty room, so zero detections were
   also *correct* for that segment.

These tests exercise the fixed behaviour on real repository footage and on
synthetic arrays. They never assert that a detection must exist where the model
genuinely returns none.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from core import config
from inference.zone_violation.detection_capture import (
    DetectionCapture,
    FrameDetections,
    _boxes_to_records,
    reset_tracker,
    source_timestamp,
    tracked_boxes,
    tracker_config,
)
from inference.zone_violation.renderer import draw_frame, draw_stale_overlay
from inference.zone_violation.zone_manager import build_pixel_zones

pytestmark = pytest.mark.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    """The real trained checkpoint, loaded once."""
    import torch

    from inference.zone_violation.detector import get_zone_model

    m, report = get_zone_model(torch.device("cpu"))
    assert m is not None and report.verified
    return m


@pytest.fixture(scope="module")
def robbery_frames():
    """Real frames from Robbery020: an empty early segment and a populated later one."""
    import cv2

    clip = config.ROBBERY020_CLIP
    if not clip.exists():
        pytest.skip("Robbery020 clip not available")
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        pytest.skip("cannot open Robbery020")
    empty = populated = marginal = None
    for idx in range(1, 620):
        ok, frame = cap.read()
        if not ok:
            break
        if idx == 60:
            empty = frame.copy()
        if idx == 240:
            populated = frame.copy()
        if idx == 600:
            marginal = frame.copy()
    cap.release()
    if empty is None or populated is None:
        pytest.skip("could not decode the required frames")
    return {"empty": empty, "populated": populated, "marginal": marginal, "clip": clip}


def _synthetic_boxes(records):
    """Build a minimal Boxes-like object from dicts (no torch/ultralytics needed)."""

    class _B:
        def __init__(self, recs, with_ids):
            import torch

            self.xyxy = torch.tensor(
                [[r["x1"], r["y1"], r["x2"], r["y2"]] for r in recs], dtype=torch.float32
            ) if recs else torch.zeros((0, 4))
            self.conf = torch.tensor([r["conf"] for r in recs], dtype=torch.float32) \
                if recs else torch.zeros((0,))
            ids = [r.get("track_id") for r in recs]
            if with_ids and recs and all(i is not None for i in ids):
                self.id = torch.tensor(ids, dtype=torch.float32)
            else:
                self.id = None

        def __len__(self):
            return len(self.xyxy)

    return _B(records, True)


# ---------------------------------------------------------------------------
# 1. timestamps and window bookkeeping
# ---------------------------------------------------------------------------

def test_source_timestamp_is_one_based():
    """Frame 1 is t=0. Using idx/fps shifted every alert one frame late."""
    assert source_timestamp(1, 12.0) == 0.0
    assert source_timestamp(2, 12.0) == pytest.approx(1 / 12, abs=1e-9)
    assert source_timestamp(13, 12.0) == pytest.approx(1.0)
    assert source_timestamp(10, 0) == 0.0


# ---------------------------------------------------------------------------
# 2. the counting defect: valid detections without tracking IDs
# ---------------------------------------------------------------------------

def test_untracked_detection_is_counted_not_discarded():
    """The core regression: a detection with no ID must still count."""
    cap = DetectionCapture()
    det = FrameDetections(frame_index=294, timestamp=24.4)
    det.raw = [{"track_id": None, "x1": 100, "y1": 80, "x2": 200, "y2": 300,
                "conf": 0.27, "source": "detector"}]
    # the tracker reported the box but assigned no identity
    cap.reconcile(det, [{"track_id": None, "x1": 100, "y1": 80, "x2": 200, "y2": 300,
                         "conf": 0.27, "source": "tracker"}])
    assert det.n_raw == 1, "the raw detection is the network's real output"
    assert det.n_tracked == 0, "a None id is NOT a tracked person"
    assert det.n_untracked == 1
    assert det.tracker_note, "the frame should explain why no ID was assigned"
    # and it must not reach the rule layer
    assert tracked_boxes(det) == []


def test_tracked_detection_is_counted_and_passed_to_rules():
    cap = DetectionCapture()
    det = FrameDetections(frame_index=300, timestamp=25.0)
    det.raw = [{"track_id": None, "x1": 285, "y1": 63, "x2": 481, "y2": 479, "conf": 0.42}]
    cap.reconcile(det, [{"track_id": 10, "x1": 285, "y1": 63, "x2": 481, "y2": 479,
                         "conf": 0.42, "source": "tracker"}])
    assert det.n_raw == 1
    assert det.n_tracked == 1
    assert det.n_untracked == 0
    assert tracked_boxes(det) == [(10, 285, 63, 481, 479)]


def test_zero_detections_is_a_valid_result():
    cap = DetectionCapture()
    det = cap.reconcile(FrameDetections(frame_index=1, timestamp=0.0), [])
    assert det.n_raw == 0 and det.n_tracked == 0 and det.n_untracked == 0
    assert tracked_boxes(det) == []
    row = det.to_row()
    assert row["raw_detections"] == 0
    assert row["max_confidence"] == 0.0


def test_multiple_persons_are_counted_individually():
    cap = DetectionCapture()
    det = FrameDetections(frame_index=2000, timestamp=166.6)
    det.raw = [
        {"track_id": None, "x1": 10, "y1": 10, "x2": 100, "y2": 300, "conf": 0.81},
        {"track_id": None, "x1": 300, "y1": 40, "x2": 380, "y2": 320, "conf": 0.79},
        {"track_id": None, "x1": 500, "y1": 60, "x2": 560, "y2": 340, "conf": 0.14},
    ]
    cap.reconcile(det, [
        {"track_id": 1, "x1": 10, "y1": 10, "x2": 100, "y2": 300, "conf": 0.81},
        {"track_id": 2, "x1": 300, "y1": 40, "x2": 380, "y2": 320, "conf": 0.79},
    ])
    assert det.n_raw == 3
    assert det.n_tracked == 2
    assert det.n_untracked == 1, "the 0.14-confidence person is real but untracked"
    assert sorted(t[0] for t in tracked_boxes(det)) == [1, 2]


def test_reconcile_matching_tolerates_refined_boxes():
    """The tracker may shift a box; matching must not require exact equality."""
    cap = DetectionCapture()
    det = FrameDetections(frame_index=5, timestamp=0.4)
    det.raw = [{"track_id": None, "x1": 100, "y1": 100, "x2": 200, "y2": 300, "conf": 0.5}]
    cap.reconcile(det, [{"track_id": 7, "x1": 104, "y1": 96, "x2": 204, "y2": 297,
                         "conf": 0.5}])
    assert det.n_tracked == 1
    assert det.n_untracked == 0


# ---------------------------------------------------------------------------
# 3. tracker lifecycle
# ---------------------------------------------------------------------------

def test_tracker_config_is_reported_not_changed():
    """The installed tracker settings must be readable and must keep their values."""
    cfg = tracker_config(model=None)  # type: ignore[arg-type]
    assert cfg.get("loaded") or "error" in cfg
    if cfg.get("loaded"):
        # BoT-SORT defaults shipped with ultralytics 8.4.x; the brief forbids
        # silently altering them.
        assert cfg["tracker_type"] == "botsort"
        assert cfg["track_high_thresh"] == pytest.approx(0.25)
        assert cfg["new_track_thresh"] == pytest.approx(0.25)
        assert cfg["track_low_thresh"] == pytest.approx(0.1)


def test_reset_does_not_multiply_tracker_callbacks(model):
    """Regression: dropping the predictor re-registered the tracker every call.

    Each extra registration ran tracking post-processing again per frame, which
    produced duplicate boxes for one person and inflated the ID counter.
    """
    frame = np.full((240, 320, 3), 120, np.uint8)
    before = len(model.callbacks["on_predict_postprocess_end"])
    for _ in range(3):
        model.track(frame, persist=True, imgsz=320, conf=0.25, device="cpu",
                    half=False, classes=[0], verbose=False)
        reset_tracker(model)
    after = len(model.callbacks["on_predict_postprocess_end"])
    assert after <= before + 1, (
        f"tracker callbacks grew from {before} to {after}; each extra callback "
        f"tracks the frame again"
    )


def test_consecutive_runs_do_not_reuse_ids():
    """Two independent runs must both start from a fresh track counter."""
    from inference.zone_violation.pipeline import run_zone_detection

    clip = config.ROBBERY020_CLIP
    if not clip.exists():
        pytest.skip("Robbery020 not available")
    import torch
    import tempfile

    from inference.zone_violation.detector import get_zone_model

    m, _ = get_zone_model(torch.device("cpu"))
    ids_seen = []
    for i in range(2):
        d = Path(tempfile.mkdtemp()) / f"run{i}"
        d.mkdir()
        r = run_zone_detection(
            m, clip, torch.device("cpu"), d, run_id=f"consec{i}",
            max_frames=20, start_seconds=150.0, save_video=False,
        )
        ids_seen.append(set(r.unique_track_ids))
    # A leaked ID counter would make the second run start well above the first.
    if ids_seen[0] and ids_seen[1]:
        assert min(ids_seen[1]) <= max(ids_seen[0]) + 2, (
            f"run 2 started at id {min(ids_seen[1])} after run 1 reached "
            f"{max(ids_seen[0])} — tracker state leaked between runs"
        )


# ---------------------------------------------------------------------------
# 4. real repository footage: the measured behaviour
# ---------------------------------------------------------------------------

def test_robbery020_early_segment_genuinely_has_no_people(model, robbery_frames):
    """The reported zero count was partly CORRECT for this segment.

    This test exists so the fix is not credited with inventing detections: at
    frame 60 the model really does return nothing.
    """
    res = model.predict(robbery_frames["empty"], imgsz=640, conf=0.10, iou=0.7,
                        device="cpu", half=False, classes=[0], verbose=False)
    dets = _boxes_to_records(res[0].boxes, with_ids=False)
    assert dets == [], (
        "the early segment now reports detections; if this changes, the "
        "zero-count narrative in the docs must be revisited"
    )


def test_robbery020_later_segment_has_detectable_people(model, robbery_frames):
    """People ARE present later; the fixed pipeline must see them.

    Measured: frame 240 detects 1 person at confidence 0.506, which survives a
    threshold as high as 0.35. Frame 600 is reported separately below because it
    is genuinely marginal (0.12) — the model is weak on this camera angle.
    """
    res = model.predict(robbery_frames["populated"], imgsz=640, conf=0.35, iou=0.7,
                        device="cpu", half=False, classes=[0], verbose=False)
    dets = _boxes_to_records(res[0].boxes, with_ids=False)
    assert len(dets) >= 1, (
        "frame 240 previously detected a person at 0.506; a regression here means "
        "detection itself broke"
    )
    assert max(d["conf"] for d in dets) > 0.4
    for d in dets:
        assert 0.0 < d["conf"] <= 1.0
        assert d["x2"] > d["x1"] and d["y2"] > d["y1"]
        assert d["track_id"] is None, "predict() must not invent tracking IDs"


def test_marginal_frame_is_reported_as_a_model_limitation(model, robbery_frames):
    """Honest limitation: this checkpoint is weak on the overhead angle.

    At frame 600 the person is still visible but scores only 0.12, so the model
    returns nothing at the operating threshold of 0.25. The fix must not be
    credited for seeing people the network genuinely scores below threshold.
    """
    if robbery_frames.get("marginal") is None:
        pytest.skip("marginal frame not captured")
    at_op = model.predict(robbery_frames["marginal"], imgsz=640, conf=0.25, iou=0.7,
                          device="cpu", half=False, classes=[0], verbose=False)
    at_low = model.predict(robbery_frames["marginal"], imgsz=640, conf=0.10, iou=0.7,
                           device="cpu", half=False, classes=[0], verbose=False)
    n_op = len(_boxes_to_records(at_op[0].boxes, with_ids=False))
    n_low = len(_boxes_to_records(at_low[0].boxes, with_ids=False))
    # Either the model misses it at the operating threshold, or it detects it —
    # both are acceptable facts, but the low-threshold pass must find >= the high.
    assert n_low >= n_op
    assert n_low <= 1, "the model should not hallucinate extra people here"


def test_register_tracker_callbacks_contaminate_later_predict(model, robbery_frames):
    """Documented behaviour: predict() after track() returns TRACKED results.

    This is not our bug — it is how ultralytics registers trackers on the model —
    but it silently defeats "use predict() for raw counts", so it is pinned here.
    """
    from inference.zone_violation.detection_capture import (
        strip_tracker_callbacks,
        tracker_callbacks_present,
    )

    frame = robbery_frames["populated"]
    strip_tracker_callbacks(model)
    assert tracker_callbacks_present(model) == 0
    clean = model.predict(frame, imgsz=640, conf=0.25, device="cpu", half=False,
                          classes=[0], verbose=False)[0].boxes
    assert clean.id is None, "a stripped model must return raw detections"

    model.track(frame, persist=True, imgsz=640, conf=0.25, device="cpu",
                half=False, classes=[0], verbose=False)
    assert tracker_callbacks_present(model) >= 1
    contaminated = model.predict(frame, imgsz=640, conf=0.25, device="cpu",
                                 half=False, classes=[0], verbose=False)[0].boxes
    assert contaminated.id is not None, (
        "tracker callbacks no longer contaminate predict(); the diagnostics module "
        "can be simplified"
    )

    strip_tracker_callbacks(model)
    assert tracker_callbacks_present(model) == 0
    assert model.predict(frame, imgsz=640, conf=0.25, device="cpu", half=False,
                         classes=[0], verbose=False)[0].boxes.id is None


def test_detection_on_real_frames_without_ids_is_still_drawn(robbery_frames):
    """A detection with no ID must appear in the annotated frame."""
    det = FrameDetections(frame_index=600, timestamp=49.9)
    det.raw = [{"track_id": None, "x1": 285, "y1": 63, "x2": 481, "y2": 479, "conf": 0.42}]
    frame = robbery_frames["populated"].copy()
    before = frame.copy()
    out = draw_frame(frame, [], [], {}, build_pixel_zones(frame.shape[1], frame.shape[0]),
                     600, 5.0, raw_detections=det.raw)
    assert out.shape == before.shape
    assert not np.array_equal(out, before), "no pixels were drawn for an untracked person"


# ---------------------------------------------------------------------------
# 5. feature extraction from a real result object
# ---------------------------------------------------------------------------

def test_boxes_without_ids_yield_records_with_none(model, robbery_frames):
    import torch

    from inference.zone_violation.detector import get_zone_model
    from inference.zone_violation.detection_capture import strip_tracker_callbacks

    # A fresh model instance: tracker callbacks registered by an earlier track()
    # stay on the cached model and would make predict() return tracked results.
    m, _ = get_zone_model(torch.device("cpu"))
    strip_tracker_callbacks(m)
    res = m.predict(robbery_frames["populated"], imgsz=640, conf=0.25, iou=0.7,
                    device="cpu", half=False, classes=[0], verbose=False)
    boxes = res[0].boxes
    assert boxes.id is None, "predict() results carry no ids"
    recs = _boxes_to_records(boxes, with_ids=True)
    assert recs, "expected at least one detection"
    assert all(r["track_id"] is None for r in recs), "ids must never be fabricated"
    assert all(0 < r["conf"] <= 1 for r in recs)


# ---------------------------------------------------------------------------
# 6. frame stride preserves the current source frame
# ---------------------------------------------------------------------------

def test_stale_overlay_keeps_current_frame_and_marks_it(robbery_frames):
    """Striding must not re-write the previous image (which froze the video)."""
    current = robbery_frames["populated"].copy()
    previous = robbery_frames["empty"].copy()
    zones = build_pixel_zones(current.shape[1], current.shape[0])
    out = draw_stale_overlay(current, previous, {}, zones, frame_idx=301,
                             analysis_frame=300, stride=2)
    # The output must be much closer to the CURRENT frame than to the previous one.
    diff_current = np.abs(out.astype(int) - current.astype(int)).mean()
    diff_previous = np.abs(out.astype(int) - previous.astype(int)).mean()
    assert diff_current < diff_previous, (
        "the stale overlay looks more like the previous frame than the current one"
    )


def test_stride_output_is_not_a_frozen_duplicate(robbery_frames):
    a = robbery_frames["empty"]
    b = robbery_frames["populated"]
    zones = build_pixel_zones(b.shape[1], b.shape[0])
    out_a = draw_stale_overlay(a, b, {}, zones, 301, 300, 2)
    out_b = draw_stale_overlay(b, b, {}, zones, 302, 300, 2)
    assert not np.array_equal(out_a, out_b), "consecutive strided frames are identical"


# ---------------------------------------------------------------------------
# 7. UI counters match the exported reports
# ---------------------------------------------------------------------------

def test_report_counts_are_internally_consistent(tmp_path):
    """Every reported total must agree with the per-frame records."""
    from inference.zone_violation.pipeline import run_zone_detection
    import torch

    clip = config.ROBBERY020_CLIP
    if not clip.exists():
        pytest.skip("Robbery020 not available")
    from inference.zone_violation.detector import get_zone_model

    m, _ = get_zone_model(torch.device("cpu"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    res = run_zone_detection(m, clip, torch.device("cpu"), run_dir, run_id="consistency",
                             max_frames=140, start_seconds=150.0, save_video=False)

    summary = json.loads((run_dir / "reports" / "run_summary.json").read_text())
    rows = list(csv.DictReader((run_dir / "detection_metrics.csv").open()))
    assert len(rows) == res.frames_analysed

    csv_raw = sum(int(r["raw_detections"]) for r in rows)
    csv_tracked = sum(int(r["tracked_detections"]) for r in rows)
    csv_untracked = sum(int(r["untracked_detections"]) for r in rows)
    assert summary["raw"]["total_detections"] == csv_raw == res.total_detections
    assert summary["tracking"]["tracked_detections"] == csv_tracked
    assert summary["tracking"]["detections_without_track_id"] == csv_untracked
    # raw == tracked + untracked: nothing may vanish between the two layers
    assert csv_raw == csv_tracked + csv_untracked

    assert summary["analysis_window"]["first_source_frame"] == 1801  # 150 s @ 12 fps
    assert summary["analysis_window"]["start_time_sec"] == pytest.approx(150.0, abs=0.1)

    # per-frame records are exported for the examiner
    assert len(summary["frame_detections"]) == res.frames_analysed
    for fr in summary["frame_detections"]:
        assert fr["raw_detections"] == fr["tracked_detections"] + fr["untracked_detections"]


# ---------------------------------------------------------------------------
# 8. the three outcomes are three different messages
# ---------------------------------------------------------------------------

def test_three_outcomes_are_distinguished():
    from inference.zone_violation.diagnostics import outcome_explanation

    base = {"ok": True, "operating_confidence": 0.25,
            "analysed_range": {"start_frame": 1, "end_frame": 120,
                               "start_seconds": 0.0, "end_seconds": 10.0},
            "tracker": {"config": {"new_track_thresh": 0.25}}}

    a = outcome_explanation({**base, "outcome": "no_detections"})
    b = outcome_explanation({**base, "outcome": "detected_untracked"})
    c = outcome_explanation({**base, "outcome": "tracked"})

    assert a[0] == "err" and a[1].startswith("A.")
    assert b[0] == "warn" and b[1].startswith("B.")
    assert c[0] == "ok" and c[1].startswith("C.")
    # A must not reassure; C must not claim a crime occurred
    assert "no persons detected" in a[1].lower()
    assert "valid zero-alert" in c[2].lower() or "no interaction alerts" in c[2].lower()


def test_zero_detection_chart_is_not_a_blank_panel():
    """An empty alert chart must still show the detection trace and say why."""
    import types

    import modules.zone_violation as zv

    fake = types.SimpleNamespace(
        alerts=[], grouped_incidents=[], total_detections=0, frame_records=[],
    )
    fig = zv._alert_timeline(fake)
    assert fig.layout.annotations, "no explanatory annotation on an empty chart"

    with_records = types.SimpleNamespace(
        alerts=[], grouped_incidents=[], total_detections=3,
        frame_records=[{"timestamp_sec": 1.0, "raw_detections": 1, "tracked_detections": 0},
                       {"timestamp_sec": 2.0, "raw_detections": 2, "tracked_detections": 1}],
    )
    fig2 = zv._alert_timeline(with_records)
    names = " ".join(t.name or "" for t in fig2.data)
    assert "raw detections" in names and "tracked" in names, (
        "the empty-alert chart does not show that people were detected"
    )


# ---------------------------------------------------------------------------
# 9. start-timestamp selection
# ---------------------------------------------------------------------------

def test_start_timestamp_selects_a_populated_segment(model):
    from inference.zone_violation.diagnostics import scan_frames

    clip = config.ROBBERY020_CLIP
    if not clip.exists():
        pytest.skip("Robbery020 not available")

    rep = scan_frames(model, clip, "cpu", start_seconds=150.0, n_frames=3,
                      sample_span_seconds=30.0)
    assert rep["ok"]
    rng = rep["analysed_range"]
    assert rng["start_seconds"] >= 149.0
    assert rng["start_frame"] > 1700
    # four thresholds must each be reported
    assert len(rep["thresholds"]) == 4
    for conf, data in rep["thresholds"].items():
        assert "frames" in data and len(data["frames"]) >= 1
    # tracker config is reported, not mutated
    assert rep["tracker"]["config"]

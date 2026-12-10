"""Regression tests for four final Zone Violation Detection correctness fixes.

1. **Frame accounting.** ``frames_processed``, processing FPS, progress counters
   and run duration must describe frames processed *since the selected start
   timestamp*. Absolute source-frame indices are preserved separately for
   evidence timestamps. Starting at 150 s in a 12 fps clip used to report 1801
   frames processed for a 140-frame run, inflating the derived FPS by ~13x.

2. **Per-detection tracking IDs.** Matched raw detections must carry their
   genuinely associated tracker ID in the per-frame JSON. Previously every
   record reported ``track_id: null`` even when the tracker had identified that
   person, so the individual records disagreed with the aggregate counts.

3. **Callback ordering and cleanup.** The pre-tracker capture hook must run
   before tracker post-processing on *every* consecutive run, and must be
   removed in a ``finally`` block — including failed and cancelled runs.

Each test asserts an observed value, not a configured one.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from core import config
from inference.zone_violation.detection_capture import (
    DetectionCapture,
    FrameDetections,
    reset_tracker,
    tracker_callbacks_present,
)

pytestmark = pytest.mark.filterwarnings("ignore")

CLIP = config.ROBBERY020_CLIP
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="Robbery020 clip not available")


# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    """The real trained checkpoint, loaded once (never modified)."""
    import torch

    from inference.zone_violation.detector import get_zone_model

    m, report = get_zone_model(torch.device("cpu"))
    assert m is not None and report.verified
    return m


def _capture_hooks(m) -> int:
    """How many of our pre-tracker hooks are currently attached."""
    return sum(
        1 for c in m.callbacks.get("on_predict_postprocess_end", [])
        if getattr(c, "__self__", None) is not None
        and type(getattr(c, "__self__")).__name__ == "DetectionCapture"
    )


def _hook_index(m) -> int:
    """Position of our hook in the post-process chain, or -1 if absent."""
    for i, c in enumerate(m.callbacks.get("on_predict_postprocess_end", [])):
        if getattr(c.__self__ if hasattr(c, "__self__") else None, "__class__", None) \
                is DetectionCapture:
            return i
    return -1


def _tracker_indices(m) -> list[int]:
    """Positions of tracker callbacks in the post-process chain."""
    out = []
    for i, c in enumerate(m.callbacks.get("on_predict_postprocess_end", [])):
        target = getattr(c, "func", c)
        name = f"{getattr(target, '__module__', '')}.{getattr(target, '__qualname__', '')}"
        if "track" in name.lower() and getattr(c, "__self__", None) is None:
            out.append(i)
    return out


def _run(model, tmp_path, **kwargs):
    import torch

    from inference.zone_violation.pipeline import run_zone_detection

    run_dir = tmp_path / f"run_{kwargs.get('run_id', 'x')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_zone_detection(
        model, CLIP, torch.device("cpu"), run_dir, save_video=False, **kwargs
    )


# ---------------------------------------------------------------------------
# Fix 1 — frame accounting is relative to the start offset
# ---------------------------------------------------------------------------

def test_frames_processed_counts_only_frames_this_run(model, tmp_path):
    """A 140-frame run from 150 s must report 140, not 1801."""
    r = _run(model, tmp_path, run_id="rel", max_frames=140, start_seconds=150.0)
    assert r.frames_processed == 140, (
        f"frames_processed={r.frames_processed}; it must count frames processed "
        f"since the start offset, not the absolute source index"
    )
    assert r.frames_analysed <= r.frames_processed


def test_absolute_source_indices_are_preserved(model, tmp_path):
    """Evidence timestamps still need absolute frame numbers."""
    r = _run(model, tmp_path, run_id="abs", max_frames=60, start_seconds=150.0)
    # 150 s at 12 fps -> source frame 1801 (1-based)
    assert r.start_frame == 1801
    assert r.end_frame == 1860
    assert r.frames_processed == 60
    # and the derived source timestamps stay absolute
    summary = json.loads(
        (tmp_path / "run_abs" / "reports" / "run_summary.json").read_text()
    )
    window = summary["analysis_window"]
    assert window["first_source_frame"] == 1801
    assert window["start_time_sec"] == pytest.approx(150.0, abs=0.1)


def test_processing_fps_uses_relative_frame_count(model, tmp_path):
    """FPS derived from the absolute index was inflated by the start offset."""
    r = _run(model, tmp_path, run_id="fps", max_frames=40, start_seconds=150.0)
    expected = r.frames_processed / r.processing_seconds
    assert r.processing_fps == pytest.approx(expected, rel=1e-6)
    # a 1801-based index would imply an absurd rate for a 2-core CPU
    assert r.processing_fps < 60, (
        f"{r.processing_fps:.1f} fps at 40 frames is implausible; the absolute "
        f"index is still being used"
    )


def test_progress_reports_relative_counters(model, tmp_path):
    """Progress must run 1..N and reach exactly 1.0, not 1801..1940."""
    calls: list[tuple[float, int, int]] = []

    def cb(frac, done, total, elapsed):
        calls.append((round(frac, 6), done, total))

    _run(model, tmp_path, run_id="prog", max_frames=30, start_seconds=150.0,
         progress_cb=cb)

    assert calls, "progress_cb was never called"
    assert calls[0][1] == 1, f"first progress call reported {calls[0][1]} frames"
    assert max(c[1] for c in calls) == 30
    assert all(c[2] == 30 for c in calls), "the denominator must be the frame limit"
    assert all(c[1] <= 30 for c in calls), "progress exceeded the frame limit"
    assert calls[-1][0] == pytest.approx(1.0, abs=1e-6)
    # monotonically non-decreasing
    assert all(calls[i][1] <= calls[i + 1][1] for i in range(len(calls) - 1))


def test_progress_denominator_without_a_frame_limit(model, tmp_path):
    """With no limit, the denominator is the frames remaining from the offset."""
    from inference.zone_violation.pipeline import _progress_args

    # 3841-frame clip, start at 1801, no limit -> 2041 frames remain
    frac, done, total, _ = _progress_args(1, None, 1801, 3841, 0.5)
    assert total == 2041
    assert done == 1
    assert 0 < frac < 0.01

    # with a limit, the limit wins
    _, _, total_limited, _ = _progress_args(1, 100, 1801, 3841, 0.5)
    assert total_limited == 100


def test_run_timing_is_wall_clock_not_frame_derived(model, tmp_path):
    """processing_seconds must be real elapsed time for this run."""
    r = _run(model, tmp_path, run_id="time", max_frames=20, start_seconds=150.0)
    assert r.processing_seconds > 0
    assert r.processing_seconds < 600, "elapsed time is implausible for 20 frames"


# ---------------------------------------------------------------------------
# Fix 2 — per-detection IDs agree with aggregate counts
# ---------------------------------------------------------------------------

def test_matched_detection_receives_its_tracker_id():
    """A detection the tracker identified must carry that ID, not None."""
    cap = DetectionCapture()
    det = FrameDetections(frame_index=300, timestamp=25.0)
    det.raw = [
        {"track_id": None, "x1": 10, "y1": 10, "x2": 100, "y2": 300, "conf": 0.81},
        {"track_id": None, "x1": 300, "y1": 40, "x2": 380, "y2": 320, "conf": 0.14},
    ]
    cap.reconcile(det, [{"track_id": 7, "x1": 12, "y1": 10, "x2": 101, "y2": 299,
                         "conf": 0.81}])

    assert det.raw[0]["track_id"] == 7, "the matched detection lost its real ID"
    assert det.raw[1]["track_id"] is None, "an unmatched detection must not get an ID"
    assert det.n_tracked == 1
    assert det.n_untracked == 1


def test_no_fabricated_ids_for_untracked_detections():
    """When the tracker returns nothing, every record keeps track_id None."""
    cap = DetectionCapture()
    det = FrameDetections(frame_index=294, timestamp=24.4)
    det.raw = [{"track_id": None, "x1": 100, "y1": 80, "x2": 200, "y2": 300,
                "conf": 0.27}]
    cap.reconcile(det, [{"track_id": None, "x1": 100, "y1": 80, "x2": 200,
                         "y2": 300, "conf": 0.27}])
    assert det.raw[0]["track_id"] is None
    assert det.n_tracked == 0
    assert det.n_untracked == 1


def test_detection_metadata_agrees_with_aggregates(model, tmp_path):
    """Per-frame records must reconcile with the reported totals, frame by frame."""
    r = _run(model, tmp_path, run_id="agree", max_frames=120, start_seconds=150.0)
    summary = json.loads(
        (tmp_path / "run_agree" / "reports" / "run_summary.json").read_text()
    )
    records = summary["frame_detections"]
    assert len(records) == r.frames_analysed

    total_raw = total_tracked = total_untracked = 0
    for fr in records:
        dets = fr["detections"]
        with_id = [d for d in dets if d["track_id"] is not None]
        without_id = [d for d in dets if d["track_id"] is None]

        assert len(dets) == fr["raw_detections"], (
            f"frame {fr['frame']}: {len(dets)} detail records vs "
            f"{fr['raw_detections']} raw count"
        )
        assert len(with_id) == fr["tracked_detections"], (
            f"frame {fr['frame']}: {len(with_id)} records with an ID vs "
            f"{fr['tracked_detections']} tracked count"
        )
        assert len(without_id) == fr["untracked_detections"]
        assert fr["raw_detections"] == fr["tracked_detections"] + fr["untracked_detections"]

        # the exported id string must match the per-detection records
        listed = [int(x) for x in fr["track_ids"].split("|") if x]
        assert sorted(listed) == sorted(d["track_id"] for d in with_id)

        total_raw += len(dets)
        total_tracked += len(with_id)
        total_untracked += len(without_id)

    assert total_raw == summary["raw"]["total_detections"] == r.total_detections
    assert total_tracked == summary["tracking"]["tracked_detections"]
    assert total_untracked == summary["tracking"]["detections_without_track_id"]
    assert total_raw == total_tracked + total_untracked, (
        "detections vanished between the raw and tracked layers"
    )


def test_csv_matches_per_frame_json(model, tmp_path):
    """The CSV column sums must agree with the JSON records."""
    import csv as _csv

    _run(model, tmp_path, run_id="csv", max_frames=80, start_seconds=150.0)
    rows = list(_csv.DictReader((tmp_path / "run_csv" / "detection_metrics.csv").open()))
    summary = json.loads(
        (tmp_path / "run_csv" / "reports" / "run_summary.json").read_text()
    )
    records = summary["frame_detections"]
    assert len(rows) == len(records)
    for row, rec in zip(rows, records):
        assert int(row["frame"]) == rec["frame"]
        assert int(row["raw_detections"]) == rec["raw_detections"]
        assert int(row["tracked_detections"]) == rec["tracked_detections"]
        assert int(row["untracked_detections"]) == rec["untracked_detections"]
        assert int(row["raw_detections"]) == (
            int(row["tracked_detections"]) + int(row["untracked_detections"])
        )


# ---------------------------------------------------------------------------
# Fix 3 — callback ordering on every run, cleanup in finally
# ---------------------------------------------------------------------------

def test_capture_hook_runs_before_tracker_on_first_run(model):
    frame = np.full((240, 320, 3), 120, np.uint8)
    reset_tracker(model)
    cap = DetectionCapture()
    cap.attach(model)
    try:
        idx = _hook_index(model)
        assert idx == 0, f"capture hook is at position {idx}, not ahead of the tracker"
        model.track(frame, persist=True, imgsz=320, conf=0.25, device="cpu",
                    half=False, classes=[0], verbose=False)
        assert cap._captured_any, "the hook never ran during track()"
    finally:
        cap.detach(model)


def test_capture_hook_runs_before_tracker_on_consecutive_runs(model):
    """Regression: a plain append put the hook AFTER the tracker from run 2 on.

    Tracker callbacks persist on the model after track() returns, so the chain is
    already [.., tracker] when the next run attaches. Appending then meant the
    hook observed already-tracked results.
    """
    frame = np.full((240, 320, 3), 120, np.uint8)
    positions = []
    for run in range(4):
        reset_tracker(model)
        cap = DetectionCapture()
        cap.attach(model)
        try:
            positions.append(_hook_index(model))
            model.track(frame, persist=True, imgsz=320, conf=0.25, device="cpu",
                        half=False, classes=[0], verbose=False)
            assert cap._captured_any, f"hook did not run on run {run + 1}"
        finally:
            cap.detach(model)

    assert positions == [0, 0, 0, 0], (
        f"capture hook position per run was {positions}; it must always precede "
        f"the tracker callbacks"
    )
    # and after every run the tracker chain is back to one registration
    assert tracker_callbacks_present(model) <= 1, (
        f"{tracker_callbacks_present(model)} tracker callbacks accumulated; each "
        f"extra one re-tracks every frame and duplicates boxes"
    )


def test_hook_is_detached_after_a_successful_run(model, tmp_path):
    assert _capture_hooks(model) == 0, "a hook leaked in from an earlier test"
    _run(model, tmp_path, run_id="clean_ok", max_frames=15, start_seconds=150.0)
    assert _capture_hooks(model) == 0, "the capture hook was not removed after the run"


def test_hook_is_detached_after_a_failed_run(model, tmp_path):
    """A mid-run exception must still remove the hook (the finally block)."""
    assert _capture_hooks(model) == 0

    original = model.track
    state = {"n": 0}

    def flaky(*args, **kwargs):
        state["n"] += 1
        if state["n"] > 2:
            raise RuntimeError("simulated inference failure mid-run")
        return original(*args, **kwargs)

    model.track = flaky
    try:
        with pytest.raises(RuntimeError, match="simulated inference failure"):
            _run(model, tmp_path, run_id="clean_fail", max_frames=40,
                 start_seconds=150.0)
    finally:
        model.track = original

    assert _capture_hooks(model) == 0, (
        "the capture hook survived a failed run; the next run's raw counts would "
        "be contaminated"
    )
    # the model must still be usable afterwards
    frame = np.full((240, 320, 3), 120, np.uint8)
    assert model.predict(frame, imgsz=320, conf=0.25, device="cpu", classes=[0],
                         verbose=False)[0].boxes is not None


def test_hook_is_detached_after_a_cancelled_run(model, tmp_path):
    state = {"n": 0}

    def cancel():
        state["n"] += 1
        return state["n"] > 3

    r = _run(model, tmp_path, run_id="clean_cancel", max_frames=50,
             start_seconds=150.0, cancel_cb=cancel)
    assert r.cancelled
    assert r.frames_processed < 50
    assert _capture_hooks(model) == 0, "the capture hook survived a cancelled run"


def test_repeated_runs_keep_raw_counts_stable(model, tmp_path):
    """Two identical runs must not drift apart because of leaked state."""
    counts = []
    for i in range(2):
        r = _run(model, tmp_path, run_id=f"stable{i}", max_frames=40,
                 start_seconds=150.0)
        counts.append((r.total_detections, r.frames_processed))
    assert counts[0][1] == counts[1][1] == 40
    # identical work on identical frames should not produce wildly different counts
    assert abs(counts[0][0] - counts[1][0]) <= 2, (
        f"raw detection totals differed between identical runs: {counts}"
    )

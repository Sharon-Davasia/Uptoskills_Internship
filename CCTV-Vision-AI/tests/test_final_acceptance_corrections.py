"""Regression tests for the final acceptance-testing corrections.

Three areas were corrected. Each test below pins a defect that was reproduced on the
real Windows-tested artefacts, and each was checked to fail when the old behaviour is
reinstated.

Module A — immediate evidence capture
    The classifier raised a suspected incident on the first 40 frames of Burglary066
    while the visible footage was an empty laundromat. The trigger itself was genuine
    model output (the checkpoint saturates), but the reporting around it was wrong:
    the trigger frame was attributed one frame late, the primary thumbnail was the
    earliest pre-roll frame, a user frame limit was reported as "the video ended",
    frame 1 was timestamped 0.033 s, the CSV erased every phase, and the overlay
    asserted "THEFT".

Module D — zone violation detection
    The alert timeline mixed person counts with alert confidences on one axis capped
    at 1.05, and it spanned the whole source clip rather than the analysed range.
    Zero alerts could not be explained: the pairwise rules structurally need two
    identities in one frame.

Module B — interaction duration analysis
    Six cards reported NaN supervised metrics. Descriptive statistics computed from
    the archived CSVs replace them, and the NaN metrics move into an expander. A
    366-byte JSON was displayed as "0 KB".
"""
from __future__ import annotations

import csv
import json
import types
from pathlib import Path

import numpy as np
import pytest

from core import config
from core.historical import (
    interaction_case_metrics,
    load_interaction_cases,
    nan_only,
)
from core.paths import human_size

pytestmark = pytest.mark.filterwarnings("ignore")

BURGLARY = config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def evidence_model():
    import torch

    from inference.evidence_capture.loader import get_evidence_model

    model, report = get_evidence_model(torch.device("cpu"))
    assert model is not None and report.verified
    return model


@pytest.fixture(scope="module")
def calibration():
    from inference.evidence_capture.calibration import get_calibration_status

    return get_calibration_status()


def _capture(model, calibration, tmp_path, **kwargs):
    import torch

    from inference.evidence_capture.evidence_generator import run_evidence_capture

    video = kwargs.pop("video", BURGLARY)
    run_dir = tmp_path / f"run_{kwargs.pop('run_id', 'x')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_evidence_capture(
        model, video, torch.device("cpu"), 2, calibration, run_dir,
        kwargs.pop("run_id", "x"), **kwargs
    )


# ---------------------------------------------------------------------------
# Module A — trigger frame accounting
# ---------------------------------------------------------------------------

def test_trigger_frame_is_labelled_and_recorded(evidence_model, calibration, tmp_path):
    """The frame that fired the alert must be identified, not inferred from position."""
    res = _capture(evidence_model, calibration, tmp_path, run_id="trig", max_frames=40)
    assert res.incidents, "expected at least one episode on this saturating clip"
    for inc in res.incidents:
        assert inc.trigger_frame > 0
        assert inc.start_frame <= inc.trigger_frame <= inc.end_frame
        # The trigger must be the frame whose score satisfied threshold + margin.
        payload = json.loads(Path(inc.json_path).read_text())
        assert payload["trigger_frame"] == inc.trigger_frame
        assert payload["trigger_score"] >= res.threshold + res.margin - 1e-9


def test_primary_key_frame_is_the_trigger_not_the_buffer_start(
        evidence_model, calibration, tmp_path):
    """Regression: the primary thumbnail used to be the earliest pre-roll frame."""
    res = _capture(evidence_model, calibration, tmp_path, run_id="thumb", max_frames=40)
    inc = res.incidents[0]
    assert inc.trigger_frame_image, "no trigger thumbnail recorded"
    name = Path(inc.trigger_frame_image).name
    assert f"{inc.trigger_frame:06d}" in name, (
        f"primary evidence image {name} is not the trigger frame {inc.trigger_frame}"
    )
    assert Path(inc.trigger_frame_image).exists()
    # it is also the first key frame, so the UI shows it before any context
    assert Path(inc.key_frames[0]).name == name


def test_pre_roll_frames_are_labelled_and_counted(evidence_model, calibration, tmp_path):
    res = _capture(evidence_model, calibration, tmp_path, run_id="pre", max_frames=40)
    inc = res.incidents[0]
    assert inc.pre_roll_frames > 0, "a buffered episode must have pre-roll context"
    payload = json.loads(Path(inc.json_path).read_text())
    phases = [f["phase"] for f in payload["frame_scores"]]
    assert phases.count("PRE-ROLL") == inc.pre_roll_frames
    assert "START" in phases
    # pre-roll precedes the trigger
    pre_idx = [f["frame_index"] for f in payload["frame_scores"]
               if f["phase"] == "PRE-ROLL"]
    assert max(pre_idx) < inc.trigger_frame


def test_frame_limit_is_not_reported_as_end_of_video(
        evidence_model, calibration, tmp_path):
    """Regression: 40 frames of a 1940-frame clip was flagged as the video ending."""
    res = _capture(evidence_model, calibration, tmp_path, run_id="limit", max_frames=40)
    assert res.stop_reason == "frame_limit"
    assert res.frame_limit_applied == 40
    assert res.frames_processed == 40, "the limit is absolute, not offset"
    assert res.total_frames > 40
    for inc in res.incidents:
        assert inc.truncation_reason == "frame_limit"
        payload = json.loads(Path(inc.json_path).read_text())
        assert payload["truncated_by_frame_limit"] is True
        assert payload["truncated_at_video_end"] is False
        assert payload["truncation_reason"] == "frame_limit"
    # the note must say so in words too
    assert any("not the end of" in n.lower() or "NOT the end" in n for n in res.notes)


def test_source_timestamp_origin_puts_frame_one_at_zero(
        evidence_model, calibration, tmp_path):
    """Regression: 1-based frame 1 was timestamped 0.0333 s on a 30 fps clip."""
    res = _capture(evidence_model, calibration, tmp_path, run_id="ts", max_frames=20)
    fps = res.source_fps
    assert fps > 0
    first = res.processed_frames[0]
    assert first["frame_index"] == 1
    assert first["source_time_sec"] == pytest.approx(0.0, abs=1e-6)

    for row in res.processed_frames:
        expected = (row["frame_index"] - 1) / fps
        assert row["source_time_sec"] == pytest.approx(expected, abs=1e-3)

    inc = res.incidents[0]
    payload = json.loads(Path(inc.json_path).read_text())
    for row in payload["frame_scores"]:
        expected = (row["frame_index"] - 1) / fps
        assert row["source_time_sec"] == pytest.approx(expected, abs=1e-3)


def test_csv_preserves_phase_instead_of_flattening_to_event(
        evidence_model, calibration, tmp_path):
    """Regression: every CSV row carried phase='event', erasing the distinction."""
    res = _capture(evidence_model, calibration, tmp_path, run_id="phase", max_frames=40)
    inc = res.incidents[0]
    rows = list(csv.DictReader(open(inc.csv_path)))
    phases = {r["phase"] for r in rows}
    assert "event" not in phases
    assert "PRE-ROLL" in phases and "START" in phases
    triggers = [r for r in rows if r["is_trigger"] == "1"]
    assert len(triggers) == 1
    assert int(triggers[0]["frame_index"]) == inc.trigger_frame


def test_overlay_uses_suspected_wording_not_theft(evidence_model, calibration, tmp_path):
    """The original drew `[START] THEFT`; a classifier cannot assert a crime."""
    from inference.evidence_capture.evidence_generator import (
        NORMAL_LABEL, SUSPECT_LABEL, annotate_frame,
    )

    frame = np.full((480, 640, 3), 100, np.uint8)
    assert SUSPECT_LABEL != "theft" and "theft" not in SUSPECT_LABEL
    assert "theft" not in NORMAL_LABEL
    out = annotate_frame(frame, SUSPECT_LABEL, 0.99, "TRIGGER", 6,
                         "00:00:00.167", 0.50)
    assert out.shape == frame.shape
    # The rendered text must not assert a theft. The constants are what the overlay
    # prints, so their wording is the check.
    src = Path("inference/evidence_capture/evidence_generator.py").read_text()
    assert 'SUSPECT_LABEL = "suspected_incident"' in src
    assert '"[{phase}] {label.upper()}' not in src, (
        "the overlay reverted to uppercasing the raw label"
    )
    assert "SUSPECTED INCIDENT" in src, "the overlay no longer states suspected wording"


def test_saturation_is_disclosed_when_scores_barely_move(
        evidence_model, calibration, tmp_path):
    """An almost-constant score must be surfaced, not silently trusted."""
    res = _capture(evidence_model, calibration, tmp_path, run_id="sat", max_frames=40)
    stats = res.score_stats
    assert stats["n_frames"] == res.frames_processed
    assert 0.0 <= stats["fraction_at_or_above_threshold"] <= 1.0
    if stats["std"] < 0.02:
        assert stats["saturation_warning"] is True
        assert any("SATURATION" in n for n in res.notes), (
            "a saturated score must produce an explicit note"
        )
    # the range must describe the frames actually analysed
    scores = [p["score"] for p in res.processed_frames]
    assert stats["min"] == pytest.approx(min(scores), abs=1e-4)
    assert stats["max"] == pytest.approx(max(scores), abs=1e-4)


def test_summary_states_the_analysed_window_and_stop_reason(
        evidence_model, calibration, tmp_path):
    _capture(evidence_model, calibration, tmp_path, run_id="win", max_frames=40)
    d = json.loads((tmp_path / "run_win" / "reports" / "run_summary.json").read_text())
    assert d["stop_reason"] == "frame_limit"
    assert d["analysis_window"]["first_source_frame"] == 1
    assert d["analysis_window"]["last_source_frame"] == 40
    assert d["analysis_window"]["covers_whole_video"] is False
    assert "suspected" in d["interpretation"].lower()


# ---------------------------------------------------------------------------
# Module D — zone violation chart and rule explanation
# ---------------------------------------------------------------------------

def _zone_result(alerts=(), simultaneous_ids=0, n_frames=140, start=150.0):
    records = []
    for i in range(n_frames):
        ids = [{"track_id": k + 1} for k in range(simultaneous_ids)]
        records.append({
            "frame": i + 1,
            "timestamp_sec": start + i / 12.0,
            "raw_detections": simultaneous_ids,
            "tracked_detections": simultaneous_ids,
            "untracked_detections": 0,
            "max_confidence": 0.4,
            "mean_confidence": 0.35,
            "track_ids": "|".join(str(d["track_id"]) for d in ids),
            "detections": ids,
        })
    return types.SimpleNamespace(
        alerts=list(alerts), grouped_incidents=[], total_detections=n_frames * simultaneous_ids,
        tracked_detections=n_frames * simultaneous_ids, untracked_detections=0,
        unique_track_ids=list(range(1, simultaneous_ids + 1)), frame_records=records,
        frames_analysed=n_frames,
        analysis_window={"start_time_sec": start,
                         "end_time_sec": start + (n_frames - 1) / 12.0},
    )


def test_timeline_x_axis_is_the_analysed_range_not_the_whole_video():
    import modules.zone_violation as zv

    res = _zone_result(simultaneous_ids=1)
    fig = zv._alert_timeline(res)
    lo, hi = fig.layout.xaxis.range
    first = res.frame_records[0]["timestamp_sec"]
    last = res.frame_records[-1]["timestamp_sec"]
    assert lo <= first and hi >= last, "the analysed window is clipped out of the axis"
    assert lo > 140, f"axis starts at {lo}, outside the analysed range (~150 s)"
    # and it must not extend to the end of a 320 s source clip
    assert hi < 200, f"axis runs to {hi}, far past the analysed range"


def test_person_count_axis_has_no_fixed_1_05_ceiling():
    """Regression: range=[0, 1.05] flattened every count to a spike of height 1."""
    import modules.zone_violation as zv

    res = _zone_result(simultaneous_ids=4)
    fig = zv._alert_timeline(res)
    lo, hi = fig.layout.yaxis.range
    assert lo == 0
    assert hi > 4, f"axis ceiling {hi} cannot show 4 simultaneous persons"
    assert hi != pytest.approx(1.05), "the hard-coded 1.05 ceiling is still present"
    # sensible headroom, not an arbitrary large number
    assert hi <= 6


def test_counts_and_confidences_are_not_on_the_same_axis():
    """Person counts and alert confidence are different quantities."""
    import modules.zone_violation as zv

    alerts = [{"timestamp": 152.0, "confidence": 0.8, "trigger": "bike",
               "victim_id": 1, "suspect_id": 2, "distance_px": 40}]
    res = _zone_result(alerts=alerts, simultaneous_ids=2)

    timeline = zv._alert_timeline(res)
    names = " ".join(t.name or "" for t in timeline.data)
    assert "confidence" not in names.lower(), (
        "alert confidence is still plotted on the person-count axis"
    )
    for t in timeline.data:
        assert all(float(y) <= max(2, 3) for y in t.y if y is not None)

    conf = zv._confidence_chart(res)
    assert conf.data, "the confidence chart has no trace for an existing alert"
    assert "%" in conf.layout.yaxis.title.text
    # expressed as a percentage, not a 0-1 person count
    assert list(conf.data[0].y) == [pytest.approx(80.0)]


def test_rule_conditions_distinguish_detector_tracker_and_rule():
    """Zero alerts has three different causes; the page must name the real one."""
    import modules.zone_violation as zv

    none = _zone_result(simultaneous_ids=0)
    none.total_detections = 0
    none.tracked_detections = 0
    rows = {r["stage"]: r for r in zv.rule_conditions(none)}
    assert rows["Detector"]["ok"] is False
    assert "no persons" in rows["Detector"]["result"].lower()

    untracked = _zone_result(simultaneous_ids=0)
    untracked.total_detections = 78
    untracked.tracked_detections = 0
    untracked.untracked_detections = 78
    rows = {r["stage"]: r for r in zv.rule_conditions(untracked)}
    assert rows["Detector"]["ok"] is True
    assert rows["Tracker"]["ok"] is False

    # the real Windows case: detections and IDs existed, but never two at once
    real = _zone_result(simultaneous_ids=1)
    real.total_detections = 78
    real.tracked_detections = 44
    real.untracked_detections = 34
    real.unique_track_ids = [1, 2, 5]
    rows = {r["stage"]: r for r in zv.rule_conditions(real)}
    assert rows["Detector"]["ok"] is True
    assert rows["Tracker"]["ok"] is True
    assert rows["Rule precondition"]["ok"] is False
    assert "never two identified" in rows["Rule precondition"]["result"]
    assert rows["Interaction rules"]["ok"] is False


def test_rule_conditions_report_two_identities_correctly():
    import modules.zone_violation as zv

    res = _zone_result(simultaneous_ids=2)
    rows = {r["stage"]: r for r in zv.rule_conditions(res)}
    assert rows["Rule precondition"]["ok"] is True
    assert "two identified persons" in rows["Rule precondition"]["result"]
    assert "max simultaneous tracked IDs = 2" in rows["Rule precondition"]["detail"]


# ---------------------------------------------------------------------------
# alert engine — deterministic rule-level validation
# ---------------------------------------------------------------------------

def test_alert_engine_fires_on_bike_snatch_motion():
    """A rule that can never fire would make every zero-alert result meaningless."""
    from inference.zone_violation.alert_manager import TemporalZoneViolationDetector

    det = TemporalZoneViolationDetector(window=config.ZONE_TEMPORAL_WINDOW)
    a, b = [100, 120, 160, 320], [420, 120, 480, 320]
    fired = []
    for _ in range(26):
        a[0] += 24; a[2] += 24
        b[0] -= 24; b[2] -= 24
        fired.extend(det.detect([(1, *a), (2, *b)]))
    assert fired, "bike rule did not fire on a fast close approach"
    assert any(v["trigger"] == "bike" for v in fired)
    ev = fired[0]["trigger_evidence"]
    assert ev["max_speed_px"] > 7
    assert ev["approach_px"] > 1.5


def test_alert_engine_fires_on_grab_and_run_motion():
    from inference.zone_violation.alert_manager import TemporalZoneViolationDetector

    det = TemporalZoneViolationDetector(window=config.ZONE_TEMPORAL_WINDOW)
    # start inside the zone (centres 40 px apart, zone radius 45), then flee fast
    a, b = [100, 100, 160, 300], [140, 100, 200, 300]
    fired = []
    for i in range(40):
        if i >= 6:
            a[0] -= 20; a[2] -= 20
            b[0] += 20; b[2] += 20
        fired.extend(det.detect([(1, *a), (2, *b)]))
    assert fired, "grab_run rule did not fire on a fast exit from the zone"
    assert fired[0]["trigger"] == "grab_run"
    assert 2 <= fired[0]["trigger_evidence"]["window_hits"] <= 12


def test_alert_engine_stays_silent_on_controls():
    """Never manufacture alerts. Still people, distant people, one person."""
    from inference.zone_violation.alert_manager import TemporalZoneViolationDetector

    det = TemporalZoneViolationDetector(window=config.ZONE_TEMPORAL_WINDOW)
    for _ in range(30):
        assert not det.detect([(1, 10, 100, 60, 300), (2, 560, 100, 620, 300)]), \
            "two stationary distant people must not raise an alert"

    single = TemporalZoneViolationDetector(window=config.ZONE_TEMPORAL_WINDOW)
    a = [100, 120, 160, 320]
    for _ in range(30):
        a[0] += 12; a[2] += 12
        assert not single.detect([(1, *a)]), \
            "a single person cannot form a pair and must not alert"


def test_grab_run_respects_its_brief_contact_window():
    """The rule requires a brief contact; a long loiter must not alert."""
    from inference.zone_violation.alert_manager import TemporalZoneViolationDetector

    def run(contact_frames):
        det = TemporalZoneViolationDetector(window=config.ZONE_TEMPORAL_WINDOW)
        a, b = [100, 100, 160, 300], [140, 100, 200, 300]
        hits = []
        for i in range(40):
            if i >= contact_frames:
                a[0] -= 20; a[2] -= 20
                b[0] += 20; b[2] += 20
            hits.extend(det.detect([(1, *a), (2, *b)]))
        return [h for h in hits if h["trigger"] == "grab_run"]

    assert run(6), "a 6-frame contact followed by flight should alert"
    assert not run(20), (
        "a 20-frame contact exceeds the rule's 2-12 window-hit bound and must not alert"
    )


# ---------------------------------------------------------------------------
# Module B — descriptive metrics and file-size formatting
# ---------------------------------------------------------------------------

def test_interaction_descriptive_metrics_are_real_numbers():
    cases = load_interaction_cases()
    assert set(cases) == {"SN_64", "Burglary066", "NS_26"}
    for key, case in cases.items():
        m = interaction_case_metrics(case)
        assert m["events"] == len(case.events)
        assert m["frame_records"] == len(case.frames)
        if case.events:
            durs = [float(e["duration_sec"]) for e in case.events]
            assert m["mean_duration_sec"] == pytest.approx(sum(durs) / len(durs), rel=1e-6)
            assert m["longest_duration_sec"] == pytest.approx(max(durs), rel=1e-6)
            scores = [float(e["max_suspicion_score"]) for e in case.events]
            assert m["high_suspicion_events"] == sum(
                1 for s in scores if s >= m["high_suspicion_threshold"]
            )


def test_interaction_metrics_do_not_invent_supervised_scores():
    """No ground truth anywhere, so no precision/recall/F1 may be produced."""
    for key, case in load_interaction_cases().items():
        m = interaction_case_metrics(case)
        assert m["ground_truth_available"] is False
        assert m["supervised_metrics_available"] is False
        for metric in ("precision", "recall", "f1", "event_accuracy", "duration_mae_sec"):
            assert metric not in m, f"{metric} must never be computed without ground truth"
        if case.metrics:
            assert all(nan_only(case.metrics.get(k)) for k in
                       ("precision", "recall", "f1", "event_accuracy", "duration_mae_sec"))


def test_small_files_never_display_as_zero_kb():
    """Regression: a 366-byte JSON rendered as '0 KB' via '{:.0f}'.format(366/1024)."""
    assert human_size(366) == "366 B"
    assert human_size(127) == "127 B"
    assert human_size(2520) == "2.5 KB"
    for size in (1, 12, 127, 366, 512, 1023):
        text = human_size(size)
        assert not text.startswith("0 KB"), f"{size} bytes rendered as {text!r}"
        assert "0 KB" not in text

    # no page may format a size with "{:.0f}" over a /1024 division
    for mod in ("modules/interaction_analysis.py", "modules/evidence_capture.py",
                "modules/zone_violation.py", "core/ui.py"):
        src = Path(mod).read_text()
        assert "/ 1024:.0f}" not in src, f"{mod} still truncates a KB size to 0"


def test_interaction_page_renders_descriptive_metrics():
    """The six cards must be populated, and the NaNs must live in an expander."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.APP_ROOT / "app.py"), default_timeout=600)
    at.session_state["page"] = "Interaction Duration Analysis"
    at.session_state["nav_radio"] = "Interaction Duration Analysis"
    at.run()
    assert not at.exception
    md = " ".join(str(m.value) for m in at.markdown).lower()
    assert "measured from the archived reports" in md
    assert "ground truth" in md
    assert "0 kb" not in md
    labels = [e.label for e in at.expander]
    assert any("evaluation details" in str(lb).lower() for lb in labels), (
        "the unavailable supervised metrics are not in a labelled expander"
    )


def test_evidence_page_renders_after_the_changes():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.APP_ROOT / "app.py"), default_timeout=600)
    at.session_state["page"] = "Immediate Evidence Capture"
    at.session_state["nav_radio"] = "Immediate Evidence Capture"
    at.run()
    assert not at.exception
    assert not [e.value for e in at.error]

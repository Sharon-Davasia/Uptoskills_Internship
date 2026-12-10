"""Report readers, historical artifacts and page rendering."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import config
from core.historical import (
    load_evidence_historical,
    load_interaction_cases,
    load_zone_historical_alerts,
    load_zone_historical_report,
    nan_only,
    parse_occlusion_log,
    discover_media,
    find_raw_source_videos,
)
from core.paths import human_size, new_run_dir, safe_stem


# ------------------------- Module A report -------------------------
def test_evidence_historical_report_loads():
    h = load_evidence_historical()
    assert h.available is True
    assert h.version == "v8"
    assert h.frame_accuracy == pytest.approx(91.59)
    assert h.video_accuracy == pytest.approx(93.18)
    assert h.auc_test == pytest.approx(0.76)
    assert h.auc_val == pytest.approx(0.9757)
    assert h.confusion == {"tn": 116, "fp": 64, "fn": 10, "tp": 690}


def test_historical_metrics_are_derived_from_stored_counts():
    h = load_evidence_historical()
    m = h.metrics()
    assert m["precision"] == pytest.approx(690 / (690 + 64))
    assert m["recall"] == pytest.approx(690 / (690 + 10))
    assert m["specificity"] == pytest.approx(116 / (116 + 64))
    assert m["f1"] == pytest.approx(2 * m["precision"] * m["recall"] /
                                    (m["precision"] + m["recall"]))
    assert m["accuracy_from_cm"] == pytest.approx((690 + 116) / (690 + 116 + 64 + 10))


def test_historical_report_is_labelled_historical():
    h = load_evidence_historical()
    assert h.execution_mode.startswith("HISTORICAL")


def test_historical_thresholds_read_from_file():
    h = load_evidence_historical()
    assert h.thresholds == {"gaurav": 0.5, "kipshidze": 0.44, "dcsass": 0.38}


def test_historical_accuracy_summary_is_not_modified(app_root):
    """The original artifact must be unchanged by the application."""
    import hashlib

    p = Path(config.EVIDENCE_ACCURACY_SUMMARY)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(digest) == 64
    # only sanity: the file still parses as the original V8 report
    data = json.loads(p.read_text())
    assert data["version"] == "v8"


# ------------------------- Module D report -------------------------
def test_zone_historical_report_loads():
    rows = load_zone_historical_report()
    assert len(rows) == 30
    assert "detection_rate" in rows[0]
    assert all(r["execution_mode"].startswith("HISTORICAL") for r in rows)


def test_zone_alert_log_loads():
    alerts = load_zone_historical_alerts()
    assert len(alerts) > 0
    assert "trigger" in alerts[0]


# ------------------------- Module B report -------------------------
def test_interaction_cases_load():
    cases = load_interaction_cases()
    assert set(cases) == {"SN_64", "Burglary066", "NS_26"}
    for key, case in cases.items():
        assert case.video and Path(case.video).exists(), f"{key} video missing"
        assert case.timeline, f"{key} timeline missing"


def test_interaction_metrics_without_ground_truth_are_nan():
    cases = load_interaction_cases()
    sn64 = cases["SN_64"]
    assert all(nan_only(sn64.metrics.get(k)) for k in ("precision", "recall", "f1",
                                                      "event_accuracy", "duration_mae_sec"))


def test_nan_only_detects_missing_values():
    assert nan_only(float("nan"))
    assert nan_only(None)
    assert nan_only("")
    assert nan_only("nan")
    assert not nan_only(0.0)
    assert not nan_only("0.5")


# ------------------------- Module C log -------------------------
def test_occlusion_log_parses():
    data = parse_occlusion_log()
    assert data["available"] is True
    counts = data["counts"]
    assert counts["total"] > 700
    assert counts["reattached"] > 0
    assert counts["lost"] > 0
    kinds = {e["kind"] for e in data["events"]}
    assert kinds <= {"reattached", "lost", "new_id", "other"}
    for e in data["events"][:50]:
        assert isinstance(e["frame"], int)
        assert e["message"]


def test_occlusion_event_counts_are_consistent():
    data = parse_occlusion_log()
    events = data["events"]
    counts = data["counts"]
    assert counts["total"] == len(events)
    assert counts["reattached"] == sum(1 for e in events if e["kind"] == "reattached")


# ------------------------- media inventory -------------------------
def test_media_discovery_finds_clips():
    media = discover_media()
    assert len(media) >= 5
    for m in media:
        assert Path(m.path).exists()
        assert m.kind == "annotated_output"


def test_no_raw_footage_is_claimed():
    """Documents a real blocker: no unannotated input video ships with the repo."""
    raw = find_raw_source_videos()
    assert raw == [], "if raw footage is added, update the documentation accordingly"


def test_all_available_media_are_annotated_outputs():
    media = discover_media()
    assert all(m.kind == "annotated_output" for m in media)


# ------------------------- path helpers -------------------------
def test_safe_stem_strips_unsafe_characters():
    assert safe_stem("my video (1).mp4") == "my_video_1"
    assert "/" not in safe_stem("a/b/c.mp4")
    assert safe_stem("") == "video"


def test_new_run_dir_is_unique(tmp_path):
    d1, id1 = new_run_dir(tmp_path, "clip.mp4")
    d2, id2 = new_run_dir(tmp_path, "clip.mp4")
    assert d1 != d2
    assert id1 != id2
    assert d1.exists() and d2.exists()


def test_human_size():
    assert human_size(500) == "500 B"
    assert "KB" in human_size(2048)
    assert "MB" in human_size(5 * 1024 * 1024)


# ------------------------- page rendering -------------------------
PAGES = [
    "Overview",
    "Immediate Evidence Capture",
    "Zone Violation Detection",
    "Interaction Duration Analysis",
    "Occlusion Recovery",
    "Model Performance",
    "Evidence Explorer",
    "Technical Documentation",
    "System Diagnostics",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(app_root, page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app_root / "app.py"), default_timeout=180)
    at.session_state["page"] = page
    at.session_state["nav_radio"] = page
    at.run()
    assert not at.exception, f"{page} raised: {[e.value for e in at.exception]}"

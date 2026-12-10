"""Video I/O, encoding, evidence generation and tracking reset behaviour."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core import config
from core.video_utils import (
    VideoWriterH264,
    find_ffmpeg,
    probe_video,
    write_contact_sheet,
)


# ------------------------- probing -------------------------
def test_probe_real_video(sample_video):
    meta = probe_video(sample_video)
    assert meta.ok, meta.error
    assert meta.width > 0 and meta.height > 0
    assert meta.fps > 0
    assert meta.frame_count > 0
    assert meta.duration_sec > 0


def test_probe_missing_file():
    meta = probe_video("/nonexistent/video.mp4")
    assert not meta.ok
    assert "does not exist" in meta.error.lower()


def test_probe_empty_file(tmp_path):
    p = tmp_path / "empty.mp4"
    p.write_bytes(b"")
    meta = probe_video(p)
    assert not meta.ok
    assert "empty" in meta.error.lower()


def test_probe_corrupt_file(tmp_path):
    p = tmp_path / "corrupt.mp4"
    p.write_bytes(b"\x00\x01\x02 not a real video" * 100)
    meta = probe_video(p)
    assert not meta.ok
    assert meta.error


# ------------------------- writing -------------------------
def test_writer_produces_playable_video(tmp_path):
    out = tmp_path / "write_test.mp4"
    info_holder = {}
    w = VideoWriterH264(out, fps=12, size=(320, 240))
    for i in range(24):
        frame = np.full((240, 320, 3), i * 8, dtype=np.uint8)
        w.write(frame)
    info = w.close()

    assert Path(info["path"]).exists()
    assert Path(info["path"]).stat().st_size > 0
    meta = probe_video(info["path"])
    assert meta.ok
    assert meta.frame_count == 24
    assert abs(meta.fps - 12) < 0.5
    info_holder["info"] = info


def test_writer_reports_encoder_honestly(tmp_path):
    w = VideoWriterH264(tmp_path / "enc.mp4", fps=10, size=(200, 200))
    w.write(np.zeros((200, 200, 3), dtype=np.uint8))
    info = w.close()
    if find_ffmpeg():
        assert "libx264" in info["encoder"]
        assert info["browser_compatible"] is True
    else:
        assert "mp4v" in info["encoder"]
        assert info["browser_compatible"] is False


def test_contact_sheet(tmp_path):
    frames = [np.full((120, 160, 3), i * 40, dtype=np.uint8) for i in range(5)]
    path = write_contact_sheet(frames, tmp_path / "sheet.jpg", cols=3)
    assert path is not None and path.exists()


def test_ffmpeg_detection_is_boolean():
    assert isinstance(find_ffmpeg() is not None, bool)


# ------------------------- evidence generation -------------------------
def _run_capture(model, video, calibration, tmp_path, **kw):
    from inference.evidence_capture.evidence_generator import run_evidence_capture

    run_dir = tmp_path / "run"
    return run_evidence_capture(
        model, video, "cpu", 0, calibration, run_dir, "test_run", **kw
    )


def test_evidence_capture_writes_valid_outputs(evidence_model, sample_video,
                                               calibration, tmp_path):
    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=40)

    assert res.frames_processed == 40
    assert res.processing_seconds > 0
    run_dir = config.resolve_portable(res.output_dir) or Path(res.output_dir)

    assert (run_dir / "reports" / "frame_scores.csv").exists()
    assert (run_dir / "reports" / "run_summary.json").exists()

    summary = json.loads((run_dir / "reports" / "run_summary.json").read_text())
    assert summary["execution_mode"].startswith("LIVE")
    assert summary["frames_processed"] == 40

    # every processed frame appears exactly once, in order
    idxs = [f["frame_index"] for f in res.processed_frames]
    assert idxs == sorted(idxs)
    assert len(idxs) == len(set(idxs))
    assert idxs[0] == 1


def test_evidence_frame_indices_are_unique_and_monotonic(evidence_model, sample_video,
                                                        calibration, tmp_path):
    """Regression test for the duplicate frame_index bug in the original output."""
    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=70)

    for inc in res.incidents:
        payload = json.loads(Path(inc.json_path).read_text())
        idxs = [f["frame_index"] for f in payload["frame_scores"]]
        assert len(idxs) == len(set(idxs)), f"duplicate frame indices in incident {inc.incident_number}"
        assert idxs == sorted(idxs), "frame scores must stay in capture order"
        assert payload["total_frames_captured"] == len(idxs)


def test_evidence_timestamps_use_source_video_time(evidence_model, sample_video,
                                                   calibration, tmp_path):
    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=60)
    fps = res.source_fps
    for inc in res.incidents:
        payload = json.loads(Path(inc.json_path).read_text())
        for row in payload["frame_scores"]:
            # Frame 1 is at t=0.0. The original used frame_index / fps, which put
            # any 1-based frame one frame late, so a player seek to the reported
            # time showed the *next* frame.
            expected = (row["frame_index"] - 1) / fps
            assert row["source_time_sec"] == pytest.approx(expected, abs=1e-2)
        first = payload["frame_scores"][0]
        assert first["frame_index"] == 1
        assert first["source_time_sec"] == pytest.approx(0.0, abs=1e-6)


def test_evidence_clip_playback_speed_matches_source(evidence_model, sample_video,
                                                     calibration, tmp_path):
    """The original wrote clips at a fixed 12 fps; this build must use source fps."""
    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=80)
    for inc in res.incidents:
        meta = probe_video(inc.clip)
        assert meta.ok
        assert abs(meta.fps - res.source_fps) < 0.6, (
            f"clip fps {meta.fps} should match source fps {res.source_fps}"
        )


def test_evidence_csv_structure(evidence_model, sample_video, calibration, tmp_path):
    import csv

    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=80)
    for inc in res.incidents:
        with open(inc.csv_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert rows
        assert list(rows[0].keys()) == [
            "row", "frame_index", "source_time_sec", "score", "label",
            "phase", "is_key_frame", "is_trigger",
        ]
        key_rows = [r for r in rows if r["is_key_frame"] == "1"]
        assert 1 <= len(key_rows) <= 5
        assert len({r["frame_index"] for r in rows}) == len(rows)
        # The phase column must survive into the CSV; the original wrote "event"
        # on every row and destroyed the pre-roll/during/post distinction.
        assert {r["phase"] for r in rows} - {"event"}
        # Exactly one trigger row, and it must be the recorded trigger frame.
        trig = [r for r in rows if r["is_trigger"] == "1"]
        assert len(trig) == 1
        assert int(trig[0]["frame_index"]) == inc.trigger_frame


def test_evidence_key_frames_exist_on_disk(evidence_model, sample_video,
                                           calibration, tmp_path):
    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=80)
    for inc in res.incidents:
        assert inc.key_frames
        for p in inc.key_frames:
            assert Path(p).exists()
            assert Path(p).stat().st_size > 500


def test_no_incident_when_frame_limit_below_trigger(evidence_model, sample_video,
                                                    calibration, tmp_path):
    """A short run must not fabricate an incident."""
    model, _ = evidence_model
    res = _run_capture(model, sample_video, calibration, tmp_path, max_frames=1)
    assert res.frames_processed == 1
    assert res.alert_count == 0
    assert res.incidents == []


# ------------------------- zone pipeline -------------------------
def test_zone_pipeline_runs_and_exports(zone_model, sample_video, tmp_path):
    from inference.zone_violation.pipeline import run_zone_detection

    model, report = zone_model
    res = run_zone_detection(
        model, sample_video, "cpu", tmp_path / "zone_run", "zone_test",
        max_frames=12, frame_stride=2, max_proc_width=640,
        model_info=report.to_dict(),
    )
    assert res.frames_processed == 12
    # stride 2 over frames 1..12 analyses the even frames, plus frame 1, which is
    # always processed so the annotated output has a first frame to hold.
    assert res.frames_analysed == 7
    assert res.frame_stride == 2
    run_dir = config.resolve_portable(res.run_dir) or Path(res.run_dir)
    assert (run_dir / "alerts.csv").exists()
    assert (run_dir / "grouped_incidents.csv").exists()
    assert (run_dir / "reports" / "run_summary.json").exists()

    summary = json.loads((run_dir / "reports" / "run_summary.json").read_text())
    assert summary["execution_mode"].startswith("LIVE")
    assert summary["frames_analysed_by_network"] == 7
    assert "disclaimer" in summary


def test_zone_state_resets_between_runs(zone_model, sample_video, tmp_path):
    """Two consecutive runs must not share tracker/alert state."""
    from inference.zone_violation.pipeline import run_zone_detection

    model, report = zone_model
    r1 = run_zone_detection(model, sample_video, "cpu", tmp_path / "r1", "r1",
                            max_frames=8, model_info=report.to_dict())
    r2 = run_zone_detection(model, sample_video, "cpu", tmp_path / "r2", "r2",
                            max_frames=8, model_info=report.to_dict())

    assert r1.run_id != r2.run_id
    assert r1.unique_track_ids == r2.unique_track_ids, (
        "identical input over identical frame ranges should yield identical IDs "
        "if state is properly reset"
    )
    assert len(r1.alerts) == len(r2.alerts)


def test_zone_output_video_is_decodable(zone_model, sample_video, tmp_path):
    from inference.zone_violation.pipeline import run_zone_detection

    model, report = zone_model
    res = run_zone_detection(model, sample_video, "cpu", tmp_path / "zv", "zv",
                             max_frames=10, max_proc_width=640,
                             model_info=report.to_dict())
    assert res.output_video
    meta = probe_video(res.output_video)
    assert meta.ok
    assert meta.frame_count >= 10

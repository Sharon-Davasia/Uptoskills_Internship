#!/usr/bin/env python3
"""
End-to-end smoke test outside Streamlit.

Runs real inference through both live pipelines on a repository video, then verifies
that every expected artefact was written and is internally consistent. Prints actual
numbers — nothing is assumed.

    python scripts/smoke_test.py                 # default: 40 frames per module
    python scripts/smoke_test.py --frames 120    # longer run
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from core import config  # noqa: E402

PASS, FAIL = "  [PASS]", "  [FAIL]"
problems: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> bool:
    print(f"{PASS if condition else FAIL} {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        problems.append(label)
    return condition


def pick_sample() -> Path:
    for p in (
        config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4",
        config.TASK1_DIR / "FULL_FILES/Robbery020_-20260428T165355Z-3-001/Robbery020_/Robbery020_incident_clip.mp4",
        config.TASK3_VIDEO,
    ):
        if Path(p).exists():
            return Path(p)
    print("No repository video found.")
    sys.exit(2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=40,
                    help="frames to process per module (default 40)")
    ap.add_argument("--video", type=str, default=None)
    args = ap.parse_args()

    video = Path(args.video) if args.video else pick_sample()
    print("\n" + "=" * 74)
    print("  CCTV Vision AI — end-to-end smoke test")
    print("=" * 74)
    print(f"  video  : {config.rel(video)}")
    print(f"  frames : {args.frames}")
    print(f"  python : {sys.version.split()[0]}")

    from core.device_manager import get_device_info, set_torch_threads

    device = get_device_info().device
    set_torch_threads()
    print(f"  device : {device}")
    run_id = time.strftime("%Y%m%d_%H%M%S")

    # ================= MODULE A =================
    print("\n--- Module A · Immediate Evidence Capture ---")
    from inference.evidence_capture.calibration import get_calibration_status
    from inference.evidence_capture.evidence_generator import run_evidence_capture
    from inference.evidence_capture.loader import get_evidence_model

    model, report = get_evidence_model(device)
    if not check(report.verified, "checkpoint verified", report.status_label):
        print("Cannot continue without Module A.")
        return 1

    cal = get_calibration_status()
    print(f"         calibration: {cal.mode} · threshold {cal.provisional_threshold:.2f}")

    out_dir = config.EVIDENCE_OUTPUT_DIR / f"smoketest_{run_id}"
    t0 = time.perf_counter()
    res = run_evidence_capture(model, video, device, 0, cal, out_dir, f"smoke_{run_id}",
                               max_frames=args.frames)
    dt = time.perf_counter() - t0
    print(f"         processed {res.frames_processed} frames in {dt:.1f}s "
          f"({res.processing_fps:.1f} fps)")

    check(res.frames_processed == args.frames, "all requested frames processed",
          f"{res.frames_processed}/{args.frames}")

    runs = out_dir / "reports"
    check((runs / "frame_scores.csv").exists(), "frame_scores.csv written")
    check((runs / "run_summary.json").exists(), "run_summary.json written")

    summary = json.loads((runs / "run_summary.json").read_text())
    check(summary["execution_mode"].startswith("LIVE"), "summary tagged LIVE")
    check(summary["calibration_mode"] == cal.mode, "calibration mode recorded",
          summary["calibration_mode"])

    with open(runs / "frame_scores.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    idxs = [int(r["frame_index"]) for r in rows]
    check(len(idxs) == len(set(idxs)), "no duplicate frame indices",
          f"{len(idxs)} rows, {len(set(idxs))} unique")
    check(idxs == sorted(idxs), "frame indices monotonic")
    check(all(0.0 <= float(r["score"]) <= 1.0 for r in rows), "all scores in [0,1]")

    if res.incidents:
        inc = res.incidents[0]
        check(Path(inc.clip).exists(), "incident clip written", Path(inc.clip).name)
        payload = json.loads(Path(inc.json_path).read_text())
        fi = [f["frame_index"] for f in payload["frame_scores"]]
        check(len(fi) == len(set(fi)), "incident frame indices unique")
        # Frame 1 sits at t=0.0, so the offset is (frame_index - 1) / fps. The
        # original used frame_index / fps, shifting every timestamp one frame late.
        expected = [round((f - 1) / res.source_fps, 3) for f in fi]
        check(all(abs(a - b) < 0.02 for a, b in
                  zip([f["source_time_sec"] for f in payload["frame_scores"]], expected)),
              "timestamps derived from source fps with frame 1 at 0 s")
        check(payload["frame_scores"][0]["frame_index"] == 1
              and payload["frame_scores"][0]["source_time_sec"] == 0.0,
              "first captured frame is at source time 0")
        check(payload.get("trigger_frame", 0) >= 1,
              "trigger frame recorded", f"frame {payload.get('trigger_frame')}")
        check(payload.get("truncation_reason") in
              ("none", "frame_limit", "video_end", "cancelled"),
              "truncation reason recorded", str(payload.get("truncation_reason")))
        check(bool(inc.key_frames) and all(Path(p).exists() for p in inc.key_frames),
              "key frames exist", f"{len(inc.key_frames)} files")

        from core.video_utils import probe_video

        meta = probe_video(inc.clip)
        check(meta.ok, "clip decodable", f"{meta.width}x{meta.height}@{meta.fps:.1f}")
        check(abs(meta.fps - res.source_fps) < 0.6, "clip fps matches source",
              f"{meta.fps:.1f} vs {res.source_fps:.1f}")
    else:
        print("         no incident triggered in this window (valid outcome)")

    # ================= MODULE D =================
    print("\n--- Module D · Zone Violation Detection ---")
    from inference.zone_violation.detector import get_zone_model
    from inference.zone_violation.pipeline import run_zone_detection

    zmodel, zreport = get_zone_model(device)
    if not check(zreport.verified, "checkpoint verified", zreport.status_label):
        return 1
    zd = zreport.to_dict()

    zdir = config.ZONE_OUTPUT_DIR / f"smoketest_{run_id}"
    t0 = time.perf_counter()
    zres = run_zone_detection(
        zmodel, video, device, zdir, f"zsmoke_{run_id}",
        max_frames=args.frames, frame_stride=1, max_proc_width=960,
        model_info=zd,
    )
    dt = time.perf_counter() - t0
    print(f"         processed {zres.frames_processed} frames in {dt:.1f}s "
          f"({zres.processing_fps:.1f} fps)")

    check(zres.frames_processed == args.frames, "all requested frames processed",
          f"{zres.frames_processed}/{args.frames}")
    check((zdir / "alerts.csv").exists(), "alerts.csv written")
    check((zdir / "grouped_incidents.csv").exists(), "grouped_incidents.csv written")
    check((zdir / "reports" / "run_summary.json").exists(), "run summary written")
    check(zres.output_video is not None and Path(zres.output_video).exists(),
          "annotated video written",
          f"{Path(zres.output_video).stat().st_size / 1e6:.1f} MB" if zres.output_video else "none")

    zsum = json.loads((zdir / "reports" / "run_summary.json").read_text())
    check(zsum["execution_mode"].startswith("LIVE"), "summary tagged LIVE")
    check("disclaimer" in zsum, "heuristic disclaimer present")
    print(f"         detections: {zres.total_detections}, track IDs: "
          f"{len(zres.unique_track_ids)}, raw alerts: {len(zres.alerts)}, "
          f"grouped: {len(zres.grouped_incidents)}")

    if zres.output_video:
        from core.video_utils import probe_video

        meta = probe_video(zres.output_video)
        check(meta.ok and meta.frame_count >= args.frames, "annotated video decodable",
              f"{meta.width}x{meta.height}, {meta.frame_count} frames")
        check(zres.output_video_info.get("browser_compatible") is True,
              "output is browser-compatible H.264"
              if zres.output_video_info.get("browser_compatible")
              else "output uses mp4v fallback (ffmpeg missing)")

    # ================= CORRUPT INPUT =================
    print("\n--- Robustness ---")
    bad = config.OUTPUT_ROOT / f"_smoke_bad_{run_id}.mp4"
    bad.write_bytes(b"this is not a video")
    from core.video_utils import probe_video

    m = probe_video(bad)
    check(not m.ok, "corrupt file rejected", m.error[:60])
    bad.unlink(missing_ok=True)

    # ================= SUMMARY =================
    print("\n" + "=" * 74)
    if problems:
        print(f"  RESULT: {len(problems)} CHECK(S) FAILED")
        for p in problems:
            print(f"    · {p}")
        print("=" * 74 + "\n")
        return 1

    print("  RESULT: ALL CHECKS PASSED")
    print("  outputs written under:")
    print(f"    {config.rel(out_dir)}")
    print(f"    {config.rel(zdir)}")
    print("  These are genuine generated artefacts — inspect them in the app or on disk.")
    print("=" * 74 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

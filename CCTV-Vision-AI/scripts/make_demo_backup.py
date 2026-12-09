#!/usr/bin/env python3
"""
Generate a genuine backup demonstration set into demo_backup/.

These are REAL inference outputs captured ahead of time, so that a live demo has a
fallback if the laptop misbehaves. They are written with a manifest that states, in
the file itself, that they are pre-generated — they must never be presented as live.

    python scripts/make_demo_backup.py --frames 150
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from core import config  # noqa: E402

BACKUP = APP_ROOT / "demo_backup"


def pick_videos() -> list[tuple[str, Path]]:
    out = []
    for label, p in (
        ("evidence_capture_robbery020",
         config.TASK1_DIR / "FULL_FILES/Robbery020_-20260428T165355Z-3-001/Robbery020_/Robbery020_incident_clip.mp4"),
        ("evidence_capture_stealing101",
         config.TASK1_DIR / "FULL_FILES/Stealing101-20260428T165407Z-3-001/Stealing101/Stealing101_incident_clip.mp4"),
        ("zone_violation_occlusion_output", config.TASK3_VIDEO),
    ):
        if Path(p).exists():
            out.append((label, Path(p)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()

    print("\nCCTV Vision AI — demo backup generation")
    print(f"  target: {config.rel(BACKUP)}")
    print(f"  frames per module: {args.frames}\n")

    from core.device_manager import get_device_info
    from inference.evidence_capture.calibration import get_calibration_status
    from inference.evidence_capture.evidence_generator import run_evidence_capture
    from inference.evidence_capture.loader import get_evidence_model
    from inference.zone_violation.detector import get_zone_model
    from inference.zone_violation.pipeline import run_zone_detection

    device = get_device_info().device
    print(f"  device: {device}\n")

    BACKUP.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": str(device),
        "purpose": (
            "Pre-generated fallback for the audit demonstration. These files were produced "
            "by real inference runs, but they are NOT live output. If shown during the "
            "audit they must be described as pre-generated."
        ),
        "warning": "NEVER present these as a live inference run.",
        "artefacts": [],
    }

    videos = pick_videos()
    if not videos:
        print("No repository video found.")
        return 1

    ev_model, ev_report = get_evidence_model(device)
    if not ev_report.verified:
        print("Module A checkpoint not verified — skipping A backup")
        ev_model = None

    zone_model, zone_report = get_zone_model(device)
    zone_ok = zone_report.to_dict().get("verified", False)
    if not zone_ok:
        print("Module D checkpoint not verified — skipping D backup")
        zone_model = None

    cal = get_calibration_status()

    for label, video in videos:
        print(f"[{label}] {video.name}")

        if ev_model is not None and label.startswith("evidence"):
            dest = BACKUP / "module_a" / label
            res = run_evidence_capture(
                ev_model, video, device, 0, cal, dest, f"backup_{label}",
                max_frames=args.frames,
            )
            print(f"   A: {res.frames_processed} frames, {res.alert_count} incident(s), "
                  f"{res.processing_fps:.1f} fps")
            entry = {
                "module": "A",
                "label": label,
                "source_video": config.rel(video),
                "frames_processed": res.frames_processed,
                "incidents": res.alert_count,
                "threshold": res.threshold,
                "calibration_mode": res.calibration_mode,
                "dir": config.rel(dest),
                "files": sorted(
                    str(p.relative_to(BACKUP))
                    for p in dest.rglob("*") if p.is_file()
                ),
            }
            manifest["artefacts"].append(entry)

        if zone_model is not None and label.startswith("zone"):
            dest = BACKUP / "module_d" / label
            res = run_zone_detection(
                zone_model, video, device, dest, f"backup_{label}",
                max_frames=min(args.frames, 300), frame_stride=2, max_proc_width=960,
                model_info=zone_report.to_dict(),
            )
            print(f"   D: {res.frames_processed} frames, {res.total_detections} detections, "
                  f"{len(res.alerts)} alerts, {res.processing_fps:.1f} fps")
            entry = {
                "module": "D",
                "label": label,
                "source_video": config.rel(video),
                "frames_processed": res.frames_processed,
                "frames_analysed": res.frames_analysed,
                "frame_stride": res.frame_stride,
                "detections": res.total_detections,
                "track_ids": len(res.unique_track_ids),
                "raw_alerts": len(res.alerts),
                "grouped_incidents": len(res.grouped_incidents),
                "annotated_video": config.rel(Path(res.output_video)) if res.output_video else None,
                "dir": config.rel(dest),
            }
            manifest["artefacts"].append(entry)

    # screenshot-style stills that can be dropped straight into slides
    stills = BACKUP / "stills"
    stills.mkdir(exist_ok=True)
    copied = 0
    for src in BACKUP.rglob("*.jpg"):
        if "stills" in src.parts:
            continue
        if copied >= 12:
            break
        shutil.copy2(src, stills / f"{src.parent.parent.name}_{src.name}")
        copied += 1
    manifest["still_count"] = copied

    (BACKUP / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (BACKUP / "RUN_LOG.txt").write_text(_run_log(manifest), encoding="utf-8")

    print(f"\nBackup written to {config.rel(BACKUP)}")
    print(f"  artefacts : {len(manifest['artefacts'])}")
    print(f"  stills    : {copied}")
    print(f"  manifest  : {config.rel(BACKUP / 'MANIFEST.json')}")
    print("\nReminder: these are PRE-GENERATED. Do not present them as live inference.\n")
    return 0


def _run_log(manifest: dict) -> str:
    lines = [
        "CCTV VISION AI — DEMO BACKUP RUN LOG",
        "=" * 70,
        "",
        f"Generated      : {manifest['generated_at']}",
        f"Device         : {manifest['device']}",
        "",
        "WHAT THIS IS",
        "-" * 70,
        "These artefacts were produced by genuine inference runs performed ahead of the",
        "audit, so that the demonstration has a fallback if the laptop misbehaves.",
        "",
        "They are PRE-GENERATED. They are NOT live output.",
        "If you show any of these during the audit, say so explicitly.",
        "",
        "ARTEFACTS",
        "-" * 70,
    ]
    for a in manifest["artefacts"]:
        lines.append(f"\n[{a['module']}] {a['label']}")
        for k, v in a.items():
            if k in ("module", "label", "files"):
                continue
            lines.append(f"    {k:22s}: {v}")
    lines += [
        "",
        "HOW THESE WERE MADE",
        "-" * 70,
        "  python scripts/make_demo_backup.py",
        "",
        "Reproduce at any time; results will differ only where the input video and",
        "thresholds differ, because the models are deterministic.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

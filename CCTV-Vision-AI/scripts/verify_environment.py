#!/usr/bin/env python3
"""
Environment verification — run by setup.bat and usable stand-alone.

Checks the interpreter, every required package, both checkpoints, the video encoder,
write permissions, and prints a clear verdict. Exit code 0 means the application is
ready to launch.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

REQUIRED = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("ultralytics", "ultralytics"),
    ("cv2", "opencv-python-headless"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("PIL", "pillow"),
    ("sklearn", "scikit-learn"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
]

OK = "  [ OK ]"
BAD = "  [FAIL]"
WARN = "  [WARN]"

failures: list[str] = []
warnings: list[str] = []


def line(status: str, text: str) -> None:
    print(f"{status} {text}")


def main() -> int:
    print("\n" + "=" * 74)
    print("  CCTV Vision AI — environment verification")
    print("=" * 74)

    # ---------- interpreter ----------
    print("\nInterpreter")
    major, minor = sys.version_info[:2]
    if (major, minor) == (3, 11):
        line(OK, f"Python {sys.version.split()[0]}")
    elif (major, minor) == (3, 10):
        line(BAD, f"Python {sys.version.split()[0]} — 3.11 required; the pinned numpy 2.4 / "
                  f"pandas 3.1 / scikit-learn 1.9 / pillow 13 / streamlit 1.68 have no 3.10 wheels")
        failures.append("python 3.11 required")
    elif (major, minor) >= (3, 12):
        line(WARN, f"Python {sys.version.split()[0]} — untested with torch 2.3.1; "
                   f"3.11 is the verified version")
        warnings.append("python version newer than 3.11")
    else:
        line(BAD, f"Python {sys.version.split()[0]} — 3.11 required")
        failures.append("python version")
    line(OK, f"executable: {sys.executable}")

    # ---------- packages ----------
    print("\nPackages")
    for module, package in REQUIRED:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "installed")
            line(OK, f"{package:26s} {version}")
        except Exception as exc:
            line(BAD, f"{package:26s} not importable ({type(exc).__name__})")
            failures.append(package)

    if failures:
        print("\nInstall the missing packages, then re-run:")
        print("  pip install -r requirements.txt")
        print("\nRESULT: NOT READY\n")
        return 1

    # ---------- device ----------
    print("\nDevice")
    from core.device_manager import get_device_info

    info = get_device_info(force_refresh=True)
    if info.kind == "cuda":
        line(OK, f"CUDA available — {info.name}")
    else:
        line(OK, f"CPU inference — {info.reason}")

    # ---------- checkpoints ----------
    print("\nCheckpoints")
    from inference.evidence_capture.loader import verify_evidence_checkpoint

    _, ev = verify_evidence_checkpoint()
    line(OK if ev.verified else BAD,
         f"Module A  {ev.path.split('/')[-1]:22s} "
         f"{'verified' if ev.verified else 'FAILED'} "
         f"({ev.size_bytes / 1e6:.1f} MB, {ev.n_parameters:,} params)")
    if not ev.verified:
        failures.append("Module A checkpoint")
        for e in ev.errors:
            print(f"          {e}")

    from inference.zone_violation.detector import verify_zone_checkpoint

    _, zv = verify_zone_checkpoint()
    zd = zv.to_dict()
    line(OK if zd["verified"] else BAD,
         f"Module D  {Path(zd['path']).name:22s} "
         f"{'verified' if zd['verified'] else 'FAILED'} "
         f"({zd['size_bytes'] / 1e6:.1f} MB, {zd['params']:,} params)")
    if not zd["verified"]:
        failures.append("Module D checkpoint")
        for e in zd.get("errors", []):
            print(f"          {e}")

    # ---------- encoder ----------
    print("\nVideo encoding")
    from core.video_utils import find_ffmpeg

    ff = find_ffmpeg()
    if ff:
        line(OK, "ffmpeg found — H.264 output, browser-playable")
        print(f"          {ff}")
    else:
        line(WARN, "ffmpeg not found — outputs use mp4v and may not play inline")
        warnings.append("ffmpeg")

    # ---------- storage ----------
    print("\nStorage")
    from core import config

    for label, path in (("outputs", config.OUTPUT_ROOT),
                        ("evidence outputs", config.EVIDENCE_OUTPUT_DIR),
                        ("zone outputs", config.ZONE_OUTPUT_DIR),
                        ("logs", config.LOG_DIR)):
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            probe = Path(path) / ".probe"
            probe.write_text("ok")
            probe.unlink()
            line(OK, f"{label:18s} writable ({config.rel(path)})")
        except Exception as exc:
            line(BAD, f"{label:18s} not writable: {exc}")
            failures.append(f"write access: {label}")

    # ---------- historical assets ----------
    print("\nHistorical assets")
    from core.historical import load_evidence_historical, parse_occlusion_log

    h = load_evidence_historical()
    line(OK if h.available else WARN,
         f"Module A report  {'found' if h.available else 'missing'}")
    occ = parse_occlusion_log()
    line(OK if occ.get("available") else WARN,
         f"Module C log     {'found, ' + str(occ.get('counts', {}).get('total', 0)) + ' events' if occ.get('available') else 'missing'}")

    from core.historical import find_raw_source_videos

    raw = find_raw_source_videos()
    if raw:
        line(OK, f"raw source footage: {len(raw)} file(s)")
    else:
        line(WARN, "raw source footage: none — upload your own clean clips for a live demo")
        warnings.append("raw footage")

    # ---------- verdict ----------
    print("\n" + "=" * 74)
    if failures:
        print(f"  RESULT: NOT READY — {len(failures)} problem(s)")
        for f in failures:
            print(f"    · {f}")
        print("=" * 74 + "\n")
        return 1

    print("  RESULT: READY")
    if warnings:
        print(f"  Notes: {len(warnings)} non-blocking item(s)")
        for w in warnings:
            print(f"    · {w}")
    print("  Launch with:  run.bat   (or: streamlit run app.py)")
    print("=" * 74 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

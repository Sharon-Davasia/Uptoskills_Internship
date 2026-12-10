"""Filesystem helpers for generated artifacts: run folders, naming, cleanup."""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_stem(name: str, maxlen: int = 40) -> str:
    stem = Path(str(name)).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return (stem or "video")[:maxlen]


def new_run_dir(base: Path, video_name: str) -> tuple[Path, str]:
    """Create a unique run folder: <base>/<stem>_<YYYYmmdd_HHMMSS>/<run_id>."""
    ts = timestamp_slug()
    stem = safe_stem(video_name)
    run_id = f"{stem}_{ts}"
    path = base / run_id
    n = 1
    while path.exists():
        n += 1
        path = base / f"{run_id}_{n}"
        run_id = path.name
    path.mkdir(parents=True, exist_ok=True)
    return path, run_id


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def human_size(num_bytes: int | float) -> str:
    """Readable file size that never collapses a real file to '0 KB'.

    Bytes are shown in bytes below 1 KB (a 300-byte JSON is "300 B", not
    "0.3 KB"), and anything non-zero that rounds below the display precision
    keeps a "<" marker so a valid small file is never reported as empty.
    """
    n = float(num_bytes or 0)
    if n < 0:
        n = 0.0
    if n < 1024:
        return f"{int(round(n))} B"
    for unit in ("KB", "MB", "GB"):
        n /= 1024
        if n < 1024 or unit == "GB":
            if 0 < n < 0.05:
                return f"<0.1 {unit}"
            return f"{n:.1f} {unit}"
    return f"{n:.1f} GB"


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def list_run_dirs(base: Path) -> list[Path]:
    if not base.exists():
        return []
    return sorted(
        [p for p in base.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

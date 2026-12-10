"""Privacy sanitisation for everything the interface shows or exports.

The audit laptop's diagnostics were exposing the Windows username, the full
Python executable path, the FFmpeg binary path, absolute application and
repository paths and machine-specific processor details. None of that helps an
examiner read the results, and all of it is unnecessary personal information in a
screen-shared demonstration.

This module is the single place that decides what is safe to show:

* absolute paths become repository-relative (``CCTV-Vision-AI/outputs/...``)
* the Python executable, FFmpeg binary, home directory and username are redacted
* machine-specific processor strings are replaced with a logical label
* tracebacks are reduced to the exception type and message

Detailed local technical logs are still written to ``outputs/_logs`` for
troubleshooting — sanitisation applies to what is *displayed* and *exported*,
never to what is written to the local log file for the operator's own use.
"""
from __future__ import annotations

import getpass
import os
import re
import sys
from pathlib import Path

from core import config


def _home_dirs() -> list[str]:
    """Every string form of the user's home directory we might need to strip."""
    candidates: list[str] = []
    try:
        candidates.append(str(Path.home()))
    except Exception:
        pass
    for var in ("USERPROFILE", "HOME"):
        v = os.environ.get(var)
        if v:
            candidates.append(v)
    # Windows also exposes the drive-rooted form separately.
    drive = os.environ.get("HOMEDRIVE")
    path = os.environ.get("HOMEPATH")
    if drive and path:
        candidates.append(drive + path)
    # longest first so a nested path is replaced before its prefix
    return sorted({c for c in candidates if c}, key=len, reverse=True)


def _usernames() -> list[str]:
    names: set[str] = set()
    try:
        names.add(getpass.getuser())
    except Exception:
        pass
    for var in ("USERNAME", "USER"):
        v = os.environ.get(var)
        if v:
            names.add(v)
    try:
        names.add(Path.home().name)
    except Exception:
        pass
    return sorted({n for n in names if n and n not in ("root", "user")}, key=len, reverse=True)


def sanitize_text(value, *, keep_filename: bool = False) -> str:
    """Return ``value`` with machine-specific and personal details removed.

    Safe to call on any string that may reach the screen.
    """
    if value is None:
        return "—"
    text = str(value)

    # 1. Absolute paths inside the repository become repository-relative.
    for root in (config.APP_ROOT, config.REPO_ROOT):
        try:
            text = text.replace(str(root) + os.sep, "").replace(str(root) + "/", "")
            text = text.replace(str(root), ".")
        except Exception:
            pass
        posix = Path(root).as_posix()
        text = text.replace(posix + "/", "").replace(posix, ".")

    # 2. Home directories -> "~".
    for home in _home_dirs():
        text = text.replace(home + os.sep, "~/").replace(home + "/", "~/")
        text = text.replace(home, "~")

    # 3. Usernames.
    for name in _usernames():
        text = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", "<user>", text)

    # 4. Binary paths are never useful; the version or a logical label is.
    #    Done before the generic path rules so "ffmpeg-linux-x86_64-v9.0.2"
    #    is recognised as a program name rather than mangled into a path.
    text = text.replace(sys.executable, "python")
    # Any path ending in python.exe / python3.x -> plain "python".
    text = re.sub(r"(?i)(?:[A-Za-z]:)?[^\s\"'<>|]*[\\/]python(?:\d+(?:\.\d+)?)?(\.exe)?", "python", text)
    # Any path ending in an ffmpeg binary -> "ffmpeg (<basename>)".
    text = re.sub(r"(?:[A-Za-z]:)?[^\s\"'<>|]*[\\/](ffmpeg[\w.\-]*\.exe)", r"ffmpeg (\1)", text)
    text = re.sub(r"(?:^|[\s(\"'])[^\s\"'<>|]*/(ffmpeg[\w.\-]*)\b", r"ffmpeg (\1)", text)

    # 5. Any remaining Windows drive-letter absolute path keeps only its tail.
    text = re.sub(r"(?<![\w])[A-Za-z]:\\[^\s\"'<>|]*\\([^\\\s\"'<>|]+)",
                  r"…\\\1", text)
    # POSIX absolutes outside the known roots keep only their tail too.
    text = re.sub(r"(?<![\w:])/(?:[^\s\"'<>|/]+/)+([^\s\"'<>|/]+)",
                  r"…/\1", text)

    text = scrub_machine_info(text)

    if keep_filename:
        base = os.path.basename(text)
        if base:
            return base
    return text


def rel_path(path) -> str:
    """Repository-relative path for display, or a safe fallback."""
    if path is None:
        return "—"
    p = Path(str(path))
    for root in (config.APP_ROOT, config.REPO_ROOT):
        try:
            return p.resolve().relative_to(Path(root).resolve()).as_posix()
        except Exception:
            continue
    return sanitize_text(p.name)


def safe_filename(path) -> str:
    """Just the file name — never the directory it happens to live in."""
    if not path:
        return "—"
    return Path(str(path)).name


def sanitize_mapping(mapping: dict) -> dict:
    """Sanitise every value of a flat dict (used for report metadata views)."""
    out = {}
    for key, value in mapping.items():
        if isinstance(value, str):
            out[key] = sanitize_text(value)
        elif isinstance(value, dict):
            out[key] = sanitize_mapping(value)
        elif isinstance(value, (list, tuple)):
            out[key] = [sanitize_text(v) if isinstance(v, str) else v for v in value]
        else:
            out[key] = value
    return out


def safe_exception(exc: BaseException) -> str:
    """Exception type + sanitised message. Safe to show in a callout."""
    return f"{type(exc).__name__}: {sanitize_text(str(exc))}"


def safe_traceback(exc: BaseException, max_frames: int = 8) -> str:
    """A traceback with absolute paths stripped, for the detail expander.

    The full traceback is written to the local log; only this reduced form is
    shown on screen.
    """
    import traceback

    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    text = "".join(lines)
    # Replace every absolute path we know about before returning.
    for root in (config.APP_ROOT, config.REPO_ROOT):
        text = text.replace(str(root) + os.sep, "")
        text = text.replace(Path(root).as_posix() + "/", "")
    for home in _home_dirs():
        text = text.replace(home, "~")
    for name in _usernames():
        text = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", "<user>", text)
    text = text.replace(sys.executable, "python")

    if max_frames and text.count('\n  File "') > max_frames:
        parts = text.split('\n  File "')
        head = parts[:2]
        tail = parts[-1]
        text = '\n  File "'.join(head) + f'\n  … {len(parts) - 3} more frames …\n  File "' + tail
    return text


_CPU_RE = re.compile(
    r"(?:Intel64|Intel\(R\)|AMD64|GenuineIntel|AuthenticAMD|"
    r"\d+(?:st|nd|rd|th)?\s*Gen\s+(?:Intel|AMD)[^,\n]*"
    r"|(?:Intel|AMD|ARM)\s*(?:Core|Ryzen|EPYC|Xeon|Cortex)[^,\n]*"
    r"|\bFamily\s+\d+\s+Model\s+\d+\s+Stepping\s+\d+\b)",
    re.IGNORECASE,
)


def scrub_machine_info(text: str) -> str:
    """Replace processor-brand strings with the logical core count.

    A raw CPU string such as "Intel64 Family 6 Model 142 Stepping 10,
    GenuineIntel" contains several matches; collapsing them leaves a run of
    repeated labels, so a single replacement of the whole run is used instead.
    """
    if not text:
        return text
    if not _CPU_RE.search(text):
        return text
    label = processor_label()
    # Collapse consecutive matches (and the separators between them) into one label.
    text = re.sub(rf"(?:{_CPU_RE.pattern})(?:[\s,;]*(?:{_CPU_RE.pattern}))*",
                  label, str(text), flags=re.IGNORECASE)
    return re.sub(rf"(?:{re.escape(label)}[\s,;]*){{2,}}", label, text)


def processor_label() -> str:
    """A logical CPU label instead of the machine's exact processor string."""
    count = os.cpu_count() or 0
    return f"{count} logical core(s)" if count else "unknown"


def executable_label() -> str:
    """'Python 3.11' — never the full path to python.exe."""
    v = sys.version_info
    return f"Python {v.major}.{v.minor}.{v.micro}"


def encoder_label(ffmpeg_path: str | None) -> str:
    """Name the encoder without revealing where the binary lives."""
    if not ffmpeg_path:
        return "not available"
    name = Path(str(ffmpeg_path)).name
    if name.startswith("ffmpeg"):
        return "bundled ffmpeg (imageio-ffmpeg)"
    return f"system {name.split('-')[0]}"

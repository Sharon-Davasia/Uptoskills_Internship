"""Browser-compatible video playback for every video the application shows.

Why this module exists
----------------------
Several repository videos are MPEG-4 Part 2 (``mp4v``). OpenCV decodes them
perfectly, so every pipeline in this app runs fine on them — but **browsers cannot
play them**. ``st.video()`` therefore renders a black box at 0:00. "OpenCV can
decode it" is not evidence that a browser can play it; the container/codec pair is
what matters.

What this module does
---------------------
* Probes the real codec with the bundled ffmpeg binary (``imageio-ffmpeg``) and
  decides whether a browser can play the file as-is.
* Passes genuine H.264/yuv420p MP4 straight through — no needless conversion.
* Converts anything else to H.264 + yuv420p + ``+faststart`` with AAC audio, in a
  cache directory that is git-ignored.
* Caches by file identity (path + size + mtime), so a Streamlit rerun does not
  re-encode anything.
* Validates the produced file before it is ever handed to ``st.video``.
* Never touches the source file, and never substitutes the preview for the
  inference input — callers keep using the original path for analysis.

The original video is always offered as a download when inline playback is not
possible, so the operator can still inspect it locally.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from core import config

# Browsers reliably play H.264 in MP4. Anything else goes through a conversion.
BROWSER_VIDEO_CODECS = {"h264"}
BROWSER_AUDIO_CODECS = {"aac", "mp3"}

# Conversion is capped so a pathological input cannot fill the disk or hang a page.
MAX_PREVIEW_SECONDS = 900
FFMPEG_TIMEOUT = 600


@dataclass
class MediaInfo:
    """What the container/codec pair actually is."""

    path: Path
    exists: bool = False
    video_codec: str = ""
    audio_codec: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    pix_fmt: str = ""
    size_bytes: int = 0
    probe_error: str = ""

    @property
    def browser_compatible(self) -> bool:
        """True only when the *browser* can play this file inline."""
        if not self.exists or self.video_codec not in BROWSER_VIDEO_CODECS:
            return False
        # yuv420p is the only pixel format every browser decoder handles.
        if self.pix_fmt and self.pix_fmt not in ("yuv420p", "yuvj420p"):
            return False
        return True

    @property
    def codec_label(self) -> str:
        if not self.exists:
            return "missing"
        if not self.video_codec:
            return "unknown"
        return f"{self.video_codec} / {self.pix_fmt or '?'}"


@dataclass
class PreviewResult:
    """Outcome of asking for a playable file."""

    source: Path
    playable_path: Path | None = None
    converted: bool = False
    cached: bool = False
    ok: bool = False
    info: MediaInfo | None = None
    reason: str = ""
    error: str = ""
    log: list[str] = field(default_factory=list)

    @property
    def can_play_inline(self) -> bool:
        return self.ok and self.playable_path is not None


# ---------------------------------------------------------------------------
# ffmpeg / ffprobe
# ---------------------------------------------------------------------------

def _ffmpeg() -> str | None:
    from core.video_utils import find_ffmpeg

    return find_ffmpeg()


def _run(cmd: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
    """Run a command safely: no shell, so spaces in Windows paths are preserved."""
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False,
    )


def probe_media(path: Path | str) -> MediaInfo:
    """Read the real codec from the file itself, not from its extension."""
    p = Path(path)
    info = MediaInfo(path=p)
    if not p.exists():
        info.probe_error = "file not found"
        return info

    info.exists = True
    try:
        info.size_bytes = p.stat().st_size
    except OSError as exc:
        info.probe_error = f"stat failed: {exc}"
        return info

    ffmpeg = _ffmpeg()
    if ffmpeg is None:
        info.probe_error = "ffmpeg unavailable"
        return info

    # `ffmpeg -i <file>` prints stream metadata to stderr and exits non-zero
    # because no output was requested. That is the expected, documented behaviour
    # and is how we read the codec without needing a separate ffprobe binary.
    try:
        proc = _run([ffmpeg, "-hide_banner", "-nostdin", "-i", str(p)], timeout=45)
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        info.probe_error = f"{type(exc).__name__}: {exc}"
        return info

    text = (proc.stderr or "") + (proc.stdout or "")
    for line in text.splitlines():
        low = line.lower()
        if "stream #" in low and "video:" in low:
            if not info.video_codec:
                info.video_codec = _codec_after(line, "video:")
                info.pix_fmt = _pix_fmt(line)
            if info.width == 0:
                info.width, info.height = _resolution(line)
            if not info.fps:
                info.fps = _fps(line)
        elif "stream #" in low and "audio:" in low and not info.audio_codec:
            info.audio_codec = _codec_after(line, "audio:")
        elif "duration:" in low and not info.duration_sec:
            info.duration_sec = _duration(line)

    if not info.video_codec and not info.audio_codec:
        info.probe_error = "no decodable streams reported"
    return info


def _codec_after(line: str, kind: str) -> str:
    """Pull 'h264' out of 'Stream #0:0: Video: h264 (avc1), ...'."""
    idx = line.lower().find(kind)
    if idx == -1:
        return ""
    rest = line[idx + len(kind):].strip()
    # ffmpeg writes "h264 (avc1 / 0x31637661), yuv420p, 640x480"
    token = rest.split(",")[0].split("(")[0].strip().lower()
    return token.split()[0] if token else ""


def _pix_fmt(line: str) -> str:
    for token in line.split(","):
        t = token.strip().lower()
        if t in ("yuv420p", "yuvj420p", "yuv444p", "yuv422p", "nv12", "gray", "rgb24"):
            return t
    return ""


def _resolution(line: str) -> tuple[int, int]:
    import re

    m = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 0, 0


def _fps(line: str) -> float:
    import re

    m = re.search(r"([\d.]+)\s*fps", line)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return 0.0
    return 0.0


def _duration(line: str) -> float:
    import re

    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+)\.(\d+)", line)
    if not m:
        return 0.0
    h, mi, s, frac = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + float(f"0.{frac}")


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------

def cache_dir() -> Path:
    """Ignored application cache directory for converted previews."""
    d = Path(config.APP_ROOT) / "outputs" / "_preview_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(source: Path) -> str:
    """Identity from path + size + mtime: cheap and stable across reruns.

    A content hash would be stronger but costs a full read of a possibly
    multi-hundred-MB file on every rerun, which is exactly the cost this cache
    exists to avoid.
    """
    try:
        st = source.stat()
        payload = f"{source.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        payload = str(source)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def _cache_path(source: Path) -> Path:
    return cache_dir() / f"{_cache_key(source)}.mp4"


def clear_preview_cache() -> int:
    """Delete cached previews. Returns how many files were removed."""
    removed = 0
    for f in cache_dir().glob("*.mp4"):
        try:
            f.unlink()
            removed += 1
        except OSError:
            pass
    return removed


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------

def _validate_output(path: Path) -> tuple[bool, str]:
    """A preview is only usable if it decodes AND is browser-compatible."""
    if not path.exists():
        return False, "converted file was not created"
    if path.stat().st_size < 1024:
        return False, f"converted file is only {path.stat().st_size} bytes"
    info = probe_media(path)
    if not info.video_codec:
        return False, "converted file has no readable video stream"
    if not info.browser_compatible:
        return False, f"converted file is still {info.codec_label}"
    return True, ""


def convert_to_h264(source: Path, dest: Path | None = None,
                    progress_cb=None) -> tuple[bool, str, list[str]]:
    """Transcode ``source`` to a browser-playable H.264 MP4.

    Returns ``(ok, message, log_lines)``. The source file is only ever read.
    """
    ffmpeg = _ffmpeg()
    if ffmpeg is None:
        return False, "No ffmpeg binary is available, so the video cannot be converted.", []

    source = Path(source)
    if not source.exists():
        return False, f"Source video not found: {source.name}", []

    dest = Path(dest) if dest else _cache_path(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part.mp4")

    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(source),
        "-t", str(MAX_PREVIEW_SECONDS),
        # H.264 + yuv420p is the one combination every browser decodes.
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        # even dimensions are required by yuv420p
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        # Audio: keep it as AAC when the source has any; drop it otherwise.
        "-c:a", "aac", "-b:a", "128k",
        # faststart moves the MP4 index to the front so the browser can start
        # playing before the whole file is fetched.
        "-movflags", "+faststart",
        str(tmp),
    ]

    log = [f"$ ffmpeg … -i {source.name} → {dest.name}"]
    if progress_cb:
        progress_cb(0.15, "Converting to H.264 for browser playback…")

    try:
        proc = _run(cmd, timeout=FFMPEG_TIMEOUT)
    except subprocess.TimeoutExpired:
        tmp.unlink(missing_ok=True)
        return False, f"Conversion timed out after {FFMPEG_TIMEOUT}s.", log
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return False, f"Conversion could not start: {type(exc).__name__}: {exc}", log

    if proc.returncode != 0 and not tmp.exists():
        stderr = (proc.stderr or "").strip()
        log.append(stderr[:800] or f"ffmpeg exited {proc.returncode}")
        return False, f"ffmpeg failed: {stderr.splitlines()[-1] if stderr else 'unknown error'}", log

    if not tmp.exists():
        return False, "ffmpeg reported success but wrote no file.", log

    try:
        shutil.move(str(tmp), str(dest))
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        return False, f"Could not store the preview: {exc}", log

    if progress_cb:
        progress_cb(0.9, "Validating converted preview…")

    good, why = _validate_output(dest)
    if not good:
        dest.unlink(missing_ok=True)
        log.append(why)
        return False, f"Converted preview failed validation: {why}", log

    log.append(f"ok · {dest.stat().st_size / 1e6:.1f} MB · H.264/yuv420p")
    return True, "Converted for browser playback.", log


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def prepare(source: Path | str, *, allow_conversion: bool = True,
            progress_cb=None) -> PreviewResult:
    """Return a browser-playable path for ``source``, converting only if needed.

    Never mutates ``source``. When the source is already browser-compatible the
    original path is returned unchanged (``converted=False``).
    """
    src = Path(source)
    result = PreviewResult(source=src)

    info = probe_media(src)
    result.info = info

    if not info.exists:
        result.error = f"Video not found: {src.name}"
        result.reason = info.probe_error
        return result

    if info.browser_compatible:
        result.playable_path = src
        result.ok = True
        result.reason = f"already browser-compatible ({info.codec_label})"
        result.log.append(f"pass-through · {info.codec_label}")
        return result

    if not info.video_codec:
        result.error = (
            f"The codec could not be identified ({info.probe_error or 'unknown'}), "
            "so browser playback cannot be guaranteed."
        )
        return result

    cached = _cache_path(src)
    if cached.exists():
        good, why = _validate_output(cached)
        if good:
            result.playable_path = cached
            result.ok = True
            result.cached = True
            result.reason = f"cached conversion of {info.codec_label}"
            result.log.append(f"cache hit · {cached.name}")
            return result
        cached.unlink(missing_ok=True)

    if not allow_conversion:
        result.error = (
            f"Source is {info.codec_label}, which browsers cannot play. "
            "Automatic conversion is disabled."
        )
        return result

    ok, message, log = convert_to_h264(src, cached, progress_cb=progress_cb)
    result.log.extend(log)
    if not ok:
        result.error = message
        return result

    result.playable_path = cached
    result.ok = True
    result.converted = True
    result.reason = f"converted from {info.codec_label}"
    return result


def describe_failure(result: PreviewResult) -> str:
    """A message an operator can act on, never a bare stack trace."""
    if result.ok:
        return ""
    if result.error:
        return result.error
    if result.info and result.info.probe_error:
        return f"Could not inspect the video ({result.info.probe_error})."
    return "The video could not be prepared for browser playback."


def manifest_text() -> str:
    """Small machine-readable summary used by diagnostics and tests."""
    files = sorted(cache_dir().glob("*.mp4"))
    return json.dumps(
        {"cache_dir": str(cache_dir().relative_to(config.APP_ROOT)),
         "entries": len(files),
         "bytes": sum(f.stat().st_size for f in files)},
        indent=2,
    )

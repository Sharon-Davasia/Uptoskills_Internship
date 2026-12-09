"""
Video decoding / encoding helpers shared by every module.

Encoding: the generated videos must play in a browser. OpenCV's `mp4v` writes
MPEG-4 Part 2, which browsers do not reliably play. So frames are optionally piped
through ffmpeg (libx264 / yuv420p / faststart) when a local ffmpeg binary is found:
  1. imageio-ffmpeg's bundled binary (installed with requirements.txt), else
  2. a system ffmpeg on PATH.
If neither exists, we fall back to OpenCV mp4v and say so in the run metadata
instead of pretending the file is browser-compatible.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

_FFMPEG_CACHE: dict[str, str | None] = {"path": None, "checked": False}


def find_ffmpeg() -> str | None:
    if _FFMPEG_CACHE["checked"]:
        return _FFMPEG_CACHE["path"]
    path = None
    try:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and Path(candidate).exists():
            path = candidate
    except Exception:
        path = None
    if path is None:
        path = shutil.which("ffmpeg")
    _FFMPEG_CACHE["path"] = path
    _FFMPEG_CACHE["checked"] = True
    return path


def h264_available() -> bool:
    return find_ffmpeg() is not None


@dataclass
class VideoMeta:
    path: str
    opened: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_sec: float = 0.0
    codec_fourcc: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.opened and self.width > 0 and self.height > 0 and self.frame_count > 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def probe_video(path: str | Path) -> VideoMeta:
    path = str(path)
    meta = VideoMeta(path=path, opened=False)
    if not Path(path).exists():
        meta.error = "File does not exist"
        return meta
    if Path(path).stat().st_size == 0:
        meta.error = "File is empty (0 bytes)"
        return meta

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            meta.error = "OpenCV could not open the file (corrupt, unsupported codec, or not a video)"
            return meta
        meta.opened = True
        meta.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        meta.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        meta.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        meta.codec_fourcc = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)]).strip()
        if meta.fps > 0 and meta.frame_count > 0:
            meta.duration_sec = meta.frame_count / meta.fps

        # Frame count metadata is sometimes wrong; verify by reading one frame.
        ok, frame = cap.read()
        if not ok or frame is None:
            meta.error = "Video opened but no frame could be decoded"
            meta.opened = False
            return meta
        if meta.width == 0 or meta.height == 0:
            meta.height, meta.width = frame.shape[:2]
    finally:
        cap.release()
    return meta


def iter_frames(path: str | Path, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (1-based frame index, BGR frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            yield idx, frame
            if max_frames and idx >= max_frames:
                break
    finally:
        cap.release()


def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()


def save_jpeg(frame: np.ndarray, path: Path, quality: int = 92) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return path


class VideoWriterH264:
    """Writes frames to an H.264 MP4 when ffmpeg is present, else mp4v."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.size = (int(size[0]) // 2 * 2, int(size[1]) // 2 * 2)  # even dims for yuv420p
        self.ffmpeg = find_ffmpeg()
        self.used_h264 = False
        self._proc: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None
        self.error = ""
        self._open()

    def _open(self) -> None:
        if self.ffmpeg:
            cmd = [
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self.size[0]}x{self.size[1]}",
                "-r", f"{self.fps:.4f}", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self.used_h264 = True
                return
            except Exception as exc:  # fall back to OpenCV
                self.error = f"ffmpeg start failed: {exc}"
                self._proc = None
        self._open_cv()

    def _open_cv(self) -> None:
        base = self.path.with_suffix(".avi") if not self.error else self.path
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, self.size)
        if not self._writer.isOpened():
            self._writer = cv2.VideoWriter(str(base), fourcc, self.fps, self.size)
            self.path = base
        self.used_h264 = False

    @property
    def browser_compatible(self) -> bool:
        return self.used_h264 and self.path.suffix.lower() == ".mp4"

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                return
            except Exception as exc:
                self.error = f"ffmpeg write failed: {exc}"
                self._close_ffmpeg()
                self._open_cv()
        if self._writer is not None:
            self._writer.write(frame)

    def _close_ffmpeg(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=60)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def close(self) -> dict:
        if self._proc is not None:
            self._close_ffmpeg()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return self.describe()

    def describe(self) -> dict:
        return {
            "path": str(self.path),
            "container": self.path.suffix.lstrip("."),
            "encoder": "libx264 (ffmpeg)" if self.used_h264 else "mp4v (OpenCV fallback)",
            "browser_compatible": self.browser_compatible,
            "fps": self.fps,
            "frame_size": list(self.size),
            "error": self.error,
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def extract_source_clip(src: Path, dst: Path, max_seconds: float = 8.0, reencode: bool = True) -> Path | None:
    """Cut a short, browser-playable clip from a source video with ffmpeg."""
    ffmpeg = find_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg is None:
        return None
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-t", f"{max_seconds:.2f}", "-an"]
    if reencode:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    else:
        cmd += ["-c", "copy"]
    cmd.append(str(dst))
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    except Exception:
        return None
    return dst if dst.exists() and dst.stat().st_size > 0 else None


def write_contact_sheet(frames: list[np.ndarray], path: Path, cols: int = 3, thumb_w: int = 400) -> Path | None:
    if not frames:
        return None
    thumbs = []
    for f in frames:
        h, w = f.shape[:2]
        scale = thumb_w / max(w, 1)
        thumbs.append(cv2.resize(f, (thumb_w, max(1, int(h * scale)))))
    th = max(t.shape[0] for t in thumbs)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * th, cols * thumb_w, 3), 24, dtype=np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * th:r * th + t.shape[0], c * thumb_w:c * thumb_w + t.shape[1]] = t
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)
    return path

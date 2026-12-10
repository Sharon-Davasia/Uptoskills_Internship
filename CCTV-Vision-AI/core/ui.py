"""Reusable UI primitives (HTML fragments + small Streamlit helpers)."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Sequence

import streamlit as st

from core import config
from core.paths import human_size

_STATUS_CLASS = {
    "ok": "ok", "verified": "ok", "live": "ok", "available": "ok", "ready": "ok",
    "warn": "warn", "warning": "warn", "provisional": "warn", "historical": "warn",
    "partial": "warn", "uncalibrated": "warn", "archived": "warn",
    "err": "err", "error": "err", "failed": "err", "missing": "err", "blocked": "err",
    "info": "info",
}


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def pill(text: str, status: str = "info", mono: bool = False) -> str:
    cls = _STATUS_CLASS.get(status.lower(), "info")
    extra = " mono" if mono else ""
    return (
        f'<span class="cva-pill {cls}{extra}"><span class="cva-dot"></span>{esc(text)}</span>'
    )


def pill_row(items: Sequence[tuple[str, str]]) -> str:
    inner = "".join(pill(t, s) for t, s in items)
    return f'<div class="cva-status-row">{inner}</div>'


def section(title: str, hint: str = "") -> None:
    h = f'<span class="hint">{esc(hint)}</span>' if hint else ""
    st.markdown(f'<div class="cva-section"><h3>{esc(title)}</h3>{h}</div>', unsafe_allow_html=True)


def page_title(title: str, description: str = "") -> None:
    d = f'<div class="d">{esc(description)}</div>' if description else ""
    st.markdown(
        f'<div class="cva-page-title"><div class="t">{esc(title)}</div>{d}</div>',
        unsafe_allow_html=True,
    )


def stat(label: str, value: Any, hint: str = "", tone: str = "") -> str:
    tone_cls = f" {tone}" if tone else ""
    hint_html = f'<div class="cva-stat-hint">{esc(hint)}</div>' if hint else ""
    return (
        f'<div class="cva-stat">'
        f'<div class="cva-stat-label">{esc(label)}</div>'
        f'<div class="cva-stat-value{tone_cls}">{esc(value)}</div>'
        f"{hint_html}</div>"
    )


def stat_row(items: Sequence[dict]) -> None:
    """items: [{label, value, hint?, tone?}]"""
    cols = st.columns(len(items), gap="small")
    for col, item in zip(cols, items):
        with col:
            st.markdown(
                stat(
                    item.get("label", ""),
                    item.get("value", "—"),
                    item.get("hint", ""),
                    item.get("tone", ""),
                ),
                unsafe_allow_html=True,
            )


def card_open(title: str = "", badge: str = "", note: str = "", css: str = "") -> None:
    head = ""
    if title:
        b = f'<span class="cva-pill mono">{esc(badge)}</span>' if badge else ""
        head = f'<div class="cva-card-head"><div class="cva-card-title">{esc(title)}</div>{b}</div>'
    n = f'<div class="cva-card-note">{esc(note)}</div>' if note else ""
    st.markdown(f'<div class="cva-card {css}">{head}{n}', unsafe_allow_html=True)


def card_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def callout(text: str, kind: str = "info", title: str = "") -> None:
    cls = _STATUS_CLASS.get(kind.lower(), "info")
    t = f'<span class="ttl">{esc(title)}</span>' if title else ""
    safe = text.replace("\n", "<br>")
    st.markdown(f'<div class="cva-callout {cls}">{t}{safe}</div>', unsafe_allow_html=True)


def kv_table(rows: Sequence[tuple[str, Any]]) -> None:
    body = "".join(
        f'<tr><td class="k">{esc(k)}</td><td class="v">{esc(v)}</td></tr>' for k, v in rows
    )
    st.markdown(f'<table class="cva-kv">{body}</table>', unsafe_allow_html=True)


def mode_badge(is_live: bool) -> str:
    if is_live:
        return pill("LIVE — generated now", "ok")
    return pill("HISTORICAL — original output", "warn")


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def spacer(height: float = 0.8) -> None:
    st.markdown(f'<div style="height:{height}rem"></div>', unsafe_allow_html=True)


def load_css() -> None:
    css_path = Path(config.APP_ROOT) / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def fmt_pct(value: Any, digits: int = 2, from_fraction: bool = True) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    try:
        v = float(value)
    except Exception:
        return "—"
    if from_fraction:
        v *= 100
    return f"{v:.{digits}f}%"


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    try:
        return f"{float(value):,.{digits}f}"
    except Exception:
        return str(value)


def human_bool(value: bool, yes: str = "Yes", no: str = "No") -> str:
    return yes if value else no


# ---------------------------------------------------------------------------
# Video playback
#
# Every video in the application goes through `video_player()` rather than a bare
# st.video(). Browsers cannot play MPEG-4 Part 2 even though OpenCV decodes it
# happily, which produced black 0:00 players on the audit laptop. The helper
# probes the real codec, converts only when necessary (cached), validates the
# result and always leaves the original available for download.
# ---------------------------------------------------------------------------

def video_player(source, *, caption: str = "", key: str = "",
                 allow_conversion: bool = True, note: str = "",
                 start_time: float = 0.0) -> bool:
    """Render ``source`` so a browser can actually play it.

    Returns True when inline playback was shown, False when only a download is
    offered. Never raises: a failure degrades to an explanation plus a download.
    """
    from pathlib import Path

    from core import video_preview

    path = Path(str(source)) if source else None
    if path is None or not path.exists():
        callout(f"Video file not found: {Path(str(source)).name if source else '—'}", "err")
        return False

    status = None
    progress = None

    def _progress(frac: float, text: str) -> None:
        nonlocal status, progress
        if progress is None:
            status = st.empty()
            progress = st.progress(0.0, text=text)
        progress.progress(min(0.99, float(frac)), text=text)

    # Only show conversion chrome when a conversion is actually plausible.
    info = video_preview.probe_media(path)
    needs_conversion = info.exists and not info.browser_compatible

    if needs_conversion:
        status = st.empty()
        status.caption(f"Preparing preview · source is {info.codec_label}")
        result = video_preview.prepare(path, allow_conversion=allow_conversion,
                                       progress_cb=_progress)
    else:
        result = video_preview.prepare(path, allow_conversion=allow_conversion)

    if progress is not None:
        progress.empty()
    if status is not None:
        status.empty()

    if result.ok and result.playable_path is not None:
        if result.converted or result.cached:
            action = ("converted from" if result.converted else
                      "reused a cached conversion of")
            st.caption(
                f"Preview shown as H.264, {action} {info.codec_label}. "
                f"The original file is unchanged and is what the model analyses."
            )
        try:
            # start_time lets the player open at the moment under analysis instead of
            # always at 0:00, which matters when a run began at a start offset.
            if start_time and start_time > 0:
                st.video(str(result.playable_path), format="video/mp4",
                         start_time=float(start_time))
            else:
                st.video(str(result.playable_path), format="video/mp4")
        except Exception as exc:  # noqa: BLE001
            callout(f"Player could not start: {type(exc).__name__}. "
                    f"Download the original below.", "warn")
            _video_download_fallback(path, key)
            return False
        if caption:
            st.caption(caption)
        if note:
            st.caption(note)
        return True

    # Conversion unavailable or failed: explain and offer the original.
    msg = video_preview.describe_failure(result)
    callout(
        f"{esc(msg)}<br>Inline playback is not available for this file. "
        f"Download it and open it in a local media player — the original is "
        f"unmodified.",
        "warn", title="Preview unavailable",
    )
    _video_download_fallback(path, key)
    return False


def _video_download_fallback(path, key: str) -> None:
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size <= 0:
        callout("This video file is empty (0 bytes) and cannot be offered for "
                "download.", "warn")
        return
    st.download_button(
        f"Download original video ({human_size(size)})",
        path.read_bytes(),
        path.name,
        key=f"dlvid_{key or path.stem}",
        use_container_width=False,
    )


def media_note(source) -> str:
    """One-line codec summary for captions, e.g. 'mp4v / yuv420p · 6.1 MB'."""
    from pathlib import Path

    from core import video_preview

    info = video_preview.probe_media(Path(str(source)))
    if not info.exists:
        return "file missing"
    parts = [info.codec_label]
    if info.width and info.height:
        parts.append(f"{info.width}×{info.height}")
    if info.duration_sec:
        parts.append(f"{info.duration_sec:.0f}s")
    parts.append(f"{info.size_bytes / 1e6:.1f} MB")
    if not info.browser_compatible:
        parts.append("not browser-native")
    return " · ".join(parts)

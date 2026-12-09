"""Reusable UI primitives (HTML fragments + small Streamlit helpers)."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Sequence

import streamlit as st

from core import config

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

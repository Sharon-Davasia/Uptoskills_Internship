"""Model/session state shared across pages, plus the global header."""
from __future__ import annotations

import streamlit as st

from core import config, ui
from core.device_manager import get_device_info
from core.model_registry import load_registry
from inference.evidence_capture.calibration import get_calibration_status

PAGES = [
    ("Overview", "Overview"),
    ("Immediate Evidence Capture", "Immediate Evidence Capture"),
    ("Zone Violation Detection", "Zone Violation Detection"),
    ("Interaction Duration Analysis", "Interaction Duration Analysis"),
    ("Occlusion Recovery", "Occlusion Recovery"),
    ("Model Performance", "Model Performance"),
    ("Evidence Explorer", "Evidence Explorer"),
    ("Technical Documentation", "Technical Documentation"),
    ("System Diagnostics", "System Diagnostics"),
]


# ---------------------------------------------------------------------------
# Navigation
#
# There is exactly ONE source of truth for the current page: session_state["page"].
# The sidebar radio is a *view* of it, not a second copy.
#
# The previous implementation broke Quick Launch: a button set ["page"] and called
# st.rerun(), but the radio widget still held its old value in ["nav_radio"], and on
# the next render Streamlit replays that widget state and overwrote ["page"] again —
# so the click was silently discarded and the user stayed on Overview.
#
# The fix is the pattern Streamlit recommends: every navigation uses a widget
# callback (`on_click`/`on_change`), which Streamlit runs BEFORE the script is
# re-executed. The callback updates both keys, so by the time the radio is
# instantiated its value is already the requested page and it cannot fight back.
# ---------------------------------------------------------------------------

PAGE_NAMES = [name for name, _ in PAGES]


def _normalise_page(page: str | None) -> str:
    """Accept a page name or its label and return a known page name."""
    if page in PAGE_NAMES:
        return str(page)
    for name, label in PAGES:
        if page == label:
            return name
    return PAGE_NAMES[0]


def navigate_to(page: str) -> None:
    """Set the current page. Safe to call from any widget callback."""
    target = _normalise_page(page)
    st.session_state["page"] = target
    # Keep the radio in sync so it renders as selected instead of snapping back.
    st.session_state["nav_radio"] = target


def nav_button(label: str, page: str, **kwargs) -> bool:
    """A button that navigates through a callback.

    Returns the button's own return value (True on the run where it was clicked),
    but navigation has already happened by then, so callers should not also assign
    session state — that is the bug this helper exists to prevent.
    """
    target = _normalise_page(page)
    return st.button(label, on_click=navigate_to, args=(target,), **kwargs)


def _on_nav_change() -> None:
    """Radio callback: mirror the sidebar selection into ["page"]."""
    chosen = st.session_state.get("nav_radio")
    if chosen:
        st.session_state["page"] = _normalise_page(chosen)


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("page", PAGES[0][0])
    # Never let a stale widget value survive into a fresh session.
    ss.setdefault("nav_radio", ss["page"])
    ss.setdefault("evidence_result", None)
    ss.setdefault("evidence_video_result", None)
    ss.setdefault("zone_result", None)
    ss.setdefault("upload_dir", str(config.OUTPUT_ROOT / "_uploads"))
    ss.setdefault("cancel_flag", False)


def _load_models_silent() -> tuple[bool, bool]:
    """Try to load both checkpoints; report real success, never assume it."""
    ss = st.session_state
    if "models_probed" in ss:
        return ss.get("evidence_ok", False), ss.get("zone_ok", False)

    ev_ok = zone_ok = False
    try:
        from inference.evidence_capture.loader import get_evidence_model

        model, report = get_evidence_model(get_device_info().device)
        ev_ok = bool(report.verified)
        ss["evidence_model"] = model
        ss["evidence_report"] = report
    except Exception as exc:  # surfaced on the diagnostics page
        ss["evidence_model_error"] = str(exc)

    try:
        from inference.zone_violation.detector import get_zone_model

        model, report = get_zone_model(get_device_info().device)
        zone_ok = bool(report.verified)
        ss["zone_model"] = model
        ss["zone_report"] = report
    except Exception as exc:
        ss["zone_model_error"] = str(exc)

    ss["evidence_ok"] = ev_ok
    ss["zone_ok"] = zone_ok
    ss["models_probed"] = True
    return ev_ok, zone_ok


def ensure_models(which: str) -> tuple[object | None, object | None]:
    """Load a single module's model on demand (used by the module pages)."""
    device = get_device_info().device
    if which == "evidence":
        from inference.evidence_capture.loader import get_evidence_model

        return get_evidence_model(device)
    from inference.zone_violation.detector import get_zone_model

    return get_zone_model(device)


def header(current_page: str, probe_models: bool = False) -> None:
    """Global header: branding, page, offline status, device, model availability."""
    device = get_device_info()

    if probe_models:
        ev_ok, zone_ok = _load_models_silent()
    else:
        ev_ok = st.session_state.get("evidence_ok")
        zone_ok = st.session_state.get("zone_ok")
        if ev_ok is None:
            ev_ok, zone_ok = _load_models_silent()

    verified = int(ev_ok) + int(zone_ok)
    cal = get_calibration_status()

    model_status = "ok" if verified == 2 else ("warn" if verified == 1 else "err")
    model_text = f"Models {verified}/2 verified"

    device_status = "ok"
    offline = ui.pill("Offline capable", "ok")
    cal_pill = ui.pill("Uncalibrated mode" if not cal.is_calibrated else "Calibrated", 
                       "warn" if not cal.is_calibrated else "ok")

    st.markdown(
        f"""
        <div class="cva-header">
          <div class="cva-header-left">
            <div class="cva-brand-mark"><span>CVA</span></div>
            <div>
              <div class="cva-header-title">{ui.esc(config.APP_NAME)} · <span class="cva-header-page">{ui.esc(current_page)}</span></div>
              <div class="cva-header-sub">{ui.esc(config.APP_SUBTITLE)}</div>
            </div>
          </div>
          <div class="cva-status-row">
            {offline}
            {ui.pill(device.label, device_status, mono=True)}
            {ui.pill(model_text, model_status)}
            {cal_pill}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="cva-brand">
              <div class="cva-brand-mark"><span>CVA</span></div>
              <div class="cva-brand-text">
                <div class="name">CCTV Vision AI</div>
                <div class="sub">Surveillance Analysis</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="cva-tiny" style="margin-bottom:.6rem">'
            "Industrial training research, integrated into one local application."
            "</div>",
            unsafe_allow_html=True,
        )

        labels = [p[0] for p in PAGES]
        # Reconcile the radio with the page BEFORE the widget is created. A
        # navigation callback has already updated both keys; this only repairs a
        # genuinely out-of-sync pair (e.g. a page restored from an old session).
        page = _normalise_page(st.session_state.get("page", labels[0]))
        if st.session_state.get("nav_radio") != page:
            st.session_state["nav_radio"] = page

        st.radio(
            "Navigation",
            labels,
            index=labels.index(page),
            label_visibility="collapsed",
            key="nav_radio",
            on_change=_on_nav_change,
        )

        st.markdown("---")
        device = get_device_info()
        reg = load_registry()
        ev = st.session_state.get("evidence_ok")
        zo = st.session_state.get("zone_ok")
        if ev is None:
            ev = any(m.get("id") == "evidence_capture_v8" and m.get("verified")
                     for m in reg.get("models", []))
            zo = any(m.get("id") == "zone_violation_yolo" and m.get("verified")
                     for m in reg.get("models", []))

        st.markdown(
            f"""
            <div class="cva-tiny" style="line-height:1.9">
              <div>{ui.pill(device.label, "info", mono=True)}</div>
              <div style="margin-top:.35rem">{ui.pill("Module A verified" if ev else "Module A unavailable", "ok" if ev else "err")}</div>
              <div style="margin-top:.35rem">{ui.pill("Module D verified" if zo else "Module D unavailable", "ok" if zo else "err")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown(
            f'<div class="cva-tiny">v{ui.esc(config.VERSION)} · local build<br>'
            f'No cloud · no telemetry</div>',
            unsafe_allow_html=True,
        )
    return _normalise_page(st.session_state.get("page"))

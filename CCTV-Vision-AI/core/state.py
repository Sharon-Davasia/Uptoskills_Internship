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


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("page", PAGES[0][0])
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
              <div class="cva-header-title">{ui.esc(config.APP_NAME)} · <span style="color:#8adcf2">{ui.esc(current_page)}</span></div>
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
        choice = st.radio(
            "Navigation",
            labels,
            index=labels.index(st.session_state.get("page", labels[0])),
            label_visibility="collapsed",
            key="nav_radio",
        )
        st.session_state["page"] = choice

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
    return st.session_state["page"]

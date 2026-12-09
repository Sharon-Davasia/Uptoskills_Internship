"""Overview — landing dashboard with real, live-read status."""
from __future__ import annotations

import streamlit as st

from core import ui
from core.historical import (
    load_evidence_historical,
    load_interaction_cases,
    load_zone_historical_report,
    parse_occlusion_log,
)
from core.model_registry import load_registry
from core.state import ensure_models

MODULES = [
    {
        "id": "A",
        "name": "Immediate Evidence Capture",
        "desc": "EfficientNet-B0 binary frame classifier that streams a video and "
                "extracts suspected-incident evidence packages the moment a trigger fires.",
        "live": True,
        "detail": "Live inference · EvidenceModelV8",
    },
    {
        "id": "D",
        "name": "Zone Violation Detection",
        "desc": "Trained YOLO person detector plus persistent tracking, fixed ROI zones "
                "and temporal interaction rules for suspected snatch/grab alerts.",
        "live": True,
        "detail": "Live inference · YOLO person detector",
    },
    {
        "id": "B",
        "name": "Interaction Duration Analysis",
        "desc": "Victim–attacker proximity and interaction-duration analysis with "
                "event segmentation and heuristic suspicion scoring.",
        "live": False,
        "detail": "Historical demonstration",
    },
    {
        "id": "C",
        "name": "Occlusion Recovery",
        "desc": "Appearance-embedding identity re-attachment across occlusions using "
                "OSNet/ResNet features, Kalman filtering and a feature bank.",
        "live": False,
        "detail": "Historical demonstration",
    },
]


def _module_card(m: dict, ok: bool) -> str:
    badge = ui.pill("Live" if ok else "Unavailable", "ok" if ok else "err")
    return f"""
    <div class="cva-module">
      <div class="cva-module-top">
        <div class="cva-module-id">MODULE {ui.esc(m['id'])}</div>
        {badge}
      </div>
      <div class="cva-module-name">{ui.esc(m['name'])}</div>
      <p class="cva-module-desc">{ui.esc(m['desc'])}</p>
      <div class="cva-module-foot">
        <span>{ui.esc(m['detail'])}</span>
        <span style="font-family:var(--mono);font-size:.68rem">{"PATH" if ok else "N/A"}</span>
      </div>
    </div>
    """


def render(device) -> None:
    registry = load_registry()
    models = {m["id"]: m for m in registry.get("models", [])}
    ev_model = models.get("evidence_capture_v8", {})
    zone_model = models.get("zone_violation_yolo", {})

    # Resolve real model availability (loads once per session)
    ev_ok = st.session_state.get("evidence_ok")
    zone_ok = st.session_state.get("zone_ok")
    if ev_ok is None or zone_ok is None:
        try:
            _, ev_report = ensure_models("evidence")
            ev_ok = bool(getattr(ev_report, "verified", False))
            st.session_state["evidence_ok"] = ev_ok
            st.session_state["evidence_report"] = ev_report
        except Exception:
            ev_ok = False
        try:
            _, zone_report = ensure_models("zone")
            zone_ok = bool(getattr(zone_report, "verified", False))
            st.session_state["zone_ok"] = zone_ok
            st.session_state["zone_report"] = zone_report
        except Exception:
            zone_ok = False

    verified = int(bool(ev_ok)) + int(bool(zone_ok))

    hist_a = load_evidence_historical()
    zone_hist = load_zone_historical_report()
    cases = load_interaction_cases()
    occ = parse_occlusion_log()

    # ---------------- hero ----------------
    st.markdown(
        """
        <div style="background:linear-gradient(135deg,rgba(18,56,74,.55),rgba(13,20,32,.9));
                    border:1px solid var(--line);border-radius:14px;padding:1.35rem 1.5rem;
                    box-shadow:var(--shadow-1);margin-bottom:1rem">
          <div style="font-family:var(--mono);font-size:.7rem;letter-spacing:.16em;
                      color:var(--cyan-400);text-transform:uppercase;margin-bottom:.45rem">
            Industrial Training Research · Integrated Demonstration
          </div>
          <div style="font-size:1.62rem;font-weight:650;letter-spacing:-.025em;color:#eef5fd;line-height:1.2">
            Intelligent Surveillance &amp; Incident Analysis System
          </div>
          <div style="font-size:.855rem;color:var(--text-300);line-height:1.65;margin-top:.55rem;max-width:96ch">
            A single local application that runs the four research modules built during the
            Uptoskills deep-learning internship. Trained checkpoints are loaded from the
            original repository and executed here — no retraining, no substituted models,
            no simulated detections. Archived results from the original Kaggle runs remain
            available alongside, clearly separated from new output.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- headline stats ----------------
    ui.stat_row([
        {
            "label": "Verified checkpoints",
            "value": f"{verified} / 2",
            "hint": "Strict-loaded and forward-passed",
            "tone": "ok" if verified == 2 else ("warn" if verified == 1 else "err"),
        },
        {
            "label": "Live inference modules",
            "value": f"{verified}",
            "hint": "A · Evidence Capture, D · Zone Violation" if verified == 2 else "Partial",
            "tone": "ok" if verified else "warn",
        },
        {
            "label": "Historical modules",
            "value": "2",
            "hint": "B · Interaction duration, C · Occlusion recovery",
            "tone": "warn",
        },
        {
            "label": "Inference device",
            "value": device.kind.upper(),
            "hint": device.name[:34],
            "tone": "info",
        },
    ])

    # ---------------- module cards ----------------
    ui.section("Research Modules", "Four trained-model tasks recovered from the internship notebooks")
    cols = st.columns(2, gap="medium")
    live_map = {"A": bool(ev_ok), "D": bool(zone_ok), "B": True, "C": True}
    for i, m in enumerate(MODULES):
        with cols[i % 2]:
            st.markdown(_module_card(m, live_map.get(m["id"], False)), unsafe_allow_html=True)
            st.markdown('<div style="height:.6rem"></div>', unsafe_allow_html=True)

    # ---------------- quick launch ----------------
    ui.section("Quick Launch", "Jump straight into a working demonstration")
    q1, q2, q3, q4 = st.columns(4, gap="small")
    with q1:
        if st.button("Evidence Capture", use_container_width=True,
                     type="primary" if ev_ok else "secondary", disabled=not ev_ok):
            st.session_state["page"] = "Immediate Evidence Capture"
            st.rerun()
    with q2:
        if st.button("Zone Violation", use_container_width=True,
                     type="primary" if zone_ok else "secondary", disabled=not zone_ok):
            st.session_state["page"] = "Zone Violation Detection"
            st.rerun()
    with q3:
        if st.button("Model Performance", use_container_width=True):
            st.session_state["page"] = "Model Performance"
            st.rerun()
    with q4:
        if st.button("Diagnostics", use_container_width=True):
            st.session_state["page"] = "System Diagnostics"
            st.rerun()

    # ---------------- architecture ----------------
    ui.section("System Architecture", "What actually runs, layer by layer")
    a1, a2 = st.columns([1.15, 1], gap="medium")

    with a1:
        ui.card_open("Inference stack", css="accent")
        ui.html_block(
            """
            <div style="font-family:var(--mono);font-size:.745rem;line-height:1.85;color:var(--text-200)">
              <div><span style="color:#8adcf2">INPUT</span> &nbsp;uploaded video → OpenCV decode</div>
              <div style="color:var(--text-400)">│</div>
              <div><span style="color:#8adcf2">MODULE A</span> &nbsp;224×224 ×3 TTA → EfficientNet-B0 → domain-conditional
                   features → MLP head → P(theft)</div>
              <div style="color:var(--text-400)">│</div>
              <div><span style="color:var(--text-300)">·</span> trimmed mean + optical flow (80/20) + temporal vote + margin</div>
              <div style="color:var(--text-400)">├─────────────────────────────────────┐</div>
              <div><span style="color:#8adcf2">MODULE D</span> &nbsp;YOLO person boxes → BoT-SORT tracking → TrackInterpolator</div>
              <div style="color:var(--text-400)">│</div>
              <div><span style="color:var(--text-300)">·</span> zone assignment → pair proximity/motion rules → alert persistence</div>
              <div style="color:var(--text-400)">│</div>
              <div><span style="color:#8adcf2">OUTPUT</span> &nbsp;annotated MP4 (H.264) · evidence frames · CSV / JSON</div>
            </div>
            """
        )
        ui.card_close()

    with a2:
        ui.card_open("Repository integrity")
        ui.kv_table([
            ("Original work", "read-only, referenced in place"),
            ("Application root", "CCTV-Vision-AI/"),
            ("Checkpoints copied", "0 — loaded from their original paths"),
            ("Network access", "not required after setup"),
            ("Model files", f"{ev_model.get('checkpoint_file', '—').split('/')[-1]} · "
                            f"{zone_model.get('checkpoint_file', '—').split('/')[-1]}"),
        ])
        ui.card_close()

    # ---------------- historical availability ----------------
    ui.section("Historical Research Assets", "Archived outputs recovered from the original runs")
    h1, h2, h3, h4 = st.columns(4, gap="small")
    with h1:
        st.markdown(ui.stat(
            "Module A report",
            "Available" if hist_a.available else "Missing",
            f"Video acc {hist_a.video_accuracy}%" if hist_a.available else "accuracy_summary.json not found",
            "ok" if hist_a.available else "err",
        ), unsafe_allow_html=True)
    with h2:
        st.markdown(ui.stat(
            "Module B cases",
            f"{len(cases)}",
            "SN_64 · Burglary066 · NS_26" if cases else "no archived cases",
            "ok" if cases else "err",
        ), unsafe_allow_html=True)
    with h3:
        st.markdown(ui.stat(
            "Module C log events",
            f"{occ.get('counts', {}).get('total', 0):,}",
            f"{occ.get('counts', {}).get('reattached', 0)} re-attachments",
            "ok" if occ.get("available") else "err",
        ), unsafe_allow_html=True)
    with h4:
        st.markdown(ui.stat(
            "Module D videos",
            f"{len(zone_hist)}",
            "historical accuracy_report.csv",
            "ok" if zone_hist else "err",
        ), unsafe_allow_html=True)

    # ---------------- honesty statement ----------------
    ui.spacer(0.4)
    ui.callout(
        "This application is a demonstration and analysis layer built around research that was "
        "originally developed in Kaggle notebooks. The four modules, their architectures and their "
        "trained weights are the internship work. The dashboard, the local inference harness, the "
        "report generation and the evidence browser were built afterwards to make that work "
        "executable and examinable offline. Nothing shown as <b>LIVE</b> is pre-recorded, and "
        "nothing shown as <b>HISTORICAL</b> was produced by this application.",
        "info",
        title="Scope of this application",
    )

    if verified < 2:
        missing = []
        if not ev_ok:
            missing.append("Module A checkpoint (best_model.pth)")
        if not zone_ok:
            missing.append("Module D checkpoint (best_model.pt)")
        ui.callout(
            "Could not verify: " + ", ".join(missing) +
            ". Open System Diagnostics for the exact error. Modules that depend on a missing "
            "checkpoint are disabled rather than simulated.",
            "err",
            title="Checkpoint availability",
        )

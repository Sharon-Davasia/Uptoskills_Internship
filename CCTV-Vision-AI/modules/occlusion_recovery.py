"""Module C — Occlusion Recovery & Identity Re-Attachment (historical demonstration)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, theme, ui
from core.historical import parse_occlusion_log

ARCHITECTURE = [
    ("Detection", "YOLO person detector at conf 0.10, imgsz 1280 — deliberately loose so "
                  "partially occluded people are still found."),
    ("Appearance embedding", "OSNet (torchreid) preferred; ResNet50 fallback. Crops are "
                             "quality-filtered before embedding."),
    ("Motion model", "Kalman filter per track plus IoU gating for short gaps."),
    ("Stage 1 association", "IoU gate 0.7 and cosine similarity ≥ 0.45, accepted at "
                            "cost ≤ 0.35 with an appearance weight of λ=0.5."),
    ("Stage 2 recovery", "After a track is lost, candidate re-attachment uses similarity "
                         "thresholds 0.62 (OSNet) / 0.48 (ResNet) with a 0.05 margin and an "
                         "EMA-smoothed descriptor (α=0.4)."),
    ("Constraints", "MAX_AGE 90 frames, LONG_TTL 300, N_INIT 3, max re-attach distance 260 px, "
                    "max motion mismatch 180."),
    ("Feature memory", "A bank of up to 20 descriptors per identity keeps the appearance "
                       "signature stable across long occlusions."),
]

EVENT_COLOR = {"reattached": theme.SUCCESS, "lost": theme.WARNING, "new_id": theme.SERIES[1], "other": theme.SERIES[5]}


def _event_timeline(events: list[dict], max_events: int = 800) -> go.Figure:
    fig = go.Figure()
    if not events:
        fig.add_annotation(text="no parseable events", showarrow=False,
                           font=dict(color="#93a3b8"))
    shown = events[:max_events]
    for kind, label in (("reattached", "re-attached"), ("lost", "track lost"), ("new_id", "new global ID")):
        pts = [e for e in shown if e["kind"] == kind]
        if pts:
            fig.add_trace(go.Scatter(
                x=[e["frame"] for e in pts],
                y=[e.get("global_id") if e.get("global_id") is not None else -1 for e in pts],
                mode="markers", name=label,
                marker=dict(size=6, color=EVENT_COLOR[kind], symbol="circle"),
                text=[e["message"][:70] for e in pts],
                hovertemplate="frame %{x}<br>global ID %{y}<br>%{text}<extra></extra>",
            ))
    fig.update_layout(
        template="plotly_white", height=320, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis=dict(title="frame", gridcolor=theme.GRID),
        yaxis=dict(title="global identity ID", gridcolor=theme.GRID),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT),
    )
    return fig


def _event_histogram(events: list[dict], bins: int = 40) -> go.Figure:
    frames = [e["frame"] for e in events]
    fig = go.Figure()
    if frames:
        fig.add_trace(go.Histogram(x=frames, nbinsx=bins, marker_color=theme.ACCENT, opacity=0.85))
    fig.update_layout(
        template="plotly_white", height=230, margin=dict(l=8, r=8, t=10, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis=dict(title="frame", gridcolor=theme.GRID),
        yaxis=dict(title="events", gridcolor=theme.GRID),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT), showlegend=False,
    )
    return fig


def render(device) -> None:
    ui.page_title(
        "Occlusion Recovery",
        "Module C · appearance-based identity re-attachment · archived research demonstration",
    )

    ui.html_block(ui.pill_row([
        ("Mode: historical", "warn"),
        ("Execution: not live", "warn"),
        ("Source: Task3 tracker pipeline (YOLO + OSNet/ResNet50 ReID)", "info"),
    ]))

    data = parse_occlusion_log()
    counts = data.get("counts", {})
    events = data.get("events", [])

    ui.stat_row([
        {"label": "Log events parsed", "value": f"{counts.get('total', 0):,}",
         "hint": f"from {counts.get('lines_scanned', 0):,} log lines", "tone": "info"},
        {"label": "Identities re-attached", "value": f"{counts.get('reattached', 0):,}",
         "hint": "track recovered after occlusion", "tone": "ok"},
        {"label": "Tracks lost", "value": f"{counts.get('lost', 0):,}",
         "hint": "no match within MAX_AGE", "tone": "warn"},
        {"label": "New global IDs", "value": f"{counts.get('new_id', 0):,}",
         "hint": "identity created", "tone": ""},
        {"label": "Source log", "value": "present" if data.get("available") else "missing",
         "hint": Path(config.TASK3_LOG).name, "tone": "ok" if data.get("available") else "err"},
    ])

    ui.callout(
        "These numbers are parsed directly from <span class='cva-mono'>"
        f"{ui.esc(Path(config.TASK3_LOG).name)}</span>, produced by the original Task 3 run. "
        "No tracker executes on this page. Global IDs are temporary within-video identifiers "
        "assigned by the tracker — they are not real-world identities and carry no biometric "
        "meaning.",
        "warn", title="Historical module",
    )

    # ---------- video ----------
    ui.section("Tracking output")
    vcol, icol = st.columns([1.45, 1], gap="medium")
    with vcol:
        if Path(config.TASK3_VIDEO).exists():
            mb = Path(config.TASK3_VIDEO).stat().st_size / 1e6
            ui.video_player(config.TASK3_VIDEO, key="occl_video",
                            caption=f"Reference footage · {ui.media_note(config.TASK3_VIDEO)}")
            st.markdown(
                f'<div class="cva-tiny">{ui.esc(Path(config.TASK3_VIDEO).name)} · {mb:.0f} MB · '
                f'annotated output of the original Task 3 pipeline (overlays are baked in)</div>',
                unsafe_allow_html=True,
            )
    with icol:
        ui.card_open("Run metadata")
        ui.kv_table([
            ("Annotated output", Path(config.TASK3_VIDEO).name),
            ("Recovery log", Path(config.TASK3_LOG).name),
            ("Source pipeline", Path(config.TASK3_SOURCE).name),
            ("ReID backend", "OSNet preferred · ResNet50 fallback"),
            ("Detector", "YOLO, imgsz 1280, conf 0.10"),
            ("Log lines", f"{counts.get('lines_scanned', 0):,}"),
        ])
        st.download_button(
            "Recovery log (full)", Path(config.TASK3_LOG).read_bytes(),
            Path(config.TASK3_LOG).name, use_container_width=True, key="oc_dl_log",
        ) if Path(config.TASK3_LOG).exists() else None
        ui.card_close()

    # ---------- event analysis ----------
    ui.section("Recovery events", "Parsed from the actual log — no synthetic events")
    c1, c2 = st.columns([1.35, 1], gap="medium")
    with c1:
        ui.card_open("Event timeline", note="Global ID against frame number" +
                     (f" · first {min(800, len(events))} events" if len(events) > 800 else ""))
        st.plotly_chart(_event_timeline(events), use_container_width=True,
                        config={"displayModeBar": False})
        ui.card_close()
    with c2:
        ui.card_open("Event density")
        st.plotly_chart(_event_histogram(events), use_container_width=True,
                        config={"displayModeBar": False})
        ui.card_close()

    if events:
        ui.section("Event browser", "Search the parsed events")
        f1, f2 = st.columns([1, 2], gap="small")
        with f1:
            kind_filter = st.selectbox("Filter by type",
                                       ["all", "reattached", "lost", "new_id"],
                                       key="oc_kind")
        with f2:
            query = st.text_input("Search log text (e.g. a global ID)", key="oc_q")

        filtered = events
        if kind_filter != "all":
            filtered = [e for e in filtered if e["kind"] == kind_filter]
        if query.strip():
            q = query.strip().lower()
            filtered = [e for e in filtered if q in e["message"].lower()]

        st.markdown(f'<div class="cva-tiny">{len(filtered):,} matching events</div>',
                    unsafe_allow_html=True)
        df = pd.DataFrame([{
            "frame": e["frame"],
            "type": e["kind"],
            "global_id": e.get("global_id"),
            "tracker_id": e.get("tracker_id"),
            "message": e["message"],
        } for e in filtered[:2000]])
        st.dataframe(df, use_container_width=True, height=300)
        if filtered:
            st.download_button(
                "Filtered events CSV",
                df.to_csv(index=False).encode("utf-8"),
                "occlusion_events_filtered.csv", use_container_width=False, key="oc_dl_filt",
            )

        reattach = [e for e in events if e["kind"] == "reattached"]
        if reattach:
            with st.expander(f"All {len(reattach)} re-attachment records"):
                st.code("\n".join(
                    f"frame={e['frame']:>6}: {e['message']}" for e in reattach[:400]
                ), language="text")

    # ---------- architecture ----------
    ui.section("Recovery architecture", "Recovered from CODE..txt")
    for i, (name, desc) in enumerate(ARCHITECTURE, 1):
        st.markdown(
            f'<div style="display:flex;gap:.7rem;margin-bottom:.5rem">'
            f'<div style="font-family:var(--mono);font-size:.7rem;color:var(--accent);'
            f'min-width:1.5rem">{i:02d}</div>'
            f'<div><div style="font-size:.82rem;color:var(--text);font-weight:550">{ui.esc(name)}</div>'
            f'<div class="cva-tiny">{ui.esc(desc)}</div></div></div>',
            unsafe_allow_html=True,
        )

    ui.callout(
        "No recognised evaluation metrics ship with Module C — there is no ground-truth "
        "identity file, so re-attachment precision/recall cannot be computed. Only event "
        "counts and the log itself are available, and that is exactly what is shown. None "
        "are invented here.",
        "warn", title="What is not available",
    )
    ui.callout(
        "Live execution is not enabled. The original pipeline depends on a COCO YOLO weight "
        "downloaded at run time plus torchreid, and neither is bundled with the repository. "
        "Re-running it with a substituted detector or embedder would not be the same "
        "experiment, so the module is presented as an archived demonstration.",
        "info", title="Why this module is historical",
    )

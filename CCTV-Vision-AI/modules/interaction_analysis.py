"""Module B — Victim–Attacker Interaction Duration Analysis (historical demonstration)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, theme, ui
from core.paths import human_size
from core.historical import (
    interaction_case_metrics,
    load_interaction_batch_summary,
    load_interaction_cases,
    nan_only,
)

METHOD_STEPS = [
    ("Person detection", "YOLOv8n at conf 0.25, class 0 (person)."),
    ("Tracking", "Ultralytics BoT-SORT/ByteTrack persistent IDs across frames."),
    ("Normalised proximity", "Centre distance divided by frame height "
                             "(NORM_MODE='frame_height'), scale-invariant across resolutions."),
    ("Close/far smoothing", "5-frame window with a 0.6 majority ratio to suppress flicker."),
    ("Event segmentation", "A contiguous close-proximity run becomes an interaction event; "
                           "ends after 4 grace frames of separation."),
    ("Feature extraction", "Duration, mean normalised distance, approach speed, "
                           "separation speed, motion energy."),
    ("Heuristic suspicion score", "0.30·approach + 0.30·separation + 0.20·motion + "
                                  "0.20·short_duration, thresholded at 0.62."),
    ("Reporting", "Event CSV, frame-level CSV, metrics JSON, annotated video, timeline TXT."),
]


def _duration_chart(case) -> go.Figure:
    fig = go.Figure()
    if not case.events:
        fig.add_annotation(text="no events in this case", showarrow=False,
                           font=dict(color="#93a3b8"))
    else:
        labels = [f"E{e.get('event_id', i + 1)}" for i, e in enumerate(case.events)]
        durs = [float(e.get("duration_sec") or 0) for e in case.events]
        scores = [float(e.get("max_suspicion_score") or 0) for e in case.events]
        fig.add_trace(go.Bar(
            x=labels, y=durs, name="duration (s)",
            marker_color=[theme.ERROR if s >= 0.62 else theme.SERIES[1] for s in scores],
            text=[f"{d:.2f}s" for d in durs], textposition="outside",
            hovertemplate="%{x}<br>duration %{y:.2f}s<extra></extra>",
        ))
        fig.add_hline(y=config.__dict__.get("TASK2_SUSPICIOUS_DURATION", 1.6),
                      line=dict(color=theme.WARNING, dash="dash", width=1.2),
                      annotation_text="1.6s suspicious-duration reference",
                      annotation_font=dict(size=9, color=theme.WARNING))
    fig.update_layout(
        template="plotly_white", height=280, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        yaxis=dict(title="interaction duration (s)", gridcolor=theme.GRID),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT), showlegend=False,
    )
    return fig


def _proximity_chart(case) -> go.Figure:
    fig = go.Figure()
    df = pd.DataFrame(case.frames) if case.frames else pd.DataFrame()
    if df.empty:
        fig.add_annotation(text="no frame-level report", showarrow=False,
                           font=dict(color="#93a3b8"))
    else:
        xcol = next((c for c in ("frame", "frame_index", "frame_id") if c in df.columns), None)
        ycol = next((c for c in ("normalized_distance", "avg_normalized_distance",
                                 "distance", "min_distance") if c in df.columns), None)
        if xcol and ycol:
            y = pd.to_numeric(df[ycol], errors="coerce")
            fig.add_trace(go.Scatter(
                x=df[xcol], y=y, mode="lines", line=dict(color=theme.ACCENT, width=1.2),
                hovertemplate="frame %{x}<br>norm dist %{y:.3f}<extra></extra>",
            ))
            fig.add_hline(y=0.12, line=dict(color=theme.WARNING, dash="dash", width=1.1),
                          annotation_text="proximity threshold 0.12",
                          annotation_font=dict(size=9, color=theme.WARNING))
        else:
            fig.add_annotation(text=f"available columns: {', '.join(df.columns[:8])}",
                               showarrow=False, font=dict(color="#93a3b8", size=10))
    fig.update_layout(
        template="plotly_white", height=280, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis=dict(title="frame", gridcolor=theme.GRID),
        yaxis=dict(title="normalised distance", gridcolor=theme.GRID),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT), showlegend=False,
    )
    return fig


def render(device) -> None:
    ui.page_title(
        "Interaction Duration Analysis",
        "Module B · victim–attacker proximity & duration · archived research demonstration",
    )

    ui.html_block(ui.pill_row([
        ("Mode: historical", "warn"),
        ("Execution: not live", "warn"),
        ("Source: Task2 pipeline (YOLOv8n + tracking)", "info"),
    ]))

    cases = load_interaction_cases()
    if not cases:
        ui.callout(
            "No archived Module B cases were found in the repository. The expected "
            "directories are SN_64, Burglary066 and NS_26 under "
            "TASK-2 T_ID26_Victim_Attacker_Interaction_Duration_Analysis/.",
            "err", title="Archived cases missing",
        )
        return

    ui.callout(
        "These results were produced by the original Task 2 pipeline during the internship "
        "and archived with the repository. Nothing on this page runs a model now. "
        "The annotated videos already contain the original overlays — they are outputs, "
        "not raw source footage.",
        "warn", title="Historical module",
    )

    # ---------- case selection ----------
    key = st.selectbox(
        "Archived case",
        list(cases.keys()),
        format_func=lambda k: f"{k}  ·  {len(cases[k].events)} event(s)",
        key="ia_case",
    )
    case = cases[key]

    ev_count = len(case.events)
    susp = [e for e in case.events
            if not nan_only(e.get("max_suspicion_score"))
            and float(e.get("max_suspicion_score") or 0) >= 0.62]
    durations = [float(e.get("duration_sec") or 0) for e in case.events if not nan_only(e.get("duration_sec"))]

    ui.stat_row([
        {"label": "Interaction events", "value": str(ev_count),
         "hint": "contiguous proximity segments", "tone": "info"},
        {"label": "Above 0.62 score", "value": str(len(susp)),
         "hint": "heuristic suspicion threshold", "tone": "err" if susp else "ok"},
        {"label": "Mean duration", "value": f"{sum(durations)/len(durations):.2f}s" if durations else "—",
         "hint": "across all events", "tone": ""},
        {"label": "Longest", "value": f"{max(durations):.2f}s" if durations else "—",
         "hint": "", "tone": ""},
        {"label": "Frame report", "value": f"{len(case.frames):,}",
         "hint": "rows in frame-level CSV", "tone": ""},
    ])

    # ---------- video ----------
    ui.section("Annotated research output")
    vcol, mcol = st.columns([1.4, 1], gap="medium")
    with vcol:
        if case.video and Path(case.video).exists():
            size_mb = Path(case.video).stat().st_size / 1e6
            if size_mb > 60:
                st.markdown(
                    f'<div class="cva-callout info"><span class="ttl">Large file</span>'
                    f'{Path(case.video).name} is {size_mb:.0f} MB. If inline playback stutters, '
                    f'download it and play locally.</div>',
                    unsafe_allow_html=True,
                )
            ui.video_player(case.video, key=f"ia_video_{case.key}",
                            caption=f"{case.key} · {ui.media_note(case.video)}")
            st.markdown(
                f'<div class="cva-tiny">{ui.esc(Path(case.video).name)} · {size_mb:.1f} MB · '
                f'annotated output of the original pipeline</div>',
                unsafe_allow_html=True,
            )
        else:
            ui.callout("Annotated video not found for this case.", "err")
    with mcol:
        ui.card_open("Case artefacts")
        artefacts = [
            ("Annotated video", case.video),
            ("Event report CSV", case.events_csv),
            ("Frame report CSV", case.frames_csv),
            ("Metrics JSON", case.metrics_json),
            ("Timeline TXT", case.timeline_txt),
        ]
        rows = [(n, "present" if p and Path(p).exists() else "missing") for n, p in artefacts]
        ui.kv_table(rows)
        ui.spacer(0.3)
        for name, path in artefacts:
            if path and Path(path).exists() and Path(path).suffix in (".csv", ".json", ".txt"):
                p = Path(path)
                st.download_button(
                    f"{name} · {human_size(p.stat().st_size)}",
                    p.read_bytes(), p.name, use_container_width=True,
                    key=f"ia_dl_{key}_{p.name}",
                )
        ui.card_close()

    # ---------- descriptive metrics computed from the archived reports ----------
    # The original page showed the six keys of metrics_summary.json, which are all
    # NaN because no ground-truth CSV was ever supplied — six empty cards that told
    # an examiner nothing. These six are computed from the event and frame CSVs that
    # genuinely exist.
    dm = interaction_case_metrics(case)
    ui.section("Measured from the archived reports",
               "Descriptive statistics — computed from the CSVs on disk, not scored "
               "against ground truth")
    ui.stat_row([
        {"label": "Interaction events", "value": f"{dm['events']:,}",
         "hint": "contiguous close-proximity segments", "tone": "info"},
        {"label": "Mean interaction duration",
         "value": f"{dm['mean_duration_sec']:.2f}s" if dm["mean_duration_sec"] is not None else "—",
         "hint": "across every recorded event", "tone": ""},
        {"label": "Longest interaction",
         "value": f"{dm['longest_duration_sec']:.2f}s" if dm["longest_duration_sec"] is not None else "—",
         "hint": "single longest event", "tone": ""},
        {"label": "High-suspicion events", "value": f"{dm['high_suspicion_events']:,}",
         "hint": f"score ≥ {dm['high_suspicion_threshold']:.2f} (peak "
                 f"{dm['max_suspicion_score']:.2f})" if dm["max_suspicion_score"] is not None
                 else f"score ≥ {dm['high_suspicion_threshold']:.2f}",
         "tone": "err" if dm["high_suspicion_events"] else "ok"},
        {"label": "Frame-report records", "value": f"{dm['frame_records']:,}",
         "hint": (f"spanning {dm['frame_report_span_sec']:.1f}s of source"
                  if dm["frame_report_span_sec"] is not None else "rows in frame CSV"),
         "tone": ""},
        {"label": "Ground truth",
         "value": "available" if dm["ground_truth_available"] else "not available",
         "hint": ("a GT CSV was supplied" if dm["ground_truth_available"]
                  else "no GT CSV — supervised metrics cannot exist"),
         "tone": "ok" if dm["ground_truth_available"] else "warn"},
    ])

    with st.expander("Evaluation details — why no precision / recall / F1 / accuracy / MAE"):
        st.markdown(
            "The original Task 2 pipeline computed **precision, recall, F1, event "
            "accuracy and duration MAE only when a ground-truth CSV was supplied**. "
            "`gt_csv_used` is `null` in every archived metrics file, so the original "
            "run left all five as `NaN`. They are reproduced below exactly as "
            "recorded — as *unavailable*, not as zero and not as a score."
        )
        if case.metrics:
            rows = []
            for k, v in case.metrics.items():
                if k == "gt_csv_used":
                    rows.append(("gt_csv_used", str(v) if v is not None else "null"))
                    continue
                rows.append((k, "unavailable (NaN)" if nan_only(v)
                             else f"{float(v):.4f}" if isinstance(v, (int, float)) else str(v)))
            ui.kv_table(rows)
        else:
            st.write("No metrics JSON found for this case.")
        st.markdown(
            '<div class="cva-tiny">Supervised scores cannot be recovered for these '
            'cases: no per-event ground-truth file exists in the repository, and '
            'computing them from unlabelled data would be fabrication. The '
            'descriptive statistics above are the honest substitute.</div>',
            unsafe_allow_html=True,
        )

    # ---------- charts ----------
    ui.section("Analysis")
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        ui.card_open("Interaction durations", note="Red bars exceeded the 0.62 suspicion score")
        st.plotly_chart(_duration_chart(case), use_container_width=True,
                        config={"displayModeBar": False})
        ui.card_close()
    with g2:
        ui.card_open("Pairwise proximity over time", note="Normalised by frame height")
        st.plotly_chart(_proximity_chart(case), use_container_width=True,
                        config={"displayModeBar": False})
        ui.card_close()

    # ---------- event table ----------
    ui.section("Interaction events", "Exactly as recorded in the archived event report")
    if case.events:
        df = pd.DataFrame(case.events)
        show = [c for c in ("event_id", "victim_id", "attacker_id", "start_frame", "end_frame",
                            "start_time_sec", "duration_sec", "avg_normalized_distance",
                            "max_approach_speed", "max_separation_speed", "avg_motion_energy",
                            "max_suspicion_score", "event_label") if c in df.columns]
        st.dataframe(df[show], use_container_width=True, height=240)
        st.markdown(
            '<div class="cva-tiny">track IDs are temporary within-video identifiers assigned '
            'by the tracker — they are not real-world identities. "victim"/"attacker" are '
            'assigned by track order in the pair, not recognised by the network.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.write("No events recorded for this case.")

    if case.timeline:
        with st.expander("Archived timeline text"):
            st.code("\n".join(case.timeline[:60]), language="text")

    # ---------- methodology ----------
    ui.section("Methodology", "Recovered from Task2_Main_Finalised_Pipleine_Code.txt")
    for i, (name, desc) in enumerate(METHOD_STEPS, 1):
        st.markdown(
            f'<div style="display:flex;gap:.7rem;margin-bottom:.45rem">'
            f'<div style="font-family:var(--mono);font-size:.7rem;color:var(--accent);'
            f'min-width:1.5rem">{i:02d}</div>'
            f'<div><div style="font-size:.82rem;color:var(--text);font-weight:550">{ui.esc(name)}</div>'
            f'<div class="cva-tiny">{ui.esc(desc)}</div></div></div>',
            unsafe_allow_html=True,
        )

    ui.callout(
        "Live inference for Module B is not enabled. The original pipeline expects a "
        "<b>generic YOLOv8n</b> COCO checkpoint that was downloaded from Ultralytics at run "
        "time; no such local weight ships with the repository, and substituting a different "
        "detector would misrepresent the original task. The archived results are therefore "
        "presented as a complete historical demonstration.",
        "info", title="Why this module is historical",
    )

    # ---------- batch summary ----------
    batch = load_interaction_batch_summary()
    if batch:
        with st.expander(f"Batch run summary from the original session ({len(batch)} rows)"):
            st.dataframe(pd.DataFrame(batch), use_container_width=True, height=280)

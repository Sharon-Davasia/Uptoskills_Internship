"""Module D — Zone Violation Detection (live inference)."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, theme, ui
from core.historical import load_zone_historical_report
from core.paths import new_run_dir
from core.state import ensure_models
from core.video_utils import probe_video
from inference.zone_violation.pipeline import run_zone_detection
from inference.zone_violation.zone_manager import overlaps


def _video_choices() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for label, path in (
        ("Occlusion tracking output (1920×1080, 20s)", config.TASK3_VIDEO),
        ("SN_64 interaction analysis (3840×2160, 20s)", config.TASK2_CASES["SN_64"] / "SN_64_annotated.mp4"),
        ("Burglary066 interaction analysis", config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4"),
    ):
        if Path(path).exists():
            mb = Path(path).stat().st_size / 1e6
            out[f"{label} — {mb:.0f} MB"] = Path(path)
    return out


def _alert_timeline(res) -> go.Figure:
    fig = go.Figure()
    if not res.alerts:
        fig.add_annotation(text="no alerts fired", showarrow=False,
                           font=dict(color="#93a3b8", size=12))
    for trigger, colour in (("bike", theme.WARNING), ("grab_run", theme.ERROR)):
        pts = [a for a in res.alerts if a["trigger"] == trigger]
        if pts:
            fig.add_trace(go.Scatter(
                x=[a["timestamp"] for a in pts],
                y=[a["confidence"] for a in pts],
                mode="markers", name=trigger,
                marker=dict(size=9, color=colour, symbol="diamond",
                            line=dict(width=1, color=theme.BORDER)),
                customdata=[[a["victim_id"], a["suspect_id"], a["distance_px"]] for a in pts],
                hovertemplate=("t=%{x:.2f}s<br>conf=%{y:.2f}<br>"
                               "pair %{customdata[0]}→%{customdata[1]}<br>"
                               "dist %{customdata[2]}px<extra></extra>"),
            ))
    for g in res.grouped_incidents:
        fig.add_vrect(x0=g["start_time_sec"], x1=g["end_time_sec"],
                      fillcolor="rgba(180,35,50,0.10)", line_width=0)
    fig.update_layout(
        template="plotly_white", height=280, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis=dict(title="source time (s)", gridcolor=theme.GRID),
        yaxis=dict(title="pair confidence", range=[0, 1.05],
                   gridcolor=theme.GRID),
        legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10)),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT),
    )
    return fig


def _zone_occupancy_chart(res) -> go.Figure:
    z = res.zone_occupancy
    labels = ["ENTRY", "CENTER", "EXIT", "UNKNOWN"]
    vals = [z.get(k, 0) for k in labels]
    fig = go.Figure(go.Bar(
        x=labels, y=vals,
        marker_color=[theme.SUCCESS, theme.SERIES[1], theme.ERROR, theme.SERIES[5]],
        text=vals, textposition="outside",
    ))
    fig.update_layout(
        template="plotly_white", height=230, margin=dict(l=8, r=8, t=10, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        yaxis=dict(title="track-frame assignments", gridcolor=theme.GRID),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT), showlegend=False,
    )
    return fig


def render(device_info) -> None:
    # `device_info` is core.device_manager.DeviceInfo; the torch device lives on .device.
    device = getattr(device_info, "device", device_info)
    ui.page_title(
        "Zone Violation Detection",
        "Module D · trained YOLO person detector + tracking + fixed ROI zones + temporal rules",
    )

    model = st.session_state.get("zone_model")
    report = st.session_state.get("zone_report")
    if model is None or report is None:
        with st.spinner("Loading YOLO checkpoint…"):
            model, report = ensure_models("zone")
        st.session_state["zone_model"] = model
        st.session_state["zone_report"] = report

    verified = bool(getattr(report, "verified", False))
    meta = getattr(report, "to_dict", lambda: {})() if report is not None else {}

    ui.html_block(ui.pill_row([
        (f"Checkpoint {'verified' if verified else 'FAILED'}", "ok" if verified else "err"),
        (f"{meta.get('model_class', 'YOLO')} · {meta.get('num_classes', 0)} class", "info"),
        ("class 0 = person" if meta.get("person_class_is_zero") else "class 0 mismatch",
         "ok" if meta.get("person_class_is_zero") else "err"),
        (f"{meta.get('params', 0):,} parameters", "info"),
        (device_info.label, "info"),
        ("Heuristic rules (not a classifier)", "warn"),
    ]))

    if not verified:
        ui.callout(
            "The Module D checkpoint could not be verified. Detection is disabled rather "
            "than simulated. See System Diagnostics for details.",
            "err", title="Checkpoint unavailable",
        )
        with st.expander("Verification detail"):
            ui.kv_table([
                ("Path", meta.get("path", "—")),
                ("Task", meta.get("task", "—")),
                ("Classes", str(meta.get("class_names", {}))),
                ("Forward pass", str(meta.get("forward_ok"))),
                ("Errors", "; ".join(meta.get("errors", [])) or "none"),
            ])
        return

    ui.callout(
        "What the network does: detects <b>persons</b> only (single-class model, "
        "mAP50 0.965 on its own validation split). What the rules do: assign each tracked "
        "person to a fixed ENTRY/CENTER/EXIT band, watch pairwise distance and pixel motion, "
        "and raise a suspected-interaction alert. The <b>victim</b> and <b>suspect</b> labels "
        "are positions in a heuristic pair — they are not identities and not a crime "
        "classification.",
        "info", title="What is neural and what is heuristic",
    )

    # ---------- input ----------
    ui.section("Input")
    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        uploaded = st.file_uploader(
            "Upload a video", type=["mp4", "avi", "mov", "mkv"], key="zv_upload",
            help="Processed locally. Uploads stay on this machine.",
        )
        choices = _video_choices()
        pick = st.selectbox("…or use a repository video", ["(none)"] + list(choices.keys()),
                            key="zv_pick")
    with right:
        conf = st.slider("Detection confidence", 0.05, 0.90, config.ZONE_CONFIDENCE, 0.05,
                         key="zv_conf")
        iou = st.slider("NMS IoU", 0.30, 0.95, config.ZONE_IOU, 0.05, key="zv_iou")
        stride = st.selectbox(
            "Frame stride", [1, 2, 3, 4], index=0, key="zv_stride",
            help="Run the network every Nth frame — faster on CPU, output keeps every source "
                 "frame. IMPORTANT: the temporal rules are expressed in frames, so striding "
                 "also stretches them. The 15-frame pair-history window and 60-frame alert "
                 "hold span N× more source time, and the pixel-speed triggers compare motion "
                 "over N× the real interval. Brief 1–12 frame in-zone visits can be missed "
                 "entirely, and alert counts are not comparable with stride 1. Use stride 1 "
                 "for results you intend to compare with the original pipeline.",
        )
        max_w = st.selectbox(
            "Processing width", [640, 960, 1280], index=1, key="zv_width",
            help="Frames are downscaled for annotation/encoding only. YOLO still runs at imgsz 640.",
        )
        max_frames = st.number_input("Frame limit (0 = full)", 0, 100000, 0, 100, key="zv_maxf")

    if int(stride) > 1:
        ui.callout(
            f"Frame stride {int(stride)} is active. This changes <b>temporal semantics</b>, "
            f"not just speed: the {config.ZONE_TEMPORAL_WINDOW}-frame pair window becomes "
            f"~{config.ZONE_TEMPORAL_WINDOW * int(stride)} source frames, the "
            f"{config.ZONE_ALERT_HOLD_FRAMES}-frame alert hold becomes "
            f"~{config.ZONE_ALERT_HOLD_FRAMES * int(stride)} source frames, and pixel-speed "
            f"triggers compare motion across {int(stride)}× the real interval. Short in-zone "
            f"visits can be missed and alert counts are not comparable with stride 1. "
            f"Switch to stride 1 for results meant to match the original pipeline.",
            "warn", title="Stride alters the alert rules",
        )

    source = None
    if uploaded is not None:
        up_dir = Path(st.session_state["upload_dir"])
        up_dir.mkdir(parents=True, exist_ok=True)
        dest = up_dir / f"{int(time.time())}_{Path(uploaded.name).name}"
        dest.write_bytes(uploaded.getbuffer())
        source = dest
    elif pick != "(none)":
        source = choices[pick]

    if source is None:
        ui.callout(
            "Select a video. No raw unannotated footage ships with this repository — every "
            "available clip already carries overlays from the original run. Zone detection on "
            "such a clip is still real inference on real pixels; it simply draws a second set "
            "of boxes over the existing ones.",
            "info", title="No input selected",
        )
        return

    vmeta = probe_video(source)
    m1, m2, m3, m4 = st.columns(4, gap="small")
    with m1:
        st.markdown(ui.stat("Resolution", f"{vmeta.width}×{vmeta.height}"), unsafe_allow_html=True)
    with m2:
        st.markdown(ui.stat("Frame rate", f"{vmeta.fps:.1f} fps"), unsafe_allow_html=True)
    with m3:
        st.markdown(ui.stat("Frames", f"{vmeta.frame_count:,}"), unsafe_allow_html=True)
    with m4:
        st.markdown(ui.stat("Duration", f"{vmeta.duration_sec:.1f} s"), unsafe_allow_html=True)

    if not vmeta.ok:
        ui.callout(f"Cannot decode this file: {vmeta.error}", "err", title="Invalid video")
        return

    ui.video_player(source, key="zone_input",
                    caption=f"Input preview · {Path(str(source)).name} · {ui.media_note(source)}")

    with st.expander("Zone geometry & rule thresholds (from the original script)"):
        zc = st.columns(3, gap="small")
        for i, z in enumerate(config.ZONE_ROI):
            with zc[i]:
                st.markdown(
                    ui.stat(z["name"], f"{z['x1']:.2f} – {z['x2']:.2f}",
                            "fraction of frame width, full height"),
                    unsafe_allow_html=True,
                )
        for o in overlaps():
            st.markdown(f'<div class="cva-tiny">· {ui.esc(o)}</div>', unsafe_allow_html=True)
        ui.kv_table([
            ("Zone radius scale", config.ZONE_SCALE),
            ("Temporal window", f"{config.ZONE_TEMPORAL_WINDOW} frames"),
            ("Alert hold", f"{config.ZONE_ALERT_HOLD_FRAMES} frames"),
            ("Confidence EMA α", config.ZONE_CONF_EMA_ALPHA),
            ("Interpolation max gap", f"{config.ZONE_INTERP_MAX_GAP} frames"),
            ("bike rule", "in-zone ≤12 frames, speed >7 px, approach >1.5 px"),
            ("grab_run rule", "just exited zone, speed >12 px, 2–12 window hits"),
        ])

    run_col, _ = st.columns([1, 3])
    with run_col:
        run = st.button("Run Detection", type="primary", use_container_width=True, key="zv_run")

    if run:
        st.session_state["zone_result"] = None
        st.session_state["cancel_flag"] = False
        progress = st.progress(0.0, text="Starting…")
        status = st.empty()
        try:
            run_dir, run_id = new_run_dir(config.ZONE_OUTPUT_DIR, source.name)
            limit = int(max_frames) if max_frames else None
            status.info(f"YOLO tracking at imgsz {config.ZONE_IMGSZ}…")

            def _progress(frac, idx, total, elapsed):
                fps = idx / elapsed if elapsed > 0 else 0
                progress.progress(min(1.0, frac),
                                  text=f"frame {idx:,} / {total:,} · {fps:.1f} fps · {elapsed:.0f}s")

            t0 = time.perf_counter()
            res = run_zone_detection(
                model, source, device, run_dir, run_id,
                max_frames=limit, confidence=conf, iou=iou,
                imgsz=config.ZONE_IMGSZ, frame_stride=int(stride),
                max_proc_width=int(max_w), progress_cb=_progress,
                cancel_cb=lambda: st.session_state.get("cancel_flag", False),
                model_info=meta,
            )
            st.session_state["zone_result"] = res
            progress.progress(1.0, text=f"Done · {res.frames_processed:,} frames · "
                                        f"{time.perf_counter() - t0:.1f}s")
            status.success(f"Completed in {time.perf_counter() - t0:.1f}s")
        except Exception as exc:
            progress.empty()
            status.empty()
            ui.callout(f"Detection failed: {type(exc).__name__}: {exc}", "err", title="Run error")
            import traceback
            with st.expander("Traceback"):
                st.code(traceback.format_exc())

    res = st.session_state.get("zone_result")
    if res is None:
        hist = load_zone_historical_report()
        if hist:
            ui.section("Historical zone results", "Archived from the original 30-video run")
            ui.callout(
                "This is the internship's stored evaluation table, not a result of this "
                "session. Run detection above to produce new output.",
                "warn",
            )
            df = pd.DataFrame(hist)
            keep = [c for c in ("video", "category", "total_frames", "detection_rate",
                                "avg_conf", "avg_persons", "consistency", "total_violations",
                                "violation_rate", "video_score") if c in df.columns]
            st.dataframe(df[keep].head(30), use_container_width=True, height=300)
        return

    _render_result(res)


def _render_result(res) -> None:
    ui.section("Detection result", "Generated by this run")

    # Two different things sit side by side here and are easy to conflate:
    #  * persons  — the YOLO network's own detections (class 0 only)
    #  * alerts   — a heuristic rule layer on top of those detections, which can
    #               fire zero times even when many people were detected.
    # The label says "suspect" because the rule is an inference, not a finding.
    ui.stat_row([
        {"label": "Suspected-interaction alerts", "value": f"{len(res.alerts):,}",
         "hint": "per-frame rule firings", "tone": "err" if res.alerts else "ok"},
        {"label": "Grouped incidents", "value": str(len(res.grouped_incidents)),
         "hint": "merged within 90 frames", "tone": ""},
        {"label": "Person detections", "value": f"{res.total_detections:,}",
         "hint": f"{res.detection_frames:,} frames with ≥1 person", "tone": "info"},
        {"label": "Unique track IDs", "value": str(len(res.unique_track_ids)),
         "hint": f"max {res.max_concurrent_persons} concurrent", "tone": ""},
        {"label": "Processing speed", "value": f"{res.processing_fps:.1f} fps",
         "hint": f"{res.frames_processed:,} frames in {res.processing_seconds:.0f}s", "tone": ""},
    ])

    v1, v2 = st.columns(2, gap="medium")
    with v1:
        ui.card_open("Input video")
        src = getattr(res, "source_video_path", None)
        # A stored run records the source as a portable (repo-relative) path, so it
        # must be resolved before existence is tested or a preview is built.
        resolved_src = config.resolve_portable(src) if src else None
        if resolved_src and Path(resolved_src).exists():
            ui.video_player(
                resolved_src, key="zone_result_input",
                caption=f"Input · {Path(str(resolved_src)).name} · "
                        f"{res.source_width}×{res.source_height} @ {res.source_fps:.1f} fps",
            )
        else:
            ui.callout(
                f"The original source clip for this run is not available at "
                f"<code>{ui.esc(config.rel(resolved_src) if resolved_src else '—')}</code>. "
                f"This is expected for archived runs whose footage was not retained. "
                f"The annotated output below is unaffected.",
                "warn", title="Source clip unavailable",
            )
        ui.card_close()
    with v2:
        ui.card_open("Annotated output")
        out_vid = config.resolve_portable(res.output_video)
        if out_vid and out_vid.exists():
            ui.video_player(out_vid, key="zone_result_output",
                            caption=f"Annotated output · {ui.media_note(out_vid)}")
            info = res.output_video_info
            st.markdown(
                f'<div class="cva-tiny">encoder: {ui.esc(info.get("encoder", "?"))} · '
                f'{info.get("frame_size", ["?", "?"])[0]}×{info.get("frame_size", ["?", "?"])[1]} · '
                f'browser compatible: {info.get("browser_compatible")}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Video output disabled for this run.")
        ui.card_close()

    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        ui.card_open("Alert timeline", note="Each diamond is one rule firing; bands are grouped incidents")
        st.plotly_chart(_alert_timeline(res), use_container_width=True,
                        config={"displayModeBar": False})
        ui.card_close()
    with c2:
        ui.card_open("Zone occupancy", note="Track-frame assignments per ROI band")
        st.plotly_chart(_zone_occupancy_chart(res), use_container_width=True,
                        config={"displayModeBar": False})
        ui.card_close()

    if res.preview_frames:
        ui.section("Processed frames", "Stills taken from the annotated output")
        pc = st.columns(min(3, len(res.preview_frames)), gap="small")
        for i, p in enumerate(res.preview_frames[:6]):
            if Path(p).exists():
                with pc[i % len(pc)]:
                    st.image(p, use_container_width=True)

    if not res.alerts:
        # A clean run is a result, not a failure. Explain the two layers so nobody
        # reads "0 alerts" as "no people were detected".
        ui.callout(
            f"No suspected-interaction alerts fired in this run. This is a valid "
            f"outcome, not an error: <b>{res.total_detections:,} person detections</b> "
            f"across {res.detection_frames:,} frames were recorded, but none met the "
            f"zone, proximity and temporal rules simultaneously. Detection counts and "
            f"alert counts measure different things.",
            "ok", title="Zero alerts — detection still ran",
        )

    if res.grouped_incidents:
        ui.section("Suspected interaction incidents", "Grouped from raw alert frames")
        st.dataframe(pd.DataFrame(res.grouped_incidents), use_container_width=True, height=220)

    with st.expander(f"Raw alert records ({len(res.alerts)})"):
        if res.alerts:
            rows = []
            for a in res.alerts:
                ev = a.get("trigger_evidence", {})
                rows.append({
                    "frame": a["frame"], "t (s)": a["timestamp"], "trigger": a["trigger"],
                    "victim": a["victim_id"], "suspect": a["suspect_id"],
                    "zones": "|".join(a.get("zones", [])),
                    "dist (px)": a["distance_px"], "approach": a["approach_speed"],
                    "conf": a["confidence"], "max speed": ev.get("max_speed_px"),
                    "frames in zone": ev.get("frames_in_zone"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, height=320)
        else:
            st.write("No alerts were recorded.")

    ui.section("Exports")
    # run_dir is stored repository-relative so reports survive relocation.
    run_dir = config.resolve_portable(res.run_dir) or Path(res.run_dir)
    dcols = st.columns(3, gap="small")
    for col, (name, label) in zip(dcols, [
        ("alerts.csv", "Raw alerts CSV"),
        ("grouped_incidents.csv", "Grouped incidents CSV"),
        ("reports/run_summary.json", "Full run JSON"),
    ]):
        p = run_dir / name
        with col:
            if p.exists():
                st.download_button(label, p.read_bytes(), p.name, use_container_width=True,
                                   key=f"zv_dl_{name}")
    dl_vid = config.resolve_portable(res.output_video)
    if dl_vid and dl_vid.exists():
        with st.expander("Download annotated video"):
            p = dl_vid
            st.download_button(
                f"{p.name} ({p.stat().st_size / 1e6:.1f} MB)", p.read_bytes(), p.name,
                use_container_width=True, key="zv_dl_vid",
            )

    if res.notes:
        ui.callout("<br>".join(res.notes), "warn", title="Run notes")
    ui.callout(
        "Alert counts are rule firings, not measured accuracy. The original "
        "accuracy_report.csv shows high violation counts even on NonSnatching and Crowded "
        "clips, which is why these numbers must never be presented as a detection accuracy.",
        "warn", title="Interpreting these numbers",
    )

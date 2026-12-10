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
from inference.zone_violation.diagnostics import outcome_explanation, scan_frames
from inference.zone_violation.pipeline import run_zone_detection
from inference.zone_violation.zone_manager import overlaps


def _video_choices() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for label, path in (
        ("Occlusion tracking output (1920×1080, 20s)", config.TASK3_VIDEO),
        ("SN_64 interaction analysis (3840×2160, 20s)", config.TASK2_CASES["SN_64"] / "SN_64_annotated.mp4"),
        ("Burglary066 interaction analysis", config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4"),
        ("Robbery020 incident clip (overhead, 320s — used for the detection audit)",
         config.ROBBERY020_CLIP),
    ):
        if Path(path).exists():
            mb = Path(path).stat().st_size / 1e6
            out[f"{label} — {mb:.0f} MB"] = Path(path)
    return out


def _alert_timeline(res) -> go.Figure:
    fig = go.Figure()
    # Plot the real detection trace so an empty alert chart is still informative:
    # it shows whether people were seen at all, which is the question an examiner
    # actually asks when the alert count is zero.
    records = getattr(res, "frame_records", None) or []
    if records:
        fig.add_trace(go.Scatter(
            x=[r["timestamp_sec"] for r in records],
            y=[r["raw_detections"] for r in records],
            mode="lines", name="raw detections/frame",
            line=dict(color=theme.ACCENT, width=1.2), opacity=0.55,
            hovertemplate="t=%{x:.2f}s<br>%{y} person(s)<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[r["timestamp_sec"] for r in records],
            y=[r["tracked_detections"] for r in records],
            mode="lines", name="tracked/frame",
            line=dict(color=theme.SUCCESS, width=1.2), opacity=0.8,
            hovertemplate="t=%{x:.2f}s<br>%{y} tracked<extra></extra>",
        ))
    if not res.alerts:
        msg = ("no alerts fired"
               if getattr(res, "total_detections", 0) else
               "no alerts fired · no person detections in this range")
        fig.add_annotation(text=msg, showarrow=False, y=0.97, yref="paper",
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

    # Person counts and alert confidences are different quantities on different
    # scales. They shared one axis with a hard-coded 1.05 ceiling, which flattened
    # every detection to a spike of height 1 and clipped anything above it. The
    # threshold value is dropped from the legend; only the confidence is plotted.
    if fig.data:
        counts = [r["raw_detections"] for r in records] if records else []
        top = max([*counts, 1])
        fig.update_layout(
            template="plotly_white", height=300, margin=dict(l=8, r=8, t=12, b=8),
            paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
            xaxis=dict(title="source time (s)", gridcolor=theme.GRID),
            # 15% headroom above the real maximum instead of a fixed ceiling.
            yaxis=dict(title="persons detected / frame",
                       range=[0, max(1.0, top * 1.15)], rangemode="tozero",
                       dtick=1, gridcolor=theme.GRID, zeroline=False),
            legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10)),
            font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT),
            hovermode="x unified",
        )
    else:
        fig.update_layout(
            template="plotly_white", height=300, margin=dict(l=8, r=8, t=12, b=8),
            paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
            xaxis=dict(title="source time (s)", gridcolor=theme.GRID),
            yaxis=dict(title="persons detected / frame", range=[0, 1],
                       gridcolor=theme.GRID),
            font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT),
        )
    _restrict_time_range(fig, records, res)
    return fig


def _analysed_range(records, res) -> tuple[float | None, float | None]:
    """Source-time extent this run actually analysed.

    Derived from the per-frame records when present (authoritative), falling back to
    the reported analysis window. Used to stop the timeline drifting into hours of
    source time that were never examined.
    """
    ts = [r["timestamp_sec"] for r in (records or []) if r.get("timestamp_sec") is not None]
    if ts:
        return min(ts), max(ts)
    info = getattr(res, "analysis_window", None) or {}
    if info.get("start_time_sec") is not None and info.get("end_time_sec") is not None:
        return float(info["start_time_sec"]), float(info["end_time_sec"])
    return None, None


def _restrict_time_range(fig, records, res) -> None:
    """Clamp the X axis to the analysed source-time range."""
    lo, hi = _analysed_range(records, res)
    if lo is None:
        return
    if hi <= lo:
        hi = lo + 1.0
    pad = max(0.5, (hi - lo) * 0.02)
    fig.update_xaxes(range=[lo - pad, hi + pad])


def _confidence_chart(res) -> go.Figure:
    """Alert confidences on their own axis — a percentage, not a person count."""
    fig = go.Figure()
    if not res.alerts:
        fig.add_annotation(
            text=("no alerts fired — nothing to plot on this axis"
                  if getattr(res, "total_detections", 0) else
                  "no alerts fired · no person detections in this range"),
            showarrow=False, y=0.5, yref="paper",
            font=dict(color="#93a3b8", size=12),
        )
    for trigger, colour in (("bike", theme.WARNING), ("grab_run", theme.ERROR)):
        pts = [a for a in res.alerts if a["trigger"] == trigger]
        if pts:
            fig.add_trace(go.Scatter(
                x=[a["timestamp"] for a in pts],
                y=[a["confidence"] * 100 for a in pts],
                mode="markers", name=trigger,
                marker=dict(size=10, color=colour, symbol="diamond",
                            line=dict(width=1, color=theme.BORDER)),
                hovertemplate="t=%{x:.2f}s<br>confidence=%{y:.0f}%<extra></extra>",
            ))
    records = getattr(res, "frame_records", None) or []
    fig.update_layout(
        template="plotly_white", height=230, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis=dict(title="source time (s)", gridcolor=theme.GRID),
        yaxis=dict(title="alert confidence (%)", range=[0, 105],
                   ticksuffix="%", gridcolor=theme.GRID),
        legend=dict(orientation="h", y=1.18, x=0, font=dict(size=10)),
        font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT),
    )
    _restrict_time_range(fig, records, res)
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


def rule_conditions(res) -> list[dict]:
    """Why the interaction rules could or could not fire, measured from the run.

    The zero-alert outcome has three genuinely different causes and the page used to
    state none of them precisely. These are counted from the per-frame records, not
    assumed:

      * detector limitation  — the network found nobody,
      * tracker limitation   — people were found but never identified,
      * rule condition       — identities existed but never coexisted in one frame,
                               which the pairwise rules structurally require.
    """
    records = getattr(res, "frame_records", None) or []
    out: list[dict] = []

    raw_total = getattr(res, "total_detections", 0)
    tracked_total = getattr(res, "tracked_detections", 0)
    untracked_total = getattr(res, "untracked_detections", 0)
    frames = len(records) or getattr(res, "frames_analysed", 0)

    with_one = 0
    with_two = 0
    max_simul = 0
    for r in records:
        ids = [d.get("track_id") for d in (r.get("detections") or [])
               if d.get("track_id") is not None]
        n = len(set(ids))
        if n >= 1:
            with_one += 1
        if n >= 2:
            with_two += 1
        max_simul = max(max_simul, n)

    out.append({
        "stage": "Detector",
        "result": ("fired: %d raw detections" % raw_total) if raw_total
                  else "no persons found by the network",
        "ok": raw_total > 0,
        "detail": f"{raw_total:,} detections across {frames:,} analysed frames",
    })
    out.append({
        "stage": "Tracker",
        "result": (f"{tracked_total:,} identified / {untracked_total:,} without an ID")
                  if raw_total else "nothing to associate",
        "ok": tracked_total > 0,
        "detail": (f"{getattr(res, 'unique_track_ids', []) and len(res.unique_track_ids) or 0} "
                   f"unique ID(s)"),
    })
    coexisted = with_two > 0
    out.append({
        "stage": "Rule precondition",
        "result": (f"{with_two:,} frames held two identified persons"
                   if coexisted else
                   "never two identified persons in the same frame"),
        "ok": coexisted,
        "detail": (f"max simultaneous tracked IDs = {max_simul}; the bike and grab_run "
                   f"rules compare a pair, so fewer than two identities makes them "
                   f"unsatisfiable regardless of the footage"),
    })
    out.append({
        "stage": "Interaction rules",
        "result": (f"{len(res.alerts)} alert(s) fired" if res.alerts
                   else "no rule satisfied on any frame"),
        "ok": bool(res.alerts),
        "detail": ("bike: in-zones<=12 frames, speed>7 px, approach>1.5 px | "
                   "grab_run: just exited zone, speed>12 px, 2-12 window hits"),
    })
    return out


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
        start_seconds = st.number_input(
            "Start at (seconds)", 0.0, 36000.0, 0.0, 5.0, key="zv_start",
            help="Skip to a segment that actually contains people. Robbery020's first "
                 "10 seconds contain nobody, so a 120-frame limit sees an empty room.",
        )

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
        # Content-addressed: every Streamlit rerun re-delivers the same upload, and
        # the previous timestamped name wrote a fresh multi-megabyte copy each time.
        # Identical bytes now resolve to one path.
        up_dir = Path(st.session_state["upload_dir"])
        up_dir.mkdir(parents=True, exist_ok=True)
        payload = uploaded.getbuffer()
        import hashlib

        digest = hashlib.sha256(payload).hexdigest()[:16]
        dest = up_dir / f"{digest}_{Path(uploaded.name).name}"
        if not dest.exists():
            dest.write_bytes(payload)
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

    # Open the player at the selected analysis timestamp. The user may have set the
    # start offset above; previously the preview always began at 0:00, so the frames
    # under analysis were never the ones on screen.
    _preview_start = float(start_seconds or 0.0)
    _preview_cap = f"Input preview · {Path(str(source)).name} · {ui.media_note(source)}"
    if _preview_start > 0:
        _preview_cap += f" · opens at the analysis start ({_preview_start:.1f}s)"
        ui.callout(
            f"The player below starts at <b>{_preview_start:.1f}s</b>, the analysis "
            f"start you selected — not at 0:00. Whatever you see here is the footage "
            f"that will be analysed.", "info", title="Preview aligned to the analysis window")
    ui.video_player(source, key="zone_input", caption=_preview_cap,
                    start_time=_preview_start)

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

    # ---------- pre-run detection diagnostics ----------
    # The zero-count defect was undiagnosable from the UI: the only feedback was a
    # number after a multi-minute run. This samples a few frames and shows what the
    # detector and tracker genuinely do before committing to the whole video.
    if source is not None:
        with st.expander("Detection diagnostics — check frames before a full run",
                         expanded=False):
            ui.callout(
                "Samples a handful of frames and reports the detector's raw output, "
                "the tracker's ID assignment and the effect of four confidence "
                "thresholds. Nothing is fabricated: if the detector sees no one, it "
                "says so.",
                "info",
            )
            d1, d2, d3 = st.columns([1, 1, 1], gap="small")
            with d1:
                diag_start = st.number_input(
                    "Start at (s)", 0.0, 36000.0, float(start_seconds), 5.0,
                    key="zv_diag_start",
                )
            with d2:
                diag_n = st.number_input("Frames to sample", 1, 20, 5, 1, key="zv_diag_n")
            with d3:
                diag_span = st.number_input("Span (s)", 1.0, 600.0, 20.0, 5.0,
                                            key="zv_diag_span")

            if st.button("Run diagnostics", key="zv_diag_run"):
                with st.spinner("Sampling frames…"):
                    try:
                        rep = scan_frames(
                            model, source, device.get("device") if isinstance(device, dict)
                            else getattr(device, "device", device),
                            start_seconds=float(diag_start), n_frames=int(diag_n),
                            sample_span_seconds=float(diag_span),
                        )
                        st.session_state["zv_diag"] = rep
                    except Exception as exc:
                        st.session_state["zv_diag"] = {"ok": False,
                                                       "error": f"{type(exc).__name__}: {exc}"}

            rep = st.session_state.get("zv_diag")
            if rep:
                tone, title, message = outcome_explanation(rep)
                ui.callout(message, tone, title=title)
                if rep.get("ok"):
                    rng = rep["analysed_range"]
                    ui.stat_row([
                        {"label": "Frames sampled", "value": str(rng["n_frames"]),
                         "hint": f"{rng['start_seconds']}s – {rng['end_seconds']}s",
                         "tone": "info"},
                        {"label": "Detections at "
                                 f"{rep['operating_confidence']:.2f}",
                         "value": str(rep["thresholds"][rep["operating_confidence"]]["total_detections"]),
                         "hint": "raw network output", "tone": ""},
                        {"label": "Tracking IDs", "value": str(sum(
                            len(t["ids"]) for t in rep["tracker"]["frames"])),
                         "hint": "assigned by BoT-SORT", "tone": ""},
                        {"label": "Analysed range",
                         "value": f"{rng['start_seconds']:.0f}s",
                         "hint": "recorded in the report", "tone": ""},
                    ])

                    st.markdown("**Detections by confidence threshold**")
                    rows = []
                    for conf_key, data in rep["thresholds"].items():
                        rows.append({
                            "confidence": conf_key,
                            "frames with detections": data["frames_with_detections"],
                            "total detections": data["total_detections"],
                            "per-frame": ", ".join(
                                str(f["count"]) for f in data["frames"]),
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=170)

                    st.markdown("**Raw detections and tracker assignment**")
                    det_rows = []
                    for fr in rep["tracker"]["frames"]:
                        det_rows.append({
                            "frame": fr["frame"],
                            "raw": fr["raw"],
                            "tracked": fr["tracked"],
                            "untracked": fr["untracked"],
                            "ids": "|".join(str(i) for i in fr["ids"]),
                            "confidences": "|".join(f"{c:.2f}" for c in fr["confs"]),
                        })
                    st.dataframe(pd.DataFrame(det_rows), use_container_width=True, height=200)
                    if any(fr["note"] for fr in rep["tracker"]["frames"]):
                        st.caption(" · ".join(dict.fromkeys(
                            fr["note"] for fr in rep["tracker"]["frames"] if fr["note"])))

                    with st.expander("Tracker configuration actually in use"):
                        ui.kv_table(list(rep["tracker"]["config"].items()))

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
                max_frames=limit, start_seconds=float(start_seconds),
                confidence=conf, iou=iou,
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

    # Five distinct quantities, previously conflated into one "person detections"
    # number that was really len(tracked boxes):
    #   raw       — the network's own output (class 0), before tracker filtering
    #   tracked   — the subset the tracker identified
    #   untracked — real detections with no ID; counted and drawn, never ruled on
    #   alerts    — heuristic rule firings on top of tracked identities
    #   devices   — the detector's own recall limit is stated, not hidden
    raw_n = int(res.total_detections)
    tracked_n = int(getattr(res, "tracked_detections", 0))
    untracked_n = int(getattr(res, "untracked_detections", 0))
    ui.stat_row([
        {"label": "Raw person detections", "value": f"{raw_n:,}",
         "hint": f"{res.detection_frames:,} of {res.frames_analysed:,} frames analysed",
         "tone": "info" if raw_n else "warn"},
        {"label": "Tracked detections", "value": f"{tracked_n:,}",
         "hint": f"{getattr(res, 'tracked_frames', 0):,} frames · "
                 f"{len(res.unique_track_ids)} unique ID(s)", "tone": ""},
        {"label": "Without a track ID", "value": f"{untracked_n:,}",
         "hint": "below tracker association threshold", "tone": "warn" if untracked_n else ""},
        {"label": "Suspected-interaction alerts", "value": f"{len(res.alerts):,}",
         "hint": "heuristic rule firings", "tone": "err" if res.alerts else ""},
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

    # Alert confidence lives on its own chart: it is a percentage, not a person
    # count, and mixing the two on one axis was why the shared 1.05 ceiling existed.
    with st.expander(f"Alert confidence by trigger ({len(res.alerts)} alert(s))",
                     expanded=bool(res.alerts)):
        st.plotly_chart(_confidence_chart(res), use_container_width=True,
                        config={"displayModeBar": False})

    # Which stage actually stopped an alert from firing. Only meaningful when the
    # run produced no alerts — otherwise the rules did fire and this is noise.
    if not res.alerts:
        with st.expander("Why no interaction alert fired — stage by stage",
                         expanded=True):
            rows = rule_conditions(res)
            for row in rows:
                tone = "ok" if row["ok"] else "warn"
                st.markdown(
                    f'<div style="display:flex;gap:.7rem;margin-bottom:.4rem">'
                    f'{ui.pill(row["stage"], tone)}'
                    f'<div><div style="font-size:.82rem;color:var(--text)">'
                    f'{ui.esc(row["result"])}</div>'
                    f'<div class="cva-tiny">{ui.esc(row["detail"])}</div></div></div>',
                    unsafe_allow_html=True,
                )
            det = rows[0]["ok"]
            trk = rows[1]["ok"]
            coe = rows[2]["ok"]
            if det and trk and not coe:
                ui.callout(
                    "<b>This is a rule-condition outcome, not a detector failure.</b> "
                    "People <i>were</i> detected and identified, but never two at the "
                    "same time, so the pairwise distance rules had nothing to compare. "
                    "Zero alerts is therefore the correct result for this footage and "
                    "these rules — it does not mean the run was broken, and it does not "
                    "mean nothing happened off-camera.",
                    "ok", title="Correct zero-alert outcome",
                )
            elif det and not trk:
                ui.callout(
                    "<b>Tracker limitation.</b> The detector saw people but assigned no "
                    "identity to any of them, so the temporal rules never ran. This is "
                    "reported separately from a detector miss because the remedy is "
                    "different: identity association stabilises with a higher detection "
                    "confidence and stride 1, not with a lower threshold.",
                    "warn", title="Tracker could not establish identities",
                )
            elif not det:
                ui.callout(
                    "<b>Detector limitation.</b> The network returned no persons at all "
                    "in this range, so no rule could possibly fire. Check the analysed "
                    "window and the camera angle before adjusting anything.",
                    "err", title="No detections in the analysed range",
                )

    if res.preview_frames:
        ui.section("Processed frames", "Stills taken from the annotated output")
        pc = st.columns(min(3, len(res.preview_frames)), gap="small")
        for i, p in enumerate(res.preview_frames[:6]):
            if Path(p).exists():
                with pc[i % len(pc)]:
                    st.image(p, use_container_width=True)

    # Three genuinely different outcomes. Reporting them the same way was the
    # presentation half of the zero-detection defect: a run where the model saw
    # nobody used to look identical to a run where people were tracked but the
    # rules stayed quiet.
    if raw_n == 0:
        ui.callout(
            f"The model returned <b>no person detections at all</b> in "
            f"{res.frames_analysed:,} analysed frames at confidence "
            f"{(res.config_used or {}).get('confidence', 0.25):.2f}. "
            f"This is a real detector result, not a counting or display problem. "
            f"Before concluding anything about the footage, check: "
            f"<br>· Does the analysed range contain people? (Robbery020's first ~10 s "
            f"contains nobody — use <i>Start at</i>.)"
            f"<br>· Is the camera a steep overhead view? The detector is trained on "
            f"street-level footage and is weak on top-down scenes."
            f"<br>· Are the people small, heavily occluded, or in dark areas?"
            f"<br>· Try a lower confidence threshold — but a lower threshold that "
            f"still yields nothing will not be lowered further to force a result.",
            "err", title="A. No persons detected — check the footage",
        )
    elif tracked_n == 0:
        ui.callout(
            f"The detector found <b>{raw_n:,} person detections</b> across "
            f"{res.detection_frames:,} frames, but the tracker assigned <b>no IDs</b>. "
            f"Detection succeeded; identity association did not. Every detection was "
            f"below the tracker's new-track threshold, so it is counted and drawn as "
            f"<i>UNTRACKED</i> but cannot enter the interaction rules — those rules "
            f"compare identified people over time. Raising detection confidence or "
            f"using stride 1 usually stabilises association.",
            "warn", title="B. Persons detected but not tracked",
        )
    elif not res.alerts:
        ui.callout(
            f"A valid zero-alert result. <b>{tracked_n:,} tracked detections</b> "
            f"({len(res.unique_track_ids)} unique ID(s)) were evaluated against the "
            f"zone, proximity and temporal rules, and none satisfied all of them "
            f"simultaneously. This means no <i>suspected</i> interaction — it does not "
            f"establish that nothing happened.",
            "ok", title="C. Tracked, but no interaction alerts",
        )

    if res.grouped_incidents:
        ui.section("Suspected interaction incidents", "Grouped from raw alert frames")
        st.dataframe(pd.DataFrame(res.grouped_incidents), use_container_width=True, height=220)

    # Per-frame detector output, so the examiner can verify the counters against
    # the annotated video without re-running anything.
    records = getattr(res, "frame_records", None) or []
    if records:
        with st.expander(f"Per-frame detections ({len(records):,} analysed frames)"):
            st.caption(
                "Raw = the network's own output. Tracked = identified by BoT-SORT. "
                "Untracked = real detections with no ID, drawn as dashed boxes."
            )
            df = pd.DataFrame(records)
            keep = [c for c in ("frame", "timestamp_sec", "raw_detections",
                                "tracked_detections", "untracked_detections",
                                "max_confidence", "mean_confidence", "track_ids")
                    if c in df.columns]
            st.dataframe(df[keep], use_container_width=True, height=260)
            st.download_button(
                "Per-frame detections (CSV)", df[keep].to_csv(index=False).encode(),
                "detection_metrics.csv", key="zv_dl_metrics",
            )
            tinfo = getattr(res, "tracker_info", None) or {}
            if tinfo:
                ui.kv_table([
                    ("Tracker backend", tinfo.get("backend", tinfo.get("tracker_type", "?"))),
                    ("track_high_thresh", tinfo.get("live_track_high_thresh",
                                                    tinfo.get("track_high_thresh", "?"))),
                    ("new_track_thresh", tinfo.get("live_new_track_thresh",
                                                   tinfo.get("new_track_thresh", "?"))),
                    ("track_low_thresh", tinfo.get("live_track_low_thresh",
                                                   tinfo.get("track_low_thresh", "?"))),
                    ("Tracker reset before run", "yes" if getattr(res, "tracker_reset", False)
                     else "no live tracker existed (fresh)"),
                ])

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

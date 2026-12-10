"""Module A — Immediate Evidence Capture (live inference)."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, theme, ui
from core.paths import new_run_dir
from core.state import ensure_models
from core.video_utils import find_ffmpeg, probe_video
from inference.evidence_capture.calibration import get_calibration_status
from inference.evidence_capture.classifier import infer_video
from inference.evidence_capture.evidence_generator import run_evidence_capture

DOWNLOAD_EXT = {".mp4", ".csv", ".json", ".jpg", ".png", ".txt"}


def _sample_choices() -> dict[str, Path]:
    """Reachable video files in the repository, honestly labelled."""
    out: dict[str, Path] = {}
    ev_dir = Path(config.TASK1_DIR / "FULL_FILES")
    for p in sorted(ev_dir.glob("*/**/*incident_clip.mp4")):
        try:
            mb = p.stat().st_size / 1e6
        except Exception:
            mb = 0
        out[f"A · archived evidence clip — {p.stem} ({mb:.1f} MB)"] = p
    for label, path in (
        ("B · SN_64 annotated research output", config.TASK2_CASES["SN_64"] / "SN_64_annotated.mp4"),
        ("B · Burglary066 annotated research output", config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4"),
        ("C · occlusion tracking output", config.TASK3_VIDEO),
    ):
        if Path(path).exists():
            mb = Path(path).stat().st_size / 1e6
            out[f"{label} ({mb:.0f} MB)"] = Path(path)
    return out


def _score_timeline_plot(frames: list[dict], threshold: float, margin: float) -> go.Figure:
    t = [f["source_time_sec"] for f in frames]
    s = [f["score"] for f in frames]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=s, mode="lines", name="frame score",
        line=dict(color=theme.ACCENT, width=1.8),
        hovertemplate="t=%{x:.2f}s<br>score=%{y:.3f}<extra></extra>",
    ))
    trig = [f for f in frames if f.get("trigger")]
    if trig:
        fig.add_trace(go.Scatter(
            x=[f["source_time_sec"] for f in trig], y=[f["score"] for f in trig],
            mode="markers", name="trigger",
            marker=dict(color=theme.ERROR, size=9, symbol="diamond"),
        ))
    fig.add_hline(y=threshold, line=dict(color=theme.WARNING, width=1.4, dash="dash"),
                  annotation_text=f"threshold {threshold:.2f}", annotation_position="right",
                  annotation_font=dict(size=10, color=theme.WARNING))
    fig.add_hline(y=min(1.0, threshold + margin), line=dict(color=theme.ERROR, width=1, dash="dot"),
                  annotation_text=f"+margin {threshold + margin:.2f}", annotation_position="right",
                  annotation_font=dict(size=9, color=theme.ERROR))
    fig.update_layout(
        template="plotly_white", height=290, margin=dict(l=8, r=8, t=10, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis_title="source video time (s)", yaxis_title="P(theft) score",
        yaxis=dict(range=[0, 1], gridcolor=theme.GRID),
        xaxis=dict(gridcolor=theme.GRID),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
        font=dict(family="system-ui", color=theme.TEXT_SOFT, size=11),
        showlegend=True,
    )
    return fig


def _video_level_chart(result) -> go.Figure:
    """Raw component scores beside the weighted amounts they contribute.

    A single bar per signal hides the fusion arithmetic: the optical-flow score
    might be high but only 20 % of it reaches the fused value. Two bars per
    signal make the raw score and its weighted contribution distinguishable.
    """
    d = result.to_dict()
    w_flow = float(config.EVIDENCE_FLOW_WEIGHT)
    w_cnn = 1 - w_flow
    cnn, flow, fused = d["cnn_score"], d["flow_score"], d["trim_score"]

    labels = ["CNN trimmed", "Optical flow", "Fused score"]
    raw = [cnn, flow, fused]
    weighted = [w_cnn * cnn, w_flow * flow, fused]
    raw_text = [f"raw {v:.3f}" for v in raw]
    weighted_text = [f"{'× ' + format(w, '.2g') + ' = ' if i < 2 else ''}{v:.3f}"
                     for i, (w, v) in enumerate(zip((w_cnn, w_flow, 1.0), weighted))]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=raw, y=labels, orientation="h", name="raw component score",
        marker_color=theme.SERIES[1], opacity=0.42,
        text=raw_text, textposition="outside", cliponaxis=False,
    ))
    fig.add_trace(go.Bar(
        x=weighted, y=labels, orientation="h", name="weighted contribution",
        marker_color=theme.ACCENT,
        text=weighted_text, textposition="outside", cliponaxis=False,
    ))
    fig.add_vline(x=d["threshold"], line=dict(color=theme.WARNING, dash="dash", width=1.4),
                  annotation_text=f"trigger {d['threshold']:.2f}",
                  annotation_font=dict(size=9, color=theme.WARNING))
    fig.update_layout(
        barmode="group", template="plotly_white", height=230,
        # right margin leaves room for the outside labels near 1.0
        margin=dict(l=8, r=56, t=8, b=8),
        paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
        xaxis=dict(range=[0, 1.12], gridcolor=theme.GRID, title="score",
                   tickformat=".1f", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(size=9)),
        font=dict(family="system-ui", color=theme.TEXT_SOFT, size=11),
        showlegend=True,
    )
    return fig


def _is_annotated_repository_clip(source) -> bool:
    """True when the input is one of the pipeline's own annotated outputs.

    Every video shipped with the repository is an annotated output. Classifying it
    means the model sees boxes and captions burned into the frames, which is worth
    flagging to an examiner rather than presenting as a clean measurement.
    """
    from pathlib import Path

    try:
        p = Path(str(source)).resolve()
        root = Path(config.REPO_ROOT).resolve()
        if root not in p.parents:
            return False
        name = p.name.lower()
        return ("annotated" in name or "incident_clip" in name
                or any(part.lower().startswith("task-") for part in p.parts))
    except Exception:
        return False


def _downloads(result) -> None:
    # output_dir is stored repository-relative so a report survives relocation;
    # resolve it back to a live path before touching the filesystem.
    run_dir = config.resolve_portable(result.output_dir) or Path(result.output_dir)
    reports = run_dir / "reports"
    cols = st.columns(3, gap="small")
    with cols[0]:
        p = reports / "frame_scores.csv"
        if p.exists():
            st.download_button("Frame scores CSV", p.read_bytes(), p.name,
                               use_container_width=True, key=f"dl_fs_{result.run_id}")
    with cols[1]:
        p = reports / "run_summary.json"
        if p.exists():
            st.download_button("Run summary JSON", p.read_bytes(), p.name,
                               use_container_width=True, key=f"dl_rs_{result.run_id}")
    with cols[2]:
        if result.incidents:
            p = Path(result.incidents[0].json_path)
            if p.exists():
                st.download_button("First incident JSON", p.read_bytes(), p.name,
                                   use_container_width=True, key=f"dl_inc_{result.run_id}")


def render(device_info) -> None:
    # `device_info` is core.device_manager.DeviceInfo; the torch device lives on .device.
    device = getattr(device_info, "device", device_info)
    ui.page_title(
        "Immediate Evidence Capture",
        "Module A · EfficientNet-B0 binary frame classifier · live inference on an uploaded video",
    )

    # ---------- status strip ----------
    model = st.session_state.get("evidence_model")
    report = st.session_state.get("evidence_report")
    if model is None or report is None:
        with st.spinner("Loading EvidenceModelV8 checkpoint…"):
            model, report = ensure_models("evidence")
        st.session_state["evidence_model"] = model
        st.session_state["evidence_report"] = report

    cal = get_calibration_status()
    verified = bool(getattr(report, "verified", False))

    ui.html_block(ui.pill_row([
        (f"Checkpoint {'verified' if verified else 'FAILED'}", "ok" if verified else "err"),
        (f"v{getattr(report, 'version', '?')} · strict load", "ok" if verified else "err"),
        (f"{getattr(report, 'n_parameters', 0):,} parameters", "info"),
        (f"Forward {getattr(report, 'forward_ms', 0):.0f} ms", "info"),
        (device_info.label, "info"),
        ("Calibration: uncalibrated" if not cal.is_calibrated else "Calibration: recovered",
         "warn" if not cal.is_calibrated else "ok"),
    ]))

    if not verified:
        ui.callout(
            "The Module A checkpoint could not be verified, so inference is disabled. "
            "This page will not simulate a result. See System Diagnostics for the exact error.",
            "err", title="Checkpoint unavailable",
        )
        with st.expander("Verification detail"):
            ui.kv_table([
                ("Path", getattr(report, "path", config.rel(config.EVIDENCE_CHECKPOINT))),
                ("Exists", getattr(report, "exists", False)),
                ("Strict load", getattr(report, "strict_load_ok", False)),
                ("Forward pass", getattr(report, "forward_ok", False)),
                ("Errors", "; ".join(getattr(report, "errors", [])) or "none"),
            ])
        return

    ui.callout(cal.warning + " " + cal.explanation, "warn", title="Calibration status")

    # ---------- input ----------
    ui.section("Input", "Upload a video or pick an existing repository file")
    left, right = st.columns([1.25, 1], gap="medium")

    with left:
        uploaded = st.file_uploader(
            "Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Decoded locally with OpenCV. Nothing is uploaded anywhere.",
            key="ev_upload",
        )
        samples = _sample_choices()
        sample_label = st.selectbox(
            "…or use a file already in this repository",
            ["(none)"] + list(samples.keys()),
            key="ev_sample",
        )

    with right:
        domain_id = st.selectbox(
            "Domain embedding",
            options=[0, 1, 2],
            format_func=lambda d: config.DOMAIN_LABELS[d],
            index=0,
            help="The original pipeline inferred this from Kaggle dataset paths. "
                 "For any uploaded video it must be chosen explicitly — it selects which "
                 "learned domain scale/bias vectors the classifier applies.",
            key="ev_domain",
        )
        st.markdown(
            f'<div class="cva-tiny">Historical calibrated thresholds: '
            f'gaurav {cal.historical_thresholds.get(0, 0.5):.2f} · '
            f'kipshidze {cal.historical_thresholds.get(1, 0.44):.2f} · '
            f'dcsass {cal.historical_thresholds.get(2, 0.38):.2f}. '
            f'These came from isotonic regression that is not available in this build, so '
            f'they are <b>not</b> applied. Raw threshold in use: '
            f'<b>{cal.threshold_for_domain(domain_id):.2f}</b>.</div>',
            unsafe_allow_html=True,
        )

    source: Path | None = None
    source_label = ""
    if uploaded is not None:
        up_dir = Path(st.session_state["upload_dir"])
        up_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(uploaded.name).name
        dest = up_dir / f"{int(time.time())}_{safe_name}"
        dest.write_bytes(uploaded.getbuffer())
        source, source_label = dest, f"upload · {safe_name}"
    elif sample_label != "(none)":
        source, source_label = samples[sample_label], f"repository file · {samples[sample_label].name}"

    if source is None:
        ui.callout(
            "Choose a video to analyse. There is no raw, unannotated footage in this "
            "repository — the available files are all outputs the original pipelines wrote "
            "(they already contain burned-in overlays). Running the model on them is a real "
            "inference run, but the overlays belong to the earlier run, not to this one.",
            "info", title="No input selected",
        )
        return

    meta = probe_video(source)
    st.markdown('<div class="cva-spacer"></div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4, gap="small")
    with m1:
        st.markdown(ui.stat("Resolution", f"{meta.width}×{meta.height}", source_label[:30]), unsafe_allow_html=True)
    with m2:
        st.markdown(ui.stat("Frame rate", f"{meta.fps:.2f} fps", f"codec {meta.codec_fourcc or '?'}"), unsafe_allow_html=True)
    with m3:
        st.markdown(ui.stat("Frames", f"{meta.frame_count:,}", ""), unsafe_allow_html=True)
    with m4:
        st.markdown(ui.stat("Duration", f"{meta.duration_sec:.1f} s", ""), unsafe_allow_html=True)

    if not meta.ok:
        ui.callout(f"This file cannot be decoded: {meta.error}", "err", title="Invalid video")
        return

    # ---------- configuration ----------
    ui.section("Inference configuration", "Two run modes — both execute the real model")
    cfg1, cfg2, cfg3, cfg4 = st.columns([1, 1, 1, 1.1], gap="small")
    with cfg1:
        mode = st.radio(
            "Mode", ["Fast classification", "Full evidence capture"],
            key="ev_mode",
            help="Fast samples up to 24 frames across the video. Full streams every frame "
                 "and writes incident clips, key frames and reports.",
        )
        if mode == "Fast classification":
            ui.callout(
                "Fast mode classifies a sample of frames to give an indication only. "
                "<b>It does not stream the video and does not generate evidence clips, "
                "key frames or reports.</b> Choose <i>Full evidence capture</i> for a run "
                "that produces the evidence package.",
                "info", title="Fast mode produces no evidence package",
            )
    with cfg2:
        max_frames = st.number_input(
            "Frame limit (0 = full video)", min_value=0, max_value=200000, value=0, step=100,
            key="ev_maxframes",
            help="Caps how many frames are processed. Disclosed in the run summary.",
        )
    with cfg3:
        use_tta = st.checkbox("3× TTA", value=True, key="ev_tta",
                              help="Original test-time augmentation: base, flip, centre-crop.")
        use_flow = st.checkbox("Optical-flow fusion", value=True, key="ev_flow",
                               help="Original 20% optical-flow fusion term.")
    with cfg4:
        override = st.checkbox("Override threshold", value=False, key="ev_override")
        thr = st.slider("Raw score threshold", 0.05, 0.95,
                        float(cal.threshold_for_domain(domain_id)), 0.01,
                        disabled=not override, key="ev_thr")

    threshold = thr if override else None
    n_frames = st.slider("Frames sampled (fast mode)", 8, 64, config.EVIDENCE_N_FRAMES, 4,
                         disabled=(mode != "Fast classification"), key="ev_nframes")

    st.markdown('<div class="cva-spacer-sm"></div>', unsafe_allow_html=True)
    ui.video_player(
        source, key="ev_input",
        caption=f"Input preview · {Path(str(source)).name} · {ui.media_note(source)}",
    )
    if _is_annotated_repository_clip(source):
        ui.callout(
            "This clip is an <b>annotated output</b> of the original pipeline, not raw "
            "footage. The model is classifying frames that already contain burned-in "
            "boxes and labels, so results are a demonstration of the harness rather "
            "than a clean measurement. Upload your own clip for an uncontaminated run.",
            "warn", title="Annotated source footage",
        )

    run_col, _ = st.columns([1, 3])
    with run_col:
        run = st.button("Run Analysis", type="primary", use_container_width=True, key="ev_run")

    # ---------- execution ----------
    if run:
        st.session_state["evidence_result"] = None
        st.session_state["evidence_video_result"] = None
        st.session_state["cancel_flag"] = False
        progress = st.progress(0.0, text="Starting…")
        status = st.empty()
        t_start = time.perf_counter()

        try:
            if mode == "Fast classification":
                status.info("Sampling frames and running the classifier…")
                res = infer_video(
                    model, str(source), device, domain_id, cal,
                    n_frames=int(n_frames), use_tta=use_tta, use_flow=use_flow,
                    threshold_override=threshold,
                )
                st.session_state["evidence_video_result"] = res
                progress.progress(1.0, text=f"Done · {res.n_frames_sampled} frames · "
                                            f"{res.elapsed_ms / 1000:.1f}s")
            else:
                base = config.EVIDENCE_OUTPUT_DIR
                run_dir, run_id = new_run_dir(base, source.name)
                limit = int(max_frames) if max_frames else None

                def _progress(frac, idx, total, elapsed):
                    fps = idx / elapsed if elapsed > 0 else 0
                    progress.progress(min(1.0, frac),
                                      text=f"frame {idx:,} / {total:,} · {fps:.1f} fps · {elapsed:.0f}s")

                status.info("Streaming frames through EvidenceModelV8…")
                res = run_evidence_capture(
                    model, source, device, domain_id, cal, run_dir, run_id,
                    threshold_override=threshold, max_frames=limit,
                    progress_cb=_progress,
                    cancel_cb=lambda: st.session_state.get("cancel_flag", False),
                )
                st.session_state["evidence_result"] = res
                progress.progress(1.0, text=f"Done · {res.frames_processed:,} frames · "
                                            f"{res.alert_count} incident(s)")
            status.success(f"Completed in {time.perf_counter() - t_start:.1f}s")
        except Exception as exc:
            progress.empty()
            status.empty()
            ui.callout(f"Inference failed: {type(exc).__name__}: {exc}", "err", title="Run error")
            import traceback
            with st.expander("Traceback"):
                st.code(traceback.format_exc())

    # ---------- results ----------
    vres = st.session_state.get("evidence_video_result")
    eres = st.session_state.get("evidence_result")

    if vres is not None:
        _render_video_result(vres, cal)
    if eres is not None:
        _render_evidence_result(eres, cal)


def _render_video_result(res, cal) -> None:
    ui.section("Video-level result",
               "Aggregate decision from the sampled frames — not a legal finding")
    d = res.to_dict()
    verdict_tone = "err" if res.predicted_theft else "ok"
    calibrated = str(getattr(res, "calibration_mode", "")).lower().startswith("calibrat")
    # NOTE: "SUSPECTED" is deliberate. The model raises suspicion from sampled
    # frames; it does not establish that a theft occurred.
    ui.stat_row([
        {"label": "Verdict",
         "value": "SUSPECTED THEFT" if res.predicted_theft else "NO SUSPICION RAISED",
         "hint": "decision rule satisfied" if res.predicted_theft else "below decision rule",
         "tone": verdict_tone},
        {"label": "Fused score", "value": f"{res.trim_score:.3f}",
         "hint": f"trigger threshold {res.threshold:.2f}", "tone": "info"},
        {"label": "CNN trimmed mean", "value": f"{res.cnn_score:.3f}",
         "hint": "10% trimmed, per-frame mean of 3 TTA", "tone": ""},
        {"label": "Optical flow", "value": f"{res.flow_score:.3f}",
         "hint": "0.20 fusion weight", "tone": ""},
        {"label": "Temporal vote", "value": "PASS" if res.vote_hit else "FAIL",
         "hint": f"{res.votes_required}/{res.vote_window} in any window", "tone": ""},
        {"label": "Decision boundary",
         "value": f"{res.threshold + res.margin:.3f}",
         "hint": f"threshold {res.threshold:.2f} + margin {res.margin:.2f}", "tone": "warn"},
    ])

    # Make the score's status explicit — an uncalibrated score is a ranking
    # signal on an arbitrary scale, not a probability.
    if calibrated:
        ui.callout(
            f"Fused score <b>{res.trim_score:.3f}</b> is a "
            f"<b>calibrated probability</b> (mode: {res.calibration_mode}). It may be read "
            f"as P(predicted class) under the fitted calibration map.",
            "info", title="Score interpretation",
        )
    else:
        ui.callout(
            f"Fused score <b>{res.trim_score:.3f}</b> is an <b>uncalibrated model score</b>, "
            f"not a probability. It ranks clips by suspicion; it does not mean "
            f"&ldquo;{res.trim_score * 100:.0f}% chance of theft&rdquo;. The trigger "
            f"threshold of {res.threshold:.2f} was chosen on this raw scale "
            f"(mode: {res.calibration_mode}).",
            "warn", title="Uncalibrated score — not a probability",
        )

    c1, c2 = st.columns([1.35, 1], gap="medium")
    with c1:
        ui.card_open("Sampled-frame scores",
                     note=f"{res.n_frames_sampled} frames sampled across the clip — "
                          f"not every frame was classified")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[f["timestamp_sec"] for f in d["frame_scores"]],
            y=[f["model_score"] for f in d["frame_scores"]],
            mode="markers+lines", line=dict(color=theme.ACCENT, width=1.6),
            marker=dict(size=6),
            hovertemplate="t=%{x:.2f}s<br>P(theft)=%{y:.3f}<extra></extra>",
            name="frame score",
        ))
        # Trigger threshold and the full decision boundary are drawn separately so
        # the margin is visible rather than implied.
        fig.add_hline(
            y=res.threshold, line=dict(color=theme.WARNING, dash="dash", width=1.4),
            annotation_text=f"trigger {res.threshold:.2f}",
            annotation_position="bottom left",
            annotation_font=dict(size=9, color=theme.WARNING),
        )
        fig.add_hline(
            y=res.threshold + res.margin,
            line=dict(color=theme.ERROR, dash="dot", width=1.2),
            annotation_text=f"decision {res.threshold + res.margin:.2f}",
            annotation_position="top left",
            annotation_font=dict(size=9, color=theme.ERROR),
        )
        fig.update_layout(
            template="plotly_white", height=280, margin=dict(l=8, r=8, t=12, b=8),
            paper_bgcolor=theme.CARD, plot_bgcolor=theme.CARD,
            xaxis=dict(title="source time (s)", gridcolor=theme.GRID),
            # Headroom above 1.0 and a right margin keep values near 1.0 and their
            # annotations inside the plotting area instead of clipping.
            yaxis=dict(title="model score", range=[0, 1.08], gridcolor=theme.GRID,
                       tickformat=".2f"),
            font=dict(family="system-ui", size=11, color=theme.TEXT_SOFT), showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        ui.card_close()
    with c2:
        ui.card_open("Score composition")
        st.plotly_chart(_video_level_chart(res), use_container_width=True,
                        config={"displayModeBar": False})
        ui.kv_table([
            ("Domain", res.domain_label),
            ("Frames sampled", f"{res.n_frames_sampled} of {res.total_frames:,}"),
            ("Duration", f"{res.duration_sec:.1f} s @ {res.fps:.2f} fps"),
            ("Calibration", res.calibration_mode),
            ("Elapsed", f"{res.elapsed_ms / 1000:.2f} s"),
        ])
        ui.card_close()

    with st.expander("Per-frame scores (all TTA variants)"):
        rows = []
        for f in d["frame_scores"]:
            rows.append({
                "frame": f["frame_index"],
                "t (s)": round(f["timestamp_sec"], 2),
                "TTA0": round(f["tta_scores"][0], 4) if len(f["tta_scores"]) > 0 else None,
                "TTA1 (flip)": round(f["tta_scores"][1], 4) if len(f["tta_scores"]) > 1 else None,
                "TTA2 (crop)": round(f["tta_scores"][2], 4) if len(f["tta_scores"]) > 2 else None,
                "mean": round(f["raw_score"], 4),
                "label": f["label"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=260)

    if res.notes:
        ui.callout("<br>".join(res.notes), "warn", title="Run notes")


def _render_evidence_result(res, cal) -> None:
    ui.section("Evidence capture result", "Full-frame streaming with incident extraction")

    covered = res.frames_processed >= res.total_frames
    ui.stat_row([
        {"label": "Suspected incidents", "value": str(res.alert_count),
         "hint": "episodes captured on trigger", "tone": "err" if res.alert_count else "ok"},
        {"label": "Frames processed", "value": f"{res.frames_processed:,}",
         "hint": (f"entire {res.total_frames:,}-frame source"
                  if covered else f"of {res.total_frames:,} in source"),
         "tone": "info"},
        {"label": "Processing speed", "value": f"{res.processing_fps:.1f} fps",
         "hint": f"{res.processing_seconds:.1f}s total", "tone": ""},
        {"label": "Threshold", "value": f"{res.threshold:.2f}",
         "hint": f"margin {res.margin:.2f} · vote {res.votes_required}/{res.vote_window}", "tone": "warn"},
        {"label": "Evidence packages", "value": str(len(res.incidents)),
         "hint": "clip + key frames + CSV/JSON", "tone": ""},
    ])

    # Analyse-the-whole-video vs stopped-early is a different claim. Say which.
    if getattr(res, "stop_reason", "completed") == "frame_limit":
        ui.callout(
            f"Analysis stopped at your <b>frame limit of {res.frames_processed:,}</b>, "
            f"not at the end of the source video ({res.total_frames:,} frames, "
            f"{res.total_frames / max(res.source_fps, 1e-6):.1f} s). Only "
            f"{(res.frames_processed / max(res.total_frames, 1)) * 100:.1f}% of the clip "
            f"was classified. An incident raised here is real model output on those "
            f"frames, but nothing after frame {res.frames_processed:,} was examined.",
            "warn", title="Stopped early — frame limit, not end of video",
        )
    elif getattr(res, "stop_reason", "completed") == "cancelled":
        ui.callout(
            f"Run cancelled after {res.frames_processed:,} of {res.total_frames:,} frames. "
            f"Partial result only.", "warn", title="Cancelled")

    if not res.incidents:
        ui.callout(
            "No suspected-incident triggers fired for this video at the configured threshold. "
            "No evidence package was created — nothing is generated to make the run look "
            "successful. The frame-level scores below are the complete result.",
            "ok", title="No alerts",
        )

    c1, c2 = st.columns([1.25, 1], gap="medium")
    with c1:
        ui.card_open("Frame score timeline", css="accent",
                     note=f"{res.frames_processed:,} frames · threshold {res.threshold:.2f}")
        st.plotly_chart(_score_timeline_plot(res.processed_frames, res.threshold, res.margin),
                        use_container_width=True, config={"displayModeBar": False})
        ui.card_close()
    with c2:
        ui.card_open("Run configuration")
        ui.kv_table([
            ("Run id", res.run_id),
            ("Domain", f"{res.domain_label}"),
            ("Source", f"{res.source_width}×{res.source_height} @ {res.source_fps:.2f} fps"),
            ("Calibration", res.calibration_mode),
            ("Encoder", "H.264 via ffmpeg" if find_ffmpeg() else "OpenCV mp4v fallback"),
            ("Output", str(res.output_dir)),
        ])
        ui.card_close()

    if res.incidents:
        ui.section("Captured incidents", "Each package was created by this run")
        for inc in res.incidents:
            with st.container():
                head = st.columns([0.85, 1.3, 1.3, 1, 1, 1], gap="small")
                tags = ui.pill(f"Suspected incident {inc.incident_number:02d}", "err")
                # Truncation reason is three different facts, not one flag.
                reason = getattr(inc, "truncation_reason", "none")
                if reason == "frame_limit":
                    tags += " " + ui.pill("cut by frame limit", "warn")
                elif reason == "video_end":
                    tags += " " + ui.pill("video ended mid-episode", "warn")
                elif reason == "cancelled":
                    tags += " " + ui.pill("cancelled", "warn")
                head[0].markdown(tags, unsafe_allow_html=True)
                head[1].markdown(
                    f'<div class="cva-mono">buffer {inc.start_frame:,} · '
                    f'<b>trigger {inc.trigger_frame:,}</b> · end {inc.end_frame:,}</div>',
                    unsafe_allow_html=True)
                head[2].markdown(
                    f'<div class="cva-mono">trigger {inc.trigger_time_sec:.2f}s · '
                    f'end {inc.end_time_sec:.2f}s</div>',
                    unsafe_allow_html=True)
                head[3].markdown(f'<div class="cva-mono">peak {inc.peak_score:.3f}</div>',
                                 unsafe_allow_html=True)
                head[4].markdown(f'<div class="cva-mono">mean {inc.mean_score:.3f}</div>',
                                 unsafe_allow_html=True)
                head[5].markdown(
                    f'<div class="cva-mono">{inc.event_frames} frames<br>'
                    f'<span class="cva-tiny">{getattr(inc, "pre_roll_frames", 0)} pre-roll</span></div>',
                    unsafe_allow_html=True)

                if reason == "frame_limit":
                    ui.callout(
                        f"This episode ends at frame {inc.end_frame:,} because the "
                        f"<b>frame limit stopped the run</b>, not because the source "
                        f"video ended. The last "
                        f"{max(0, inc.event_frames - inc.pre_roll_frames)} analysed "
                        f"frames are a truncated episode.",
                        "warn", title="Episode cut by the frame limit",
                    )
                elif reason == "video_end":
                    ui.callout(
                        f"This episode reaches the <b>genuine end of the source video</b> "
                        f"at frame {inc.end_frame:,}; the post-roll could not be "
                        f"captured.", "warn", title="Episode reaches end of video")

                # The trigger frame is the primary evidence: it is the frame whose
                # score satisfied the rule. Pre-roll frames precede it and are only
                # context.
                tc, pc = st.columns([1.1, 1], gap="medium")
                with tc:
                    trig = config.resolve_portable(getattr(inc, "trigger_frame_image", None))
                    if trig and Path(trig).exists():
                        st.image(str(trig), use_container_width=True,
                                 caption=f"TRIGGER frame {inc.trigger_frame:,} · "
                                         f"score {inc.trigger_score:.3f} · "
                                         f"t={inc.trigger_time_sec:.2f}s")
                    pre = [p for p in inc.key_frames
                           if Path(config.resolve_portable(p) or p).exists()
                           and Path(str(config.resolve_portable(p) or p)).name
                           != Path(str(trig)).name] if trig else []
                    if pre:
                        st.markdown(
                            '<div class="cva-tiny">Pre-roll / context frames below — '
                            'these precede the trigger and are buffered history, not the '
                            'event itself.</div>', unsafe_allow_html=True)

                with pc:
                    clip_path = config.resolve_portable(inc.clip)
                    if clip_path and clip_path.exists():
                        ui.video_player(clip_path, key=f"ev_clip_{inc.incident_number}",
                                        caption=f"Evidence clip · {ui.media_note(clip_path)}")
                    else:
                        ui.callout("Clip file missing.", "err")
                    kf = [str(config.resolve_portable(p) or p) for p in inc.key_frames
                          if (config.resolve_portable(p) or Path(p)).exists()]
                    if kf:
                        labels = [
                            f"{Path(p).name.split('_frame')[-1][:6]} · "
                            f"{'trigger' if 'frame' in Path(p).name and str(inc.trigger_frame).zfill(6) in Path(p).name else 'context'}"
                            for p in kf[:4]
                        ]
                        for p, lb in zip(kf[:4], labels):
                            st.image(p, use_container_width=True, caption=lb)
                    dj, dc = st.columns(2, gap="small")
                    if inc.json_path and Path(inc.json_path).exists():
                        dj.download_button("JSON", Path(inc.json_path).read_bytes(),
                                           Path(inc.json_path).name, use_container_width=True,
                                           key=f"dlj_{inc.incident_number}")
                    if inc.csv_path and Path(inc.csv_path).exists():
                        dc.download_button("CSV", Path(inc.csv_path).read_bytes(),
                                           Path(inc.csv_path).name, use_container_width=True,
                                           key=f"dlc_{inc.incident_number}")
                st.markdown("<hr>", unsafe_allow_html=True)

        with st.expander("All evidence key frames"):
            all_kf = [str(config.resolve_portable(p) or p) for inc in res.incidents
                      for p in inc.key_frames if (config.resolve_portable(p) or Path(p)).exists()]
            if all_kf:
                cols = st.columns(5, gap="small")
                for i, p in enumerate(all_kf):
                    with cols[i % 5]:
                        st.image(p, use_container_width=True, caption=Path(p).name[:26])

    # Honest disclosure of what an incident does and does not mean. The classifier
    # is uncalibrated and demonstrably saturates on some footage; an examiner must
    # see both facts next to the alert.
    stats = getattr(res, "score_stats", None) or {}
    disc = [
        "<b>This is a suspected incident, not a proven offence.</b> The classifier "
        "raises suspicion from a frame score; it does not identify a person, an "
        "object or an action, and it cannot establish that a crime occurred.",
        "<b>False positives are expected.</b> The original work recorded a confusion "
        "matrix of 116 TN / <b>64 FP</b> / 10 FN / 690 TP at its calibrated operating "
        "point — roughly 36% of normal validation frames were labelled positive.",
    ]
    if stats.get("saturation_warning"):
        disc.append(
            f"<b>Score saturation on this clip.</b> Across {stats.get('n_frames', 0):,} "
            f"analysed frames the score varied by only std "
            f"{stats.get('std', 0):.4f} (range "
            f"{stats.get('min', 0):.3f}–{stats.get('max', 0):.3f}) and "
            f"{stats.get('fraction_at_or_above_threshold', 0) * 100:.0f}% of frames sat "
            f"at or above the {res.threshold:.2f} threshold. A score that barely moves "
            f"cannot separate an empty scene from an incident, so any alert here should "
            f"be treated as a possible false positive."
        )
    if not str(getattr(res, "calibration_mode", "")).lower().startswith("calibrat"):
        disc.append(
            "<b>Uncalibrated inference.</b> The original pipeline applied a per-domain "
            "isotonic regression before thresholding. Those fitted calibrators were "
            "never saved with the checkpoint, so this run thresholds the raw softmax at "
            "a provisional value. The historical 91.59% frame / 93.18% video accuracy "
            "figures therefore do <i>not</i> describe this configuration."
        )
    disc.append(
        "<b>Training-domain limit.</b> The checkpoint was trained on street-level and "
        "retail CCTV. It was not trained on laundromat or store-room scenes shot from "
        "this angle, and its output on such footage is not covered by any validation."
    )
    ui.callout("<br><br>".join(disc), "warn",
               title="What a suspected incident does NOT mean")

    ui.section("Exports", "Run-level reports")
    _downloads(res)

    if res.notes:
        ui.callout("<br>".join(res.notes), "warn", title="Run notes")

    with st.expander("Frame-level data table"):
        df = pd.DataFrame(res.processed_frames)
        st.dataframe(df, use_container_width=True, height=320)

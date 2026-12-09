"""Model Performance — historical evaluation read from the real repository reports."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config, ui
from core.historical import (
    load_evidence_historical,
    load_zone_historical_report,
)
from core.model_registry import load_registry

CAVEAT = (
    "Every figure on this page comes from the original evaluation reports written during "
    "the internship. They describe the original calibrated pipeline, not this application, "
    "and they are not re-measured here. Where the report has no value, the field shows "
    "“not available” instead of a guess."
)


def _confusion_heatmap(cm: dict) -> go.Figure:
    tn, fp = cm.get("tn", 0), cm.get("fp", 0)
    fn, tp = cm.get("fn", 0), cm.get("tp", 0)
    z = [[tn, fp], [fn, tp]]
    text = [[f"TN<br>{tn}", f"FP<br>{fp}"], [f"FN<br>{fn}", f"TP<br>{tp}"]]
    fig = go.Figure(go.Heatmap(
        z=z, text=text, texttemplate="%{text}", textfont=dict(size=14, color="#e8eef6"),
        colorscale=[[0, "#101a26"], [0.5, "#12384a"], [1, "#1c94b3"]],
        showscale=False, xgap=3, ygap=3,
        hovertemplate="%{text}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark", height=300,
        margin=dict(l=8, r=8, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="predicted", tickvals=[0, 1], ticktext=["Normal", "Theft"],
                   side="top", gridcolor="rgba(0,0,0,0)"),
        yaxis=dict(title="actual", tickvals=[0, 1], ticktext=["Normal", "Theft"],
                   autorange="reversed", gridcolor="rgba(0,0,0,0)"),
        font=dict(family="system-ui", size=11, color="#c3cfdd"),
    )
    return fig


def _auc_comparison(auc_val, auc_test) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Validation", "Test"],
        y=[auc_val, auc_test],
        marker_color=["#35c6e8", "#e6a33c"],
        text=[f"{auc_val:.4f}" if auc_val is not None else "n/a",
              f"{auc_test:.4f}" if auc_test is not None else "n/a"],
        textposition="outside", width=0.45,
    ))
    fig.update_layout(
        template="plotly_dark", height=250, margin=dict(l=8, r=8, t=14, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,20,32,0.6)",
        yaxis=dict(range=[0, 1.05], title="ROC AUC", gridcolor="rgba(255,255,255,0.06)"),
        font=dict(family="system-ui", size=11, color="#c3cfdd"), showlegend=False,
    )
    return fig


def _zone_score_chart(rows: list[dict]) -> go.Figure:
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for cat, colour in (("Snatching", "#e25555"), ("NonSnatching", "#4d8ef7"),
                        ("Crowded", "#e6a33c")):
        sub = df[df.get("category") == cat] if "category" in df.columns else df.iloc[0:0]
        if sub.empty:
            continue
        fig.add_trace(go.Box(
            y=pd.to_numeric(sub.get("video_score", []), errors="coerce"),
            name=cat, marker_color=colour, boxpoints="all", jitter=0.4, pointpos=0,
        ))
    fig.update_layout(
        template="plotly_dark", height=300, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,20,32,0.6)",
        yaxis=dict(title="video_score (heuristic)", gridcolor="rgba(255,255,255,0.06)"),
        font=dict(family="system-ui", size=11, color="#c3cfdd"), showlegend=False,
    )
    return fig


def _violation_chart(rows: list[dict]) -> go.Figure:
    df = pd.DataFrame(rows)
    fig = go.Figure()
    if "category" in df.columns:
        for cat, colour in (("Snatching", "#e25555"), ("NonSnatching", "#4d8ef7"),
                            ("Crowded", "#e6a33c")):
            sub = df[df["category"] == cat]
            if sub.empty:
                continue
            fig.add_trace(go.Bar(
                x=sub["video"].astype(str).str[:22],
                y=pd.to_numeric(sub["total_violations"], errors="coerce"),
                name=cat, marker_color=colour,
            ))
    fig.update_layout(
        template="plotly_dark", height=320, margin=dict(l=8, r=8, t=12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,20,32,0.6)",
        yaxis=dict(title="rule alerts per video", gridcolor="rgba(255,255,255,0.06)"),
        xaxis=dict(showticklabels=False, title="videos"),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
        font=dict(family="system-ui", size=11, color="#c3cfdd"),
    )
    return fig


def render(device) -> None:
    ui.page_title(
        "Model Performance",
        "Evaluation results read directly from the original reports in the repository",
    )

    ui.callout(CAVEAT, "warn", title="These are historical measurements")

    registry = load_registry()
    models = {m["id"]: m for m in registry.get("models", [])}
    hist = load_evidence_historical()

    tabs = st.tabs([
        "Module A · Evidence Capture",
        "Module D · Zone Violation",
        "Model architecture",
        "Evaluation limitations",
    ])

    # ================= MODULE A =================
    with tabs[0]:
        if not hist.available:
            ui.callout(
                "accuracy_summary.json was not found, so no Module A metrics can be shown. "
                f"Expected at {config.rel(config.EVIDENCE_ACCURACY_SUMMARY)}.",
                "err", title="Report missing",
            )
        else:
            m = hist.metrics()
            st.markdown(
                f'<div class="cva-tiny">Source: <span class="cva-mono">'
                f'{ui.esc(hist.path)}</span> · version {ui.esc(hist.version or "?")} · '
                f'run {ui.esc(hist.timestamp or "?")}</div>',
                unsafe_allow_html=True,
            )
            ui.spacer(0.4)

            ui.stat_row([
                {"label": "Frame accuracy", "value": ui.fmt_pct(hist.frame_accuracy, 2, False),
                 "hint": "frame-level test split", "tone": "info"},
                {"label": "Video accuracy",
                 "value": ui.fmt_pct(hist.video_accuracy, 2, False),
                 "hint": f"{hist.video_correct}/{hist.video_total} videos correct" if hist.video_total else "",
                 "tone": "ok" if (hist.video_accuracy or 0) > 90 else "warn"},
                {"label": "Test AUC", "value": f"{hist.auc_test:.4f}" if hist.auc_test else "—",
                 "hint": "held-out test split", "tone": "warn"},
                {"label": "Validation AUC", "value": f"{hist.auc_val:.4f}" if hist.auc_val else "—",
                 "hint": "validation split", "tone": "info"},
                {"label": "F1 (theft)",
                 "value": f"{m['f1']:.3f}" if m["f1"] is not None else "—",
                 "hint": "derived from the stored confusion matrix", "tone": ""},
            ])

            c1, c2 = st.columns([1, 1], gap="medium")
            with c1:
                ui.card_open("Confusion matrix", note="Labels: normal / theft")
                if hist.confusion:
                    st.plotly_chart(_confusion_heatmap(hist.confusion), use_container_width=True,
                                    config={"displayModeBar": False})
                else:
                    st.info("No confusion matrix stored in the report.")
                ui.card_close()
            with c2:
                ui.card_open("AUC — validation vs test", note="The gap is a real overfitting signal")
                st.plotly_chart(_auc_comparison(hist.auc_val, hist.auc_test),
                                use_container_width=True, config={"displayModeBar": False})
                if hist.auc_val and hist.auc_test:
                    gap = hist.auc_val - hist.auc_test
                    ui.callout(
                        f"Validation AUC {hist.auc_val:.4f} versus test AUC {hist.auc_test:.4f} "
                        f"— a gap of {gap:.4f}. This is the generalisation gap the original "
                        f"report itself flagged, and it is left visible rather than smoothed over. "
                        f"It means the model's ranking quality dropped substantially on unseen data.",
                        "warn",
                    )
                ui.card_close()

            ui.section("Class-wise metrics", "Computed from the stored counts, not re-measured")
            pr = st.columns(4, gap="small")
            items = [
                ("Precision (theft)", m["precision"], "TP / (TP + FP)"),
                ("Recall (theft)", m["recall"], "TP / (TP + FN)"),
                ("Specificity (normal)", m["specificity"], "TN / (TN + FP)"),
                ("Accuracy", m["accuracy_from_cm"], "(TP + TN) / total"),
            ]
            for col, (label, value, hint) in zip(pr, items):
                with col:
                    st.markdown(ui.stat(
                        label,
                        f"{value:.4f}" if value is not None else "—",
                        hint, "info",
                    ), unsafe_allow_html=True)

            ui.callout(
                f"Class imbalance is visible in the matrix: {hist.confusion.get('tp', 0)} theft "
                f"frames against {hist.confusion.get('tn', 0)} normal frames, with "
                f"{hist.confusion.get('fn', 0)} false negatives and "
                f"{hist.confusion.get('fp', 0)} false positives. High recall is paired with much "
                f"lower specificity ({(m['specificity'] or 0):.3f}), so the model leans toward "
                f"flagging normal activity. That trade-off is a property of the trained model, "
                f"not of this interface.",
                "info", title="Reading the matrix honestly",
            )

            if hist.thresholds:
                ui.section("Calibrated thresholds from the original run")
                cols = st.columns(len(hist.thresholds), gap="small")
                for col, (k, v) in zip(cols, hist.thresholds.items()):
                    with col:
                        st.markdown(ui.stat(
                            k.capitalize(), f"{float(v):.2f}",
                            "isotonic-calibrated · not reproduced here", "warn",
                        ), unsafe_allow_html=True)
                ui.callout(
                    "These thresholds were selected after fitting per-domain isotonic "
                    "regression. Those fitted objects were never serialised, so this build runs "
                    "uncalibrated at a provisional raw threshold. Applying these numbers to raw "
                    "softmax output would be a category error, so the application does not.",
                    "warn", title="Threshold provenance",
                )

            with st.expander("Raw accuracy_summary.json"):
                st.json(hist.raw)

    # ================= MODULE D =================
    with tabs[1]:
        rows = load_zone_historical_report()
        if not rows:
            ui.callout(
                "accuracy_report.csv was not found, so no Module D numbers are shown. "
                f"Expected at {config.rel(config.ZONE_ACCURACY_REPORT)}.",
                "err", title="Report missing",
            )
        else:
            df = pd.DataFrame(rows)
            st.markdown(
                f'<div class="cva-tiny">Source: <span class="cva-mono">'
                f'{ui.esc(config.rel(config.ZONE_ACCURACY_REPORT))}</span> · {len(df)} videos</div>',
                unsafe_allow_html=True,
            )

            numeric = df.copy()
            for c in ("detection_rate", "avg_conf", "avg_persons", "consistency",
                      "total_violations", "violation_rate", "video_score"):
                if c in numeric.columns:
                    numeric[c] = pd.to_numeric(numeric[c], errors="coerce")

            total_alert = int(numeric["total_violations"].fillna(0).sum()) if "total_violations" in numeric else 0
            cats = numeric["category"].value_counts() if "category" in numeric else pd.Series()

            ui.stat_row([
                {"label": "Videos evaluated", "value": str(len(df)),
                 "hint": " · ".join(f"{k} {v}" for k, v in cats.items())[:46], "tone": "info"},
                {"label": "Mean detection rate",
                 "value": f"{numeric['detection_rate'].mean():.3f}" if "detection_rate" in numeric else "—",
                 "hint": "frames with ≥1 person", "tone": ""},
                {"label": "Mean confidence",
                 "value": f"{numeric['avg_conf'].mean():.3f}" if "avg_conf" in numeric else "—",
                 "hint": "person box confidence", "tone": ""},
                {"label": "Total rule alerts", "value": f"{total_alert:,}",
                 "hint": "heuristic firings, not errors", "tone": "warn"},
                {"label": "Mean video_score",
                 "value": f"{numeric['video_score'].mean():.3f}" if "video_score" in numeric else "—",
                 "hint": "0.50·det + 0.30·conf + 0.20·consistency", "tone": ""},
            ])

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                ui.card_open("video_score distribution by category")
                st.plotly_chart(_zone_score_chart(rows), use_container_width=True,
                                config={"displayModeBar": False})
                ui.card_close()
            with c2:
                ui.card_open("Rule alerts per video")
                st.plotly_chart(_violation_chart(rows), use_container_width=True,
                                config={"displayModeBar": False})
                ui.card_close()

            ui.callout(
                "Read this table carefully. The <b>video_score</b> is a weighted blend of "
                "detection rate, mean confidence and detection consistency — it measures how "
                "well the detector saw people, not whether the pipeline correctly identified a "
                "crime. Violation counts are rule firings. High counts on NonSnatching and "
                "Crowded clips are a known characteristic of these heuristics and are shown "
                "rather than hidden.",
                "warn", title="What these columns actually mean",
            )

            ui.section("Per-video table")
            show = [c for c in ("video", "category", "total_frames", "detection_rate",
                                "avg_conf", "avg_persons", "consistency", "total_violations",
                                "violation_rate", "video_score") if c in numeric.columns]
            st.dataframe(numeric[show], use_container_width=True, height=420)
            st.download_button("accuracy_report.csv", open(config.ZONE_ACCURACY_REPORT, "rb").read(),
                               "accuracy_report.csv", key="mp_dl_zone")

    # ================= ARCHITECTURE =================
    with tabs[2]:
        ev = models.get("evidence_capture_v8", {})
        zv = models.get("zone_violation_yolo", {})

        ui.section("Module A · EvidenceModelV8")
        ui.kv_table([
            ("Backbone", "EfficientNet-B0 (torchvision), features only"),
            ("Feature dimension", "1280 (adaptive average pool)"),
            ("Domain conditioning", "per-domain scale (init 1.0) and bias (init 0.0) embeddings, "
                                    f"{config.EVIDENCE_NUM_DOMAINS} domains"),
            ("Classifier head", "Dropout 0.55 → Linear 1280→384 → BatchNorm → SiLU → "
                                "Dropout 0.35 → Linear 384→128 → BatchNorm → SiLU → "
                                "Dropout 0.20 → Linear 128→2"),
            ("Auxiliary head", "Linear 1280→256 → ReLU → Dropout 0.30 → Linear 256→3 "
                               "(domain classification with gradient reversal during training)"),
            ("Output", "2 logits → softmax → P(theft)"),
            ("Parameters", f"{ev.get('parameter_count', 0):,}"),
            ("Checkpoint", ev.get("checkpoint_file", "—").split("/")[-1]),
            ("SHA-256", (ev.get("checkpoint_sha256") or "")[:32] + "…"),
        ])

        ui.section("Module D · YOLO person detector")
        meta = zv.get("checkpoint_metadata", {})
        ui.kv_table([
            ("Task", str(zv.get("task", "detect"))),
            ("Architecture", zv.get("architecture", "—")),
            ("Classes", str(meta.get("class_names", {0: "person"}))),
            ("Parameters", f"{meta.get('parameter_count', 0):,}"),
            ("Training base", str(meta.get("trained_from", "—"))),
            ("Input size", str(meta.get("train_imgsz", "—"))),
            ("Ultralytics version", str(meta.get("ultralytics_version", "—"))),
            ("Checkpoint", zv.get("checkpoint_file", "—").split("/")[-1]),
            ("SHA-256", (zv.get("checkpoint_sha256") or "")[:32] + "…"),
        ])

        tm = zv.get("training_metrics_from_checkpoint", {})
        if tm:
            ui.section("Metrics stored inside the YOLO checkpoint")
            cols = st.columns(4, gap="small")
            keep = [(k, v) for k, v in tm.items()
                    if k.startswith("metrics/") and isinstance(v, (int, float))]
            for col, (k, v) in zip(cols, keep[:4]):
                with col:
                    st.markdown(ui.stat(
                        k.replace("metrics/", "").replace("(B)", ""),
                        f"{v:.4f}", "validation split of the training run", "info",
                    ), unsafe_allow_html=True)
            ui.callout(
                "These were computed by Ultralytics during training on the model's own "
                "validation split. They describe person-detection quality and say nothing "
                "about zone-violation correctness.",
                "info", title="Scope of these metrics",
            )

    # ================= LIMITATIONS =================
    with tabs[3]:
        ui.callout(
            "These limits are structural, not minor caveats. An examiner should be told them "
            "before any number is quoted.",
            "warn", title="Evaluation limitations",
        )
        limits = [
            ("Calibration not reproducible",
             "The original pipeline calibrated scores with per-domain isotonic regression that "
             "was never serialised. This build thresholds raw softmax output at a provisional "
             "value, so the historical accuracy figures do <b>not</b> describe this "
             "configuration."),
            ("No live accuracy is computed",
             "The application has no ground-truth labels for uploaded videos, so it reports model "
             "scores and rule firings only. Any accuracy figure presented as 'live' would be "
             "fabricated, and none is shown."),
            ("Domain selection is manual",
             "The original code inferred the domain from Kaggle dataset paths. Uploaded files have "
             "no such path, so the user picks the domain explicitly. There is no validated "
             "automatic domain recognition."),
            ("Validation/test AUC gap",
             f"Validation AUC {hist.auc_val} versus test AUC {hist.auc_test} on the stored "
             f"report. The model generalises noticeably worse than validation suggested."),
            ("Class imbalance",
             "The confusion matrix is dominated by theft frames, and specificity is much lower "
             "than recall. The classifier is biased toward flagging."),
            ("Zone heuristics are not learned",
             "Victim/suspect labels, zone assignment and alert triggers are hand-written rules. "
             "They were never trained and were never validated against labelled crime events."),
            ("Module B and C have no ground truth",
             "Their archived metrics are NaN because no ground-truth CSV was supplied. They are "
             "reported as unavailable rather than as scores."),
            ("Detector scope",
             "Module D's network detects persons only. It is not a crime classifier, and its "
             "mAP figures measure person detection, not incident detection."),
        ]
        for title, text in limits:
            st.markdown(
                f'<div class="cva-callout warn"><span class="ttl">{ui.esc(title)}</span>{text}</div>',
                unsafe_allow_html=True,
            )

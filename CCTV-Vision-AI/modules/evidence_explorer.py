"""Evidence Explorer — unified browser for historical and newly generated evidence."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import streamlit as st

from core import config, ui
from core.historical import HISTORICAL, discover_media
from core.paths import human_size, read_json

LIVE = "LIVE"


def _scan_live_evidence() -> list[dict]:
    out = []
    base = Path(config.EVIDENCE_OUTPUT_DIR)
    if not base.exists():
        return out
    for run_dir in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not run_dir.is_dir() or run_dir.name.startswith("_"):
            continue
        summary = read_json(run_dir / "reports" / "run_summary.json")
        if not summary:
            continue
        out.append({
            "kind": LIVE,
            "module": "A · Evidence Capture",
            "run_id": summary.get("run_id", run_dir.name),
            "video": summary.get("video", "?"),
            "generated_at": summary.get("generated_at", "?"),
            "incidents": summary.get("suspected_incidents", 0),
            "frames": summary.get("frames_processed", 0),
            "detail": summary,
            "run_dir": str(run_dir),
        })
    return out


def _scan_live_zone() -> list[dict]:
    out = []
    base = Path(config.ZONE_OUTPUT_DIR)
    if not base.exists():
        return out
    for run_dir in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not run_dir.is_dir() or run_dir.name.startswith("_"):
            continue
        summary = read_json(run_dir / "reports" / "run_summary.json")
        if not summary:
            continue
        out.append({
            "kind": LIVE,
            "module": "D · Zone Violation",
            "run_id": summary.get("run_id", run_dir.name),
            "video": summary.get("video", "?"),
            "generated_at": summary.get("generated_at", "?"),
            "incidents": summary.get("grouped_incidents", 0),
            "frames": summary.get("frames_processed", 0),
            "detail": summary,
            "run_dir": str(run_dir),
        })
    return out


def _scan_historical() -> list[dict]:
    out = []
    for asset in discover_media():
        if asset.size_bytes == 0:
            continue
        out.append({
            "kind": HISTORICAL,
            "module": {"A": "A · Evidence Capture", "B": "B · Interaction",
                       "C": "Occlusion Recovery", "?": "unknown"}.get(asset.module, asset.module),
            "run_id": Path(asset.path).parent.name,
            "video": Path(asset.path).stem,
            "generated_at": "original Kaggle run",
            "incidents": None,
            "frames": None,
            "detail": {"note": asset.note, "path": config.rel(asset.path),
                       "size": human_size(asset.size_bytes)},
            "run_dir": str(Path(asset.path).parent),
            "media": asset.path,
        })
    # historical Module A incident metadata folders
    for folder in Path(config.TASK1_DIR / "FULL_FILES").glob("*/**/"):
        jsons = list(folder.glob("*_evidence_*.json"))
        if not jsons:
            continue
        meta = read_json(jsons[0]) or {}
        out.append({
            "kind": HISTORICAL,
            "module": "A · Evidence Capture",
            "run_id": folder.parent.name,
            "video": meta.get("video", folder.name),
            "generated_at": meta.get("timestamp", "original Kaggle run"),
            "incidents": 1,
            "frames": meta.get("total_frames_captured"),
            "detail": meta,
            "run_dir": str(folder),
            "media": config.resolve_portable(meta.get("clip_path")),
        })
    return out


def _zip_case(folder: Path) -> bytes | None:
    if not folder.exists():
        return None
    buf = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".csv", ".json", ".txt", ".jpg", ".png"}:
                continue
            total += p.stat().st_size
            if total > 120e6:
                break
            zf.write(p, p.relative_to(folder))
    return buf.getvalue() if buf.getbuffer().nbytes else None


def render(device) -> None:
    ui.page_title(
        "Evidence Explorer",
        "Historical archive and newly generated evidence in one place — clearly separated",
    )

    live_ev = _scan_live_evidence()
    live_zv = _scan_live_zone()
    hist = _scan_historical()
    live = live_ev + live_zv

    ui.stat_row([
        {"label": "Live runs (this machine)", "value": str(len(live)),
         "hint": "evidence capture + zone violation", "tone": "ok" if live else ""},
        {"label": "Historical records", "value": str(len(hist)),
         "hint": "original internship outputs", "tone": "warn"},
        {"label": "Evidence capture runs", "value": str(len(live_ev)),
         "hint": config.rel(config.EVIDENCE_OUTPUT_DIR), "tone": "info"},
        {"label": "Zone runs", "value": str(len(live_zv)),
         "hint": config.rel(config.ZONE_OUTPUT_DIR), "tone": "info"},
    ])

    ui.callout(
        f"<b>LIVE</b> records were written by inference runs on this machine and live under "
        f"<span class='cva-mono'>{ui.esc(config.rel(config.OUTPUT_ROOT))}/</span>. "
        f"<b>HISTORICAL</b> records are the original internship outputs, read in place from the "
        f"repository and never modified. A historical record can never appear as a live run, "
        f"and its annotated video is an output of the original pipeline — not raw footage.",
        "info", title="Two distinct sources",
    )

    mode = st.radio(
        "Source", ["All", "Live only", "Historical only"],
        horizontal=True, key="ee_mode", label_visibility="collapsed",
    )
    pool = live if mode == "Live only" else hist if mode == "Historical only" else live + hist

    if not pool:
        ui.callout(
            "No records yet. Run Immediate Evidence Capture or Zone Violation Detection to "
            "produce live evidence.",
            "info", title="Empty",
        )
        return

    f1, f2 = st.columns([1, 2], gap="small")
    with f1:
        modules = sorted({r["module"] for r in pool})
        mod = st.selectbox("Module", ["All"] + modules, key="ee_mod")
    with f2:
        q = st.text_input("Search by video or run id", key="ee_q")

    filtered = pool
    if mod != "All":
        filtered = [r for r in filtered if r["module"] == mod]
    if q.strip():
        ql = q.strip().lower()
        filtered = [r for r in filtered
                    if ql in str(r["video"]).lower() or ql in str(r["run_id"]).lower()]

    st.markdown(f'<div class="cva-tiny">{len(filtered)} record(s)</div>', unsafe_allow_html=True)

    labels = []
    for r in filtered:
        tag = "LIVE" if r["kind"] == LIVE else "HIST"
        labels.append(f"[{tag}] {r['module']} · {r['video']} · {r['generated_at']}")

    pick = st.selectbox("Select a record", range(len(filtered)),
                        format_func=lambda i: labels[i], key="ee_pick")
    rec = filtered[pick]
    detail = rec["detail"]
    is_live = rec["kind"] == LIVE

    st.markdown(
        ui.pill_row([
            ("LIVE — generated on this machine" if is_live else "HISTORICAL — original output",
             "ok" if is_live else "warn"),
            (rec["module"], "info"),
            (f"run {rec['run_id']}", "info"),
            (rec["generated_at"], "info"),
        ]),
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.3, 1], gap="medium")

    with left:
        ui.card_open("Media")
        run_dir = Path(rec["run_dir"])

        clip = None
        if is_live:
            if rec["module"].startswith("A"):
                clips = sorted((run_dir / "clips").glob("*.mp4"))
                clip = clips[0] if clips else None
            else:
                av = config.resolve_portable(detail.get("annotated_video") or
                                             detail.get("output_video"))
                clip = av if av and av.exists() else None
        else:
            cand = config.resolve_portable(rec.get("media"))
            clip = cand if cand and cand.exists() else None

        if clip and clip.exists():
            st.video(str(clip))
            st.markdown(
                f'<div class="cva-tiny">{ui.esc(clip.name)} · '
                f'{human_size(clip.stat().st_size)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("No video recorded for this entry.")

        # evidence frames
        frames_dir = run_dir / "evidence_frames"
        imgs = sorted(frames_dir.glob("*.jpg")) if frames_dir.exists() else []
        if not imgs:
            imgs = sorted((run_dir / "snapshots").glob("*.jpg")) if (run_dir / "snapshots").exists() else []
        if not imgs and not is_live:
            imgs = sorted(run_dir.glob("*.jpg"))
        if imgs:
            st.markdown('<div class="cva-spacer-sm"></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="cva-card-title">Evidence frames ({len(imgs)})</div>',
                        unsafe_allow_html=True)
            cols = st.columns(min(3, len(imgs)), gap="small")
            for i, p in enumerate(imgs[:6]):
                with cols[i % len(cols)]:
                    st.image(str(p), use_container_width=True, caption=p.name[:28])
        ui.card_close()

    with right:
        ui.card_open("Metadata")
        if is_live:
            rows = [(k, v) for k, v in detail.items()
                    if not isinstance(v, (list, dict)) and k not in
                    ("notes", "config_used", "model_info", "output_video_info")]
            ui.kv_table([(str(k).replace("_", " "), v) for k, v in rows][:18])
        else:
            ui.kv_table([
                ("Source", "original internship repository"),
                ("Module", rec["module"]),
                ("Video", rec["video"]),
                ("Location", detail.get("path", rec["run_dir"])),
                ("Note", detail.get("note", "—")),
            ])
        ui.card_close()

        st.markdown('<div class="cva-spacer-sm"></div>', unsafe_allow_html=True)

        ui.card_open("Reports & export")
        files = []
        for sub in ("reports", "clips", ""):
            d = run_dir / sub if sub else run_dir
            if d.exists():
                files.extend([p for p in sorted(d.glob("*"))
                              if p.is_file() and p.suffix.lower() in
                              (".csv", ".json", ".txt", ".jpg", ".png")])
        seen = set()
        uniq = []
        for p in files:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        for p in uniq[:8]:
            st.download_button(
                f"{p.name} · {human_size(p.stat().st_size)}",
                p.read_bytes(), p.name, use_container_width=True,
                key=f"ee_dl_{rec['run_id']}_{p.name}",
            )
        if not uniq:
            st.caption("No report files found.")

        zbytes = _zip_case(run_dir)
        if zbytes:
            st.download_button(
                f"Export whole case (.zip · {human_size(len(zbytes))})",
                zbytes, f"{rec['run_id']}_case.zip", use_container_width=True,
                key=f"ee_zip_{rec['run_id']}",
            )
        ui.card_close()

    with st.expander("Raw record JSON"):
        st.json(detail)

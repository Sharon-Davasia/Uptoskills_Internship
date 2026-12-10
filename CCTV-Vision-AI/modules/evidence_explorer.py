"""Evidence Explorer — unified browser for historical and newly generated evidence."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import streamlit as st

from core import config, privacy, ui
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


# Every artefact a case archive may legitimately contain. Video was previously
# missing from this set, so exported ZIPs silently contained no MP4 at all.
CASE_ARCHIVE_SUFFIXES = {
    ".mp4", ".avi", ".mov", ".mkv",           # video evidence
    ".jpg", ".jpeg", ".png", ".bmp",          # key frames / stills
    ".csv", ".json", ".txt", ".md", ".log",   # tabular + documentation
}

# Soft ceiling for a single download. Exceeding it no longer truncates silently:
# files that do not fit are listed in the manifest and reported in the UI.
CASE_ARCHIVE_SOFT_LIMIT = 400e6


def _case_manifest(folder: Path) -> tuple[list[Path], list[tuple[str, str]]]:
    """Split the case folder into (included, [(excluded_path, reason)])."""
    included: list[Path] = []
    excluded: list[tuple[str, str]] = []
    total = 0
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        # Only ever this case folder — never a sibling or the shared historical root.
        try:
            rel = p.relative_to(folder)
        except ValueError:
            continue
        if p.name.startswith("."):
            excluded.append((str(rel), "hidden file"))
            continue
        if p.suffix.lower() not in CASE_ARCHIVE_SUFFIXES:
            excluded.append((str(rel), f"unsupported type {p.suffix or '(none)'}"))
            continue
        try:
            size = p.stat().st_size
        except OSError as exc:
            excluded.append((str(rel), f"unreadable ({type(exc).__name__})"))
            continue
        if size == 0:
            excluded.append((str(rel), "zero-byte file"))
            continue
        if total + size > CASE_ARCHIVE_SOFT_LIMIT:
            excluded.append((str(rel), "exceeds archive size limit"))
            continue
        included.append(p)
        total += size
    return included, excluded


def _zip_case(folder: Path) -> tuple[bytes | None, dict]:
    """Build a ZIP of one case, with a manifest describing exactly what is inside.

    Returns ``(payload, report)``. ``report`` lists included and excluded files so
    the caller can state precisely what the archive contains — no silent gaps.
    """
    report: dict = {"included": [], "excluded": [], "bytes": 0, "complete": True}
    if not folder.exists():
        return None, report

    included, excluded = _case_manifest(folder)
    report["excluded"] = excluded
    report["complete"] = not excluded

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in included:
            rel = p.relative_to(folder)
            zf.write(p, rel)
            report["included"].append(str(rel))

        # A manifest lives inside the archive so it survives being emailed on.
        lines = [
            "CCTV Vision AI — case export manifest",
            "",
            f"case folder : {folder.name}",
            f"files       : {len(report['included'])} included, "
            f"{len(report['excluded'])} excluded",
            "",
            "INCLUDED",
        ]
        lines += [f"  + {n}" for n in report["included"]] or ["  (none)"]
        lines += ["", "EXCLUDED"]
        lines += [f"  - {n}  [{why}]" for n, why in report["excluded"]] or ["  (none)"]
        lines += [
            "",
            "Generated by the Evidence Explorer. Excluded files are absent from this",
            "archive; the originals remain untouched on disk.",
        ]
        zf.writestr("EXPORT_MANIFEST.txt", "\n".join(lines) + "\n")

    report["bytes"] = buf.getbuffer().nbytes
    return (buf.getvalue() if buf.getbuffer().nbytes else None), report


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
            ui.video_player(clip, key=f"ex_video_{clip.name}",
                            caption=f"Evidence clip · {ui.media_note(clip)}")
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
                              CASE_ARCHIVE_SUFFIXES])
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

        zbytes, zreport = _zip_case(run_dir)
        if zbytes:
            n_video = sum(1 for n in zreport["included"]
                          if n.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))
            st.download_button(
                f"Export whole case (.zip · {human_size(len(zbytes))})",
                zbytes, f"{rec['run_id']}_case.zip", use_container_width=True,
                key=f"ee_zip_{rec['run_id']}",
            )
            st.caption(
                f"{len(zreport['included'])} file(s) incl. {n_video} video · "
                f"manifest inside archive"
            )
            if zreport["excluded"]:
                # Never let a partial archive look complete.
                detail_lines = "<br>".join(
                    f"· <code>{ui.esc(n)}</code> — {ui.esc(why)}"
                    for n, why in zreport["excluded"][:12]
                )
                ui.callout(
                    f"This archive is <b>partial</b>. {len(zreport['excluded'])} file(s) "
                    f"were deliberately left out and are listed in the archive's "
                    f"<code>EXPORT_MANIFEST.txt</code>:<br>{detail_lines}",
                    "warn", title="Partial export",
                )
        else:
            ui.callout("Nothing exportable was found for this case.", "warn")
        ui.card_close()

    with st.expander("Raw record JSON"):
        # Historical metadata still carries the absolute paths recorded at the
        # time of the original run; the original files are left untouched and the
        # *presentation* is sanitised instead.
        st.json(privacy.sanitize_mapping(detail) if isinstance(detail, dict) else detail)
        st.caption("Paths shown repository-relative. Records on disk are unmodified.")

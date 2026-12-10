"""
Readers for the original internship artefacts.

Everything here is READ-ONLY and returns data exactly as stored. Every accessor
tags its payload with `execution_mode = "HISTORICAL"` so the UI cannot present an
archived result as a new inference run.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core import config

HISTORICAL = "HISTORICAL — original internship output"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return json.load(fh)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Module A — V8 historical evaluation (accuracy_summary.json)
# ---------------------------------------------------------------------------
@dataclass
class EvidenceHistorical:
    available: bool
    path: str
    raw: dict = field(default_factory=dict)
    frame_accuracy: float | None = None
    video_accuracy: float | None = None
    video_correct: int | None = None
    video_total: int | None = None
    auc_test: float | None = None
    auc_val: float | None = None
    confusion: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    per_video: list[dict] = field(default_factory=list)
    version: str | None = None
    timestamp: str | None = None
    execution_mode: str = HISTORICAL

    def metrics(self) -> dict:
        """Derived metrics computed ONLY from values present in the report."""
        tn = self.confusion.get("tn")
        fp = self.confusion.get("fp")
        fn = self.confusion.get("fn")
        tp = self.confusion.get("tp")
        out: dict[str, Any] = {
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": None, "recall": None, "f1": None,
            "specificity": None, "accuracy_from_cm": None,
        }
        if None not in (tp, fp, fn, tn):
            total = tp + fp + fn + tn
            out["precision"] = tp / (tp + fp) if (tp + fp) else None
            out["recall"] = tp / (tp + fn) if (tp + fn) else None
            out["specificity"] = tn / (tn + fp) if (tn + fp) else None
            if out["precision"] is not None and out["recall"] is not None:
                p, r = out["precision"], out["recall"]
                out["f1"] = 2 * p * r / (p + r) if (p + r) else None
            out["accuracy_from_cm"] = (tp + tn) / total if total else None
        return out


def load_evidence_historical() -> EvidenceHistorical:
    path = Path(config.EVIDENCE_ACCURACY_SUMMARY)
    data = _read_json(path)
    if not isinstance(data, dict):
        return EvidenceHistorical(available=False, path=config.rel(path))

    def g(*keys, default=None):
        for k in keys:
            if k in data and data[k] is not None:
                return data[k]
        return default

    confusion_raw = g("confusion_matrix", "confusion", default={}) or {}
    confusion = {}
    for key in ("tn", "fp", "fn", "tp"):
        if key in confusion_raw:
            confusion[key] = confusion_raw[key]
        elif key.upper() in confusion_raw:
            confusion[key] = confusion_raw[key.upper()]
        elif isinstance(confusion_raw, (list, tuple)) and len(confusion_raw) == 2:
            # sklearn-style [[tn, fp], [fn, tp]]
            try:
                confusion["tn"] = int(confusion_raw[0][0])
                confusion["fp"] = int(confusion_raw[0][1])
                confusion["fn"] = int(confusion_raw[1][0])
                confusion["tp"] = int(confusion_raw[1][1])
            except Exception:
                pass

    per_video = g("per_video", "video_results", "videos", default=[]) or []
    if isinstance(per_video, dict):
        per_video = [{"video": k, **v} if isinstance(v, dict) else {"video": k, "value": v}
                     for k, v in per_video.items()]

    return EvidenceHistorical(
        available=True,
        path=config.rel(path),
        raw=data,
        frame_accuracy=g("frame_accuracy", "test_frame_accuracy", "frame_acc"),
        video_accuracy=g("video_accuracy", "test_video_accuracy"),
        video_correct=g("video_correct", "correct_videos", "n_correct"),
        video_total=g("video_total", "total_videos", "n_videos"),
        auc_test=g("auc_test", "test_auc"),
        auc_val=g("auc_val", "val_auc"),
        confusion=confusion,
        thresholds=g("thresholds", "calibrated_thresholds", default={}) or {},
        per_video=list(per_video),
        version=g("version"),
        timestamp=g("timestamp", "run_timestamp"),
    )


# ---------------------------------------------------------------------------
# Module D — historical zone detection reports
# ---------------------------------------------------------------------------
def load_zone_historical_report() -> list[dict]:
    rows = _read_csv(Path(config.ZONE_ACCURACY_REPORT))
    for r in rows:
        r["execution_mode"] = HISTORICAL
    return rows


def load_zone_historical_summary() -> dict:
    data = _read_json(Path(config.ZONE_VIDEO_SUMMARY))
    if isinstance(data, dict):
        data["execution_mode"] = HISTORICAL
        return data
    if isinstance(data, list):
        return {"videos": data, "execution_mode": HISTORICAL}
    return {"execution_mode": HISTORICAL, "videos": []}


def load_zone_historical_alerts() -> list[dict]:
    data = _read_json(Path(config.ZONE_ALERT_LOG))
    if isinstance(data, list):
        for a in data:
            a["execution_mode"] = HISTORICAL
        return data
    return []


# ---------------------------------------------------------------------------
# Module B — interaction duration archived cases
# ---------------------------------------------------------------------------
@dataclass
class InteractionCase:
    key: str
    path: str
    video: str | None
    events_csv: str | None
    frames_csv: str | None
    metrics_json: str | None
    timeline_txt: str | None
    events: list[dict] = field(default_factory=list)
    frames: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    timeline: list[str] = field(default_factory=list)
    execution_mode: str = HISTORICAL

    @property
    def available(self) -> bool:
        return bool(self.video or self.events or self.metrics)


def _find_one(folder: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(folder.glob(pat))
        if hits:
            return hits[0]
    return None


def load_interaction_cases() -> dict[str, InteractionCase]:
    cases: dict[str, InteractionCase] = {}
    for key, folder in config.TASK2_CASES.items():
        folder = Path(folder)
        if not folder.exists():
            continue
        video = _find_one(folder, ["*annotated*.mp4", "*.mp4"])
        events = _find_one(folder, ["*event*.csv", "*events*.csv"])
        frames = _find_one(folder, ["*frame*.csv"])
        metrics = _find_one(folder, ["*metrics*.json"])
        timeline = _find_one(folder, ["*timeline*.txt"])

        case = InteractionCase(
            key=key,
            path=config.rel(folder),
            video=str(video) if video else None,
            events_csv=str(events) if events else None,
            frames_csv=str(frames) if frames else None,
            metrics_json=str(metrics) if metrics else None,
            timeline_txt=str(timeline) if timeline else None,
        )
        if events:
            case.events = _read_csv(events)
        if frames:
            case.frames = _read_csv(frames)
        if metrics:
            m = _read_json(metrics)
            case.metrics = m if isinstance(m, dict) else {}
        if timeline:
            try:
                case.timeline = [
                    ln.rstrip("\n")
                    for ln in Path(timeline).read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
            except Exception:
                pass
        cases[key] = case
    return cases


#: The heuristic suspicion threshold used by the original Task 2 pipeline.
TASK2_SUSPICION_THRESHOLD = 0.62


def _num(value) -> float | None:
    """Parse a CSV cell to float, or None when genuinely unavailable."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f


def interaction_case_metrics(case: "InteractionCase") -> dict:
    """Descriptive metrics computed from the archived reports themselves.

    Every number here is derived from rows that exist in the repository's event and
    frame CSVs. Nothing is a supervised score: the archived metrics JSON contains
    only NaN because no ground-truth CSV was ever supplied to the original run, and
    inventing precision/recall/F1 from unlabelled data would be fabrication.

    Returns a dict with a stable key set so the UI can render it even for a case
    with no events.
    """
    events = case.events or []
    frames = case.frames or []

    durations = [_num(e.get("duration_sec")) for e in events]
    durations = [d for d in durations if d is not None]

    scores = [_num(e.get("max_suspicion_score")) for e in events]
    scores = [s for s in scores if s is not None]
    high = [s for s in scores if s >= TASK2_SUSPICION_THRESHOLD]

    # Pairwise track IDs observed in the event report — distinct dyads, not frames.
    pairs = set()
    for e in events:
        a, b = e.get("track_id_a"), e.get("track_id_b")
        if a and b:
            pairs.add(tuple(sorted((str(a), str(b)))))

    # Frame-report coverage: how much of the source the frame CSV actually spans.
    span = None
    fps = None
    if frames:
        ts = [_num(f.get("timestamp_sec")) for f in frames]
        ts = [t for t in ts if t is not None]
        if ts:
            span = max(ts) - min(ts)
        d0 = _num(frames[0].get("timestamp_sec"))
        idx0 = _num(frames[0].get("frame_idx"))
        if d0 and idx0 is not None and idx0 > 0:
            fps = idx0 / d0

    # Ground truth was used only if the metrics file names a CSV.
    gt = case.metrics.get("gt_csv_used") if case.metrics else None
    gt_available = bool(gt) and str(gt).lower() not in ("none", "null", "nan", "")

    return {
        "events": len(events),
        "mean_duration_sec": (sum(durations) / len(durations)) if durations else None,
        "longest_duration_sec": max(durations) if durations else None,
        "high_suspicion_events": len(high),
        "high_suspicion_threshold": TASK2_SUSPICION_THRESHOLD,
        "max_suspicion_score": max(scores) if scores else None,
        "frame_records": len(frames),
        "frame_report_span_sec": span,
        "distinct_pairs": len(pairs),
        "source_fps": fps,
        "ground_truth_available": gt_available,
        "ground_truth_source": (str(gt) if gt_available else None),
        # Supervised metrics stay unavailable — reported, never synthesised.
        "supervised_metrics_available": gt_available,
    }


def load_interaction_batch_summary() -> list[dict]:
    rows = _read_csv(Path(config.TASK2_DIR / "batch_run_summary.csv"))
    for r in rows:
        r["execution_mode"] = HISTORICAL
    return rows


def interaction_batch_summary_text() -> str:
    p = Path(config.TASK2_DIR / "batch_run_summary.txt")
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def nan_only(value: Any) -> bool:
    """True when a metric is missing or NaN — used to show 'not available'."""
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN
        return True
    s = str(value).strip().lower()
    return s in ("", "nan", "none", "null", "n/a")


# ---------------------------------------------------------------------------
# Module C — occlusion recovery log
# ---------------------------------------------------------------------------
_LOG_RE = re.compile(r"frame\s*=\s*(\d+)\s*:\s*(.+)", re.IGNORECASE)


def parse_occlusion_log() -> dict:
    path = Path(config.TASK3_LOG)
    if not path.exists():
        return {"available": False, "path": config.rel(path), "events": [], "counts": {}}
    events = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return {"available": False, "path": config.rel(path), "events": [], "counts": {}}

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        m = _LOG_RE.search(s)
        if not m:
            continue
        frame = int(m.group(1))
        msg = m.group(2).strip()
        low = msg.lower()
        if "reattached" in low:
            kind = "reattached"
        elif "track lost" in low or "lost" in low:
            kind = "lost"
        elif "new global" in low:
            kind = "new_id"
        else:
            kind = "other"
        gid = re.search(r"global_id\s*=\s*(\d+)", msg)
        tid = re.search(r"tracker_id\s*=\s*(\d+)", msg)
        events.append({
            "frame": frame,
            "kind": kind,
            "message": msg,
            "global_id": int(gid.group(1)) if gid else None,
            "tracker_id": int(tid.group(1)) if tid else None,
        })

    counts = {
        "reattached": sum(1 for e in events if e["kind"] == "reattached"),
        "lost": sum(1 for e in events if e["kind"] == "lost"),
        "new_id": sum(1 for e in events if e["kind"] == "new_id"),
        "total": len(events),
        "lines_scanned": len(lines),
    }
    return {
        "available": True,
        "path": config.rel(path),
        "events": events,
        "counts": counts,
        "execution_mode": HISTORICAL,
    }


# ---------------------------------------------------------------------------
# Available media (for sample selection and honesty about annotated footage)
# ---------------------------------------------------------------------------
@dataclass
class MediaAsset:
    path: str
    label: str
    module: str
    kind: str          # "annotated_output" | "unknown"
    size_bytes: int
    note: str


def discover_media() -> list[MediaAsset]:
    assets: list[MediaAsset] = []
    candidates = [
        (config.TASK3_VIDEO, "Occlusion recovery tracking output", "C", "annotated_output",
         "Burned-in tracker IDs, appearance IDs and recovery overlays."),
        (config.TASK2_CASES["SN_64"] / "SN_64_annotated.mp4", "SN_64 interaction analysis", "B",
         "annotated_output", "Burned-in victim/attacker boxes, proximity labels, event HUD."),
        (config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4", "Burglary066 interaction analysis", "B",
         "annotated_output", "Burned-in victim/attacker boxes and event HUD."),
        (config.TASK2_CASES["NS_26"] / "NS_26_annotated.mp4", "NS_26 interaction analysis", "B",
         "annotated_output", "Burned-in victim/attacker boxes and event HUD."),
    ]
    for folder in Path(config.TASK1_DIR / "FULL_FILES").glob("*/**/*incident_clip.mp4"):
        assets.append(MediaAsset(
            path=str(folder), label=folder.stem, module="A", kind="annotated_output",
            size_bytes=folder.stat().st_size,
            note="Evidence clip written by the original V8 capture loop (annotated banner).",
        ))
    for path, label, module, kind, note in candidates:
        p = Path(path)
        if p.exists():
            assets.append(MediaAsset(
                path=str(p), label=label, module=module, kind=kind,
                size_bytes=p.stat().st_size, note=note,
            ))
    return assets


def find_raw_source_videos() -> list[MediaAsset]:
    """Return genuine unannotated inputs, if any exist in the repository."""
    roots = [config.TASK1_DIR, config.TASK2_DIR, config.TASK3_DIR, config.NEW_FOLDER_DIR]
    found: list[MediaAsset] = []
    for root in roots:
        if not Path(root).exists():
            continue
        for p in Path(root).rglob("*"):
            if p.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
                continue
            name = p.name.lower()
            # Anything the original pipelines produced carries an annotation marker.
            if any(tag in name for tag in ("annotated", "incident_clip", "output", "final", "_vis")):
                continue
            found.append(MediaAsset(
                path=str(p), label=p.stem, module="?", kind="raw_candidate",
                size_bytes=p.stat().st_size, note="No annotation marker in filename.",
            ))
    return found

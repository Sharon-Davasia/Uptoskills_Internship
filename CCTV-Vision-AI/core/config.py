"""
Central configuration and path resolution for CCTV Vision AI.

All paths are resolved relative to the application root (CCTV-Vision-AI/) and the
repository root, so the project works from any location (USB pendrive, Desktop, etc.)
and never depends on the original Kaggle directory structure.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parent

# ----------------------------------------------------------------------------
# Repeated-run workspace (writable)
# ----------------------------------------------------------------------------
OUTPUT_ROOT = APP_ROOT / "outputs"
EVIDENCE_OUTPUT_DIR = OUTPUT_ROOT / "evidence_capture"
ZONE_OUTPUT_DIR = OUTPUT_ROOT / "zone_violation"
LOG_DIR = OUTPUT_ROOT / "_logs"
for _d in (EVIDENCE_OUTPUT_DIR, ZONE_OUTPUT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MODELS_DIR = APP_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

# ----------------------------------------------------------------------------
# Original internship assets (READ-ONLY, referenced in place — never copied)
# ----------------------------------------------------------------------------
TASK1_DIR = REPO_ROOT / "TASK-1 T_ID20_IMMEDIATE_EVIDENCE_CAPTURE"
TASK2_DIR = REPO_ROOT / "TASK-2 T_ID26_Victim_Attacker_Interaction_Duration_Analysis"
TASK3_DIR = REPO_ROOT / "TASK-3 T_ID24_Occlusion_Recovery_&_Identity_Re-Attachment"
NEW_FOLDER_DIR = REPO_ROOT / "New folder"

EVIDENCE_CHECKPOINT = TASK1_DIR / "FULL_FILES" / "best_model.pth"
EVIDENCE_ACCURACY_SUMMARY = TASK1_DIR / "FULL_FILES" / "accuracy_summary.json"
EVIDENCE_SOURCE = TASK1_DIR / "evidence_capture_FINALISED_CODE_OF_THE_TASK.py"

ZONE_CHECKPOINT = NEW_FOLDER_DIR / "best_model (2).pt"
ZONE_ACCURACY_REPORT = NEW_FOLDER_DIR / "accuracy_report.csv"
ZONE_VIDEO_SUMMARY = NEW_FOLDER_DIR / "video_accuracy_summary.json"
ZONE_ALERT_LOG = NEW_FOLDER_DIR / "alert_log.json"
ZONE_SOURCE = REPO_ROOT / "zone_violation_detection_cleaned.py"

TASK2_SOURCE = TASK2_DIR / "Task2_Main_Finalised_Pipleine_Code.txt"
TASK2_CASES = {
    "SN_64": TASK2_DIR / "SN_64",
    "Burglary066": TASK2_DIR / "Burglary066",
    "NS_26": TASK2_DIR / "NS_26",
}
TASK3_SOURCE = TASK3_DIR / "CODE..txt"
TASK3_VIDEO = TASK3_DIR / "output (9).mp4"
TASK3_LOG = TASK3_DIR / "occlusion_recovery_log (7).txt"

# Historical evidence-capture incident folders (Kaggle export, read-only)
HISTORICAL_EVIDENCE_ROOTS = [TASK1_DIR / "FULL_FILES"]

# The 320-second Robbery020 incident clip. It is the footage used to reproduce the
# zone-detection zero-count defect: the first ~10 s contain no people at all, and
# the first person the model can see appears around frame 240 (~20 s). It is a
# steep overhead camera, which is far from the detector's training distribution.
ROBBERY020_CLIP = (
    TASK1_DIR / "FULL_FILES" / "Robbery020_-20260428T165355Z-3-001"
    / "Robbery020_" / "Robbery020_incident_clip.mp4"
)

# ----------------------------------------------------------------------------
# Model architecture constants — copied verbatim from the original V8 source
# ----------------------------------------------------------------------------
EVIDENCE_IMG_SIZE = 224
EVIDENCE_NUM_DOMAINS = 3
EVIDENCE_FLOW_WEIGHT = 0.20
EVIDENCE_VOTE_WINDOW = 6
EVIDENCE_VOTE_REQUIRED = {0: 5, 1: 3, 2: 3}
EVIDENCE_FBETA = {0: 0.35, 1: 0.40, 2: 0.60}
EVIDENCE_MIN_THRESH = {0: 0.45, 1: 0.44, 2: 0.38}
EVIDENCE_ENS_MARGIN = {0: 0.08, 1: 0.05, 2: 0.04}
EVIDENCE_PRE_EVENT_FRAMES = 24
EVIDENCE_POST_EVENT_FRAMES = 48
EVIDENCE_N_FRAMES = 24
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Domain labels as used by the original `get_domain()` mapping
DOMAIN_LABELS = {
    0: "Gaurav (snatching / non-snatching)",
    1: "Kipshidze (shoplifting)",
    2: "DCSASS",
}

# Historical calibrated thresholds recorded in accuracy_summary.json.
# These are EXPERIMENTAL artifacts of the Kaggle calibration run, not raw-score
# thresholds — the application must never present them as such.
HISTORICAL_THRESHOLDS = {0: 0.50, 1: 0.44, 2: 0.38}

# Provisional raw-softmax thresholds used when no isotonic calibrator exists.
# Explicitly labelled provisional in the UI.
PROVISIONAL_RAW_THRESHOLD = 0.50

# ----------------------------------------------------------------------------
# Zone violation constants — copied verbatim from zone_violation_detection_cleaned.py
# ----------------------------------------------------------------------------
ZONE_ROI = [
    {"name": "ENTRY", "x1": 0.00, "y1": 0.0, "x2": 0.35, "y2": 1.0},
    {"name": "CENTER", "x1": 0.30, "y1": 0.0, "x2": 0.70, "y2": 1.0},
    {"name": "EXIT", "x1": 0.65, "y1": 0.0, "x2": 1.00, "y2": 1.0},
]
ZONE_CONFIDENCE = 0.25
ZONE_IOU = 0.70
ZONE_IMGSZ = 640
ZONE_SCALE = 1.5
ZONE_TEMPORAL_WINDOW = 15
ZONE_TEMPORAL_THRESH = 3
ZONE_ALERT_HOLD_FRAMES = 60
ZONE_CONF_EMA_ALPHA = 0.35
ZONE_INTERP_MAX_GAP = 8
ZONE_SNAPSHOT_INTERVAL = 30

# ----------------------------------------------------------------------------
# Runtime
# ----------------------------------------------------------------------------
APP_NAME = "CCTV Vision AI"
APP_SUBTITLE = "Intelligent Surveillance & Incident Analysis System"
VERSION = "1.0.0"
MAX_UPLOAD_MB = 400
DEVICE_ENV_OVERRIDE = os.environ.get("CCTV_VISION_DEVICE")  # "cpu" / "cuda"


def rel(path: Path | str) -> str:
    """Render a path relative to the repository root for display purposes."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


# ----------------------------------------------------------------------------
# Portable path storage
#
# Reports must survive moving the whole project to another directory or a USB
# pendrive. Absolute paths recorded on one machine would point nowhere on
# another, so every path written into a report is stored as a repository-relative
# POSIX string ("CCTV-Vision-AI/outputs/..."), and resolved again on read.
# ----------------------------------------------------------------------------
PORTABLE_MARKER = "CCTV-Vision-AI/"


def portable(path: Path | str) -> str:
    """Store a path relative to the repository root so it survives relocation."""
    try:
        resolved = Path(path).resolve()
        return resolved.relative_to(REPO_ROOT).as_posix()
    except Exception:
        # Outside the repository (e.g. an upload from another drive): keep absolute
        # form, but flag it so readers know it is machine-specific.
        return str(path)


def resolve_portable(stored: str | None) -> Path | None:
    """Turn a stored path back into a live Path, tolerating relocated projects.

    Handles three cases:
      1. repository-relative  -> resolved against the current REPO_ROOT
      2. absolute and alive   -> used as-is
      3. absolute and dead but containing the portable marker
                              -> re-anchored on the current REPO_ROOT
    """
    if not stored:
        return None
    raw = str(stored).replace("\\", "/")
    candidate = Path(raw)

    if not candidate.is_absolute():
        resolved = (REPO_ROOT / raw).resolve()
        if resolved.exists():
            return resolved
        # fall back to app-relative for older records
        alt = (APP_ROOT / raw).resolve()
        if alt.exists():
            return alt
        # records written by an older build stored the path with the app-folder
        # name already on it ("CCTV-Vision-AI/outputs/..."); strip it and retry
        if raw.startswith(PORTABLE_MARKER):
            stripped = (REPO_ROOT / raw[len(PORTABLE_MARKER):]).resolve()
            if stripped.exists():
                return stripped
        return resolved

    if candidate.exists():
        return candidate

    idx = raw.find(PORTABLE_MARKER)
    if idx != -1:
        tail = raw[idx + len(PORTABLE_MARKER):]
        reanchored = (APP_ROOT / tail).resolve()
        if reanchored.exists():
            return reanchored
        return reanchored
    return candidate


def ensure_dirs() -> None:
    for _d in (EVIDENCE_OUTPUT_DIR, ZONE_OUTPUT_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)

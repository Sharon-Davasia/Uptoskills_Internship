"""
Calibration status for Module A.

This module is deliberately explicit about a real gap in the original work:

  The V8 training pipeline fitted one sklearn ``IsotonicRegression`` per domain
  (see `calibrate()` in the original source) and then searched per-domain
  thresholds. Neither the fitted isotonic models nor the search results were
  written to `best_model.pth`, and no `.pkl` / `.joblib` calibration artefact
  exists in the repository. `accuracy_summary.json` only records the resulting
  threshold *numbers*.

Consequences enforced throughout the app:
  * There is no `recovered` calibrator, so `mode == "uncalibrated"`.
  * The historical thresholds are shown as historical context only, and are
    never substituted for raw-softmax thresholds.
  * Any accuracy claim attached to calibrated numbers is labelled historical.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from core import config


@dataclass(frozen=True)
class CalibrationStatus:
    mode: str                       # "calibrated" | "uncalibrated"
    recovered: bool
    calibrator_source: str | None
    provisional_threshold: float
    historical_thresholds: dict
    historical_threshold_source: str
    explanation: str
    warning: str

    @property
    def is_calibrated(self) -> bool:
        return self.recovered and self.mode == "calibrated"

    def threshold_for_domain(self, domain_id: int) -> float:
        """Threshold actually applied — calibrated if recovered, else provisional raw."""
        if self.is_calibrated:
            return float(self.historical_thresholds.get(domain_id, self.provisional_threshold))
        return float(self.provisional_threshold)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _historical_thresholds() -> tuple[dict, str, dict]:
    """Read thresholds from the real accuracy_summary.json when available."""
    path = Path(config.EVIDENCE_ACCURACY_SUMMARY)
    if not path.exists():
        return dict(config.HISTORICAL_THRESHOLDS), "embedded defaults (summary missing)", {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return dict(config.HISTORICAL_THRESHOLDS), "embedded defaults (summary unreadable)", {}

    raw = data.get("thresholds") or {}
    out = {}
    for key, dom in (("gaurav", 0), ("kipshidze", 1), ("dcsass", 2)):
        if key in raw:
            try:
                out[dom] = float(raw[key])
            except Exception:
                pass
    if not out:
        out = dict(config.HISTORICAL_THRESHOLDS)
    return out, config.rel(path), data


_SERIALISED_EXTS = {".pkl", ".joblib", ".pickle", ".pt", ".pth", ".npy", ".npz", ".json"}
_CALIB_HINTS = ("isotonic", "calibrat", "calib_", "_calib", "threshold")


def _is_candidate(path: Path) -> bool:
    """A calibration artefact must be a serialised model file, not app source code.

    The application's own directory is excluded so this module never reports
    itself, and Python/module files are ignored outright.
    """
    if not path.is_file() or ".git" in path.parts:
        return False
    try:
        if config.APP_ROOT in path.parents:
            return False
    except Exception:
        pass
    if path.suffix.lower() not in _SERIALISED_EXTS:
        return False
    name = path.name.lower()
    return any(h in name for h in _CALIB_HINTS)


def search_calibration_artifacts() -> list[str]:
    """Look for a serialised isotonic/threshold calibrator in the original work.

    Expected extensions are the ones sklearn/PyTorch would actually produce
    (.pkl/.joblib/.npy). A bare JSON threshold table is not a fitted calibrator,
    so it is not treated as one here.
    """
    hits: list[str] = []
    patterns = ("*isotonic*", "*calib*", "*calibrat*", "*threshold*")
    for pattern in patterns:
        try:
            for p in config.REPO_ROOT.rglob(pattern):
                if _is_candidate(p) and p.suffix.lower() not in (".json",):
                    hits.append(str(p))
        except Exception:
            continue
    for ext in ("*.pkl", "*.joblib", "*.pickle"):
        try:
            for p in config.REPO_ROOT.rglob(ext):
                if _is_candidate(p):
                    hits.append(str(p))
        except Exception:
            continue
    return sorted(set(hits))


def get_calibration_status() -> CalibrationStatus:
    thresholds, source, _ = _historical_thresholds()
    artifacts = search_calibration_artifacts()
    recovered = bool(artifacts)
    return CalibrationStatus(
        mode="calibrated" if recovered else "uncalibrated",
        recovered=recovered,
        calibrator_source=artifacts[0] if artifacts else None,
        provisional_threshold=config.PROVISIONAL_RAW_THRESHOLD,
        historical_thresholds=thresholds,
        historical_threshold_source=source,
        explanation=(
            "The original V8 pipeline applied per-domain isotonic regression before "
            "thresholding. The fitted IsotonicRegression objects were created in memory "
            "during the Kaggle session and were not saved with the checkpoint."
        ),
        warning=(
            "Uncalibrated mode: raw softmax scores are thresholded at a provisional "
            "value. This is NOT equivalent to the original calibrated pipeline, and the "
            "historical accuracy figures do not transfer to this configuration."
        ),
    )


def calibrate_scores(scores: list[float], status: CalibrationStatus) -> list[float]:
    """Identity mapping with no fitted calibrator — kept explicit for auditability."""
    if status.is_calibrated:
        # No serialised calibrator exists; if one is ever added, load it here.
        return list(scores)
    return list(scores)

"""Shared pytest fixtures. Tests run against the real repository artefacts."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import config  # noqa: E402


@pytest.fixture(scope="session")
def app_root() -> Path:
    return APP_ROOT


@pytest.fixture(scope="session")
def evidence_model():
    """Loaded once — checkpoint loading is slow."""
    from core.device_manager import get_device_info
    from inference.evidence_capture.loader import get_evidence_model

    model, report = get_evidence_model(get_device_info().device)
    if model is None:
        pytest.skip(f"Module A checkpoint unavailable: {report.errors}")
    return model, report


@pytest.fixture(scope="session")
def zone_model():
    from core.device_manager import get_device_info
    from inference.zone_violation.detector import get_zone_model

    model, report = get_zone_model(get_device_info().device)
    if model is None:
        pytest.skip(f"Module D checkpoint unavailable: {report.errors}")
    return model, report


@pytest.fixture(scope="session")
def calibration():
    from inference.evidence_capture.calibration import get_calibration_status

    return get_calibration_status()


@pytest.fixture(scope="session")
def sample_video() -> Path:
    """A repository video that decodes reliably (annotated research output)."""
    candidates = [
        config.TASK2_CASES["Burglary066"] / "Burglary066_annotated.mp4",
        config.TASK1_DIR / "FULL_FILES/Robbery020_-20260428T165355Z-3-001/Robbery020_/Robbery020_incident_clip.mp4",
        config.TASK3_VIDEO,
    ]
    for p in candidates:
        if Path(p).exists():
            return Path(p)
    pytest.skip("No repository video available")


@pytest.fixture(scope="session")
def tmp_output(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("cctv_outputs")

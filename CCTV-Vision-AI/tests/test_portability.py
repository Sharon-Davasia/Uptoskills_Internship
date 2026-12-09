"""Portable-path regression tests.

The whole project must survive being copied to another drive or a USB pendrive.
These tests pin that behaviour down so it cannot regress silently:

* writers store repository-relative paths, never build-machine absolutes
* readers re-anchor records written on a machine that no longer exists
* the shipped ``demo_backup`` artefacts contain no absolute paths at all
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import config


# ---------------------------------------------------------------------------
# config.portable / config.resolve_portable
# ---------------------------------------------------------------------------

def test_portable_is_repository_relative():
    inside = config.APP_ROOT / "outputs" / "evidence_capture" / "x" / "clip.mp4"
    stored = config.portable(inside)
    assert stored.startswith(config.PORTABLE_MARKER)
    assert not Path(stored).is_absolute()
    assert "\\" not in stored, "must use POSIX separators so it is portable"


def test_portable_leaves_outside_paths_untouched(tmp_path):
    outside = tmp_path / "somewhere" / "clip.mp4"
    assert config.portable(outside) == str(outside)


def test_portable_round_trip():
    target = config.APP_ROOT / "demo_backup" / "MANIFEST.json"
    assert target.exists()
    restored = config.resolve_portable(config.portable(target))
    assert restored == target.resolve()


def test_resolve_portable_handles_none_and_empty():
    assert config.resolve_portable(None) is None
    assert config.resolve_portable("") is None


def test_resolve_portable_reanchors_dead_absolute_path():
    """A report written on the build machine must still load after a move."""
    dead = "/nonexistent/old/build/machine/" + config.PORTABLE_MARKER + \
           "demo_backup/module_a/evidence_capture_robbery020/clips/incident_01.mp4"
    resolved = config.resolve_portable(dead)
    assert resolved is not None and resolved.exists()
    assert str(resolved).startswith(str(config.APP_ROOT))


def test_resolve_portable_tolerates_doubled_app_prefix():
    """Older records carried the app folder name inside the stored path."""
    stored = config.PORTABLE_MARKER + "demo_backup/MANIFEST.json"
    resolved = config.resolve_portable(stored)
    assert resolved is not None and resolved.exists()


def test_resolve_portable_keeps_live_absolute_path():
    live = config.APP_ROOT / "demo_backup" / "MANIFEST.json"
    assert config.resolve_portable(str(live)) == live


def test_windows_separators_are_normalised():
    stored = config.PORTABLE_MARKER.replace("/", "\\") + "demo_backup\\MANIFEST.json"
    resolved = config.resolve_portable(stored)
    assert resolved is not None and resolved.exists()


# ---------------------------------------------------------------------------
# Shipped artefacts must already be clean
# ---------------------------------------------------------------------------

def _walk_strings(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _walk_strings(value, f"{prefix}/{key}")
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_strings(value, prefix)
    elif isinstance(obj, str):
        yield prefix, obj


@pytest.mark.parametrize("path", sorted(
    (config.APP_ROOT / "demo_backup").rglob("*.json")
))
def test_demo_backup_has_no_absolute_paths(path: Path):
    text = path.read_text(encoding="utf-8")
    assert "Uptoskills_Internship" not in text or "CCTV-Vision-AI/" in text
    for where, value in _walk_strings(json.loads(text)):
        assert not value.startswith("/home/"), f"{path.name}{where} stored absolute: {value}"
        assert not value.startswith("/tmp/"), f"{path.name}{where} stored absolute: {value}"


@pytest.mark.parametrize("path", sorted(
    (config.APP_ROOT / "demo_backup").rglob("*.json")
))
def test_demo_backup_paths_all_resolve(path: Path):
    for where, value in _walk_strings(json.loads(path.read_text(encoding="utf-8"))):
        if value.startswith(config.PORTABLE_MARKER) or value.startswith("outputs/"):
            resolved = config.resolve_portable(value)
            assert resolved is not None and resolved.exists(), \
                f"{path.name}{where} does not resolve: {value}"


# ---------------------------------------------------------------------------
# Writers must emit portable paths
# ---------------------------------------------------------------------------

def test_incident_record_serialises_paths_portably():
    from inference.evidence_capture.evidence_generator import IncidentRecord

    rec = IncidentRecord(
        incident_number=1, start_frame=0, end_frame=10,
        start_time_sec=0.0, end_time_sec=0.33,
        peak_score=0.9, mean_score=0.7, event_frames=11, post_frames=0,
        clip=str(config.APP_ROOT / "outputs" / "evidence_capture" / "r" / "clips" / "i.mp4"),
        key_frames=[str(config.APP_ROOT / "outputs" / "evidence_capture" / "r"
                        / "evidence_frames" / "f.jpg")],
        json_path=str(config.APP_ROOT / "outputs" / "evidence_capture" / "r"
                      / "reports" / "e.json"),
        csv_path=str(config.APP_ROOT / "outputs" / "evidence_capture" / "r"
                     / "reports" / "e.csv"),
    )
    payload = rec.to_dict()
    assert payload["clip"].startswith(config.PORTABLE_MARKER)
    assert payload["json_path"].startswith(config.PORTABLE_MARKER)
    assert payload["csv_path"].startswith(config.PORTABLE_MARKER)
    assert all(k.startswith(config.PORTABLE_MARKER) for k in payload["key_frames"])

    # The live object keeps absolute paths so the running UI can open them.
    assert Path(rec.clip).is_absolute()


# ---------------------------------------------------------------------------
# Locale / portability details that would break on Windows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["setup.bat", "run.bat"])
def test_batch_files_are_pure_ascii(name):
    """A non-UTF-8 console code page must not garble setup output."""
    raw = (config.APP_ROOT / name).read_bytes()
    assert all(byte < 128 for byte in raw), f"{name} contains non-ASCII bytes"


def test_run_bat_never_kills_processes():
    script = (config.APP_ROOT / "run.bat").read_text()
    assert "taskkill" not in script.lower(), "the launcher must never terminate other processes"


def test_run_bat_binds_to_localhost_only():
    script = (config.APP_ROOT / "run.bat").read_text()
    assert "127.0.0.1" in script
    assert "0.0.0.0" not in script


@pytest.mark.parametrize("name", ["setup.bat", "run.bat"])
def test_batch_subroutines_are_defined(name):
    """A `call :label` with no matching `:label` silently breaks the script."""
    import re

    script = (config.APP_ROOT / name).read_text()
    labels = set(re.findall(r"(?m)^:(\w+)", script))
    calls = set(re.findall(r"call\s+:(\w+)", script))
    assert calls <= labels, f"{name} calls undefined labels: {sorted(calls - labels)}"


def test_setup_bat_requires_python_311():
    script = (config.APP_ROOT / "setup.bat").read_text()
    assert "sys.version_info[:2]==(3,11)" in script


def test_setup_bat_preserves_full_python_candidate():
    """The probe must keep every token of a candidate.

    ``%~1`` expands to the FIRST argument only, so ``call :try_python py -3.11``
    would drop ``-3.11`` and test the default interpreter instead of 3.11.
    ``%*`` keeps the whole candidate in both the probe and the stored command.
    """
    import re

    script = (config.APP_ROOT / "setup.bat").read_text()
    body = re.search(r"(?ms)^:try_python$.*?^exit /b 0$", script)
    assert body, "setup.bat has no :try_python subroutine"

    # Only executable lines matter: REM comments legitimately describe the
    # %~1 bug that this test exists to prevent from coming back.
    executable = [
        line for line in body.group(0).splitlines()
        if not line.strip().upper().startswith(("REM", ":"))
    ]
    code = "\n".join(executable)

    assert "%*" in code
    assert "%~1" not in code, "%~1 would drop arguments such as -3.11"
    # the candidate must be stored with all its arguments, not just the command
    assert 'set "PY_CMD=%*"' in code
    # and the version probe must actually reach the chosen interpreter
    assert '%* -c "import sys;sys.exit' in code


def test_opencv_label_matches_requirements():
    """verify_environment must name the same OpenCV build requirements pins."""
    requirements = (config.APP_ROOT / "requirements.txt").read_text()
    verifier = (config.APP_ROOT / "scripts" / "verify_environment.py").read_text()

    assert "opencv-python==" in requirements
    assert '("cv2", "opencv-python"),' in verifier
    assert "opencv-python-headless" not in verifier


def test_streamlit_config_binds_localhost():
    cfg = (config.APP_ROOT / ".streamlit" / "config.toml").read_text()
    assert 'address = "127.0.0.1"' in cfg
    assert "0.0.0.0" not in cfg

"""
UI interaction tests — these drive the real widgets and execute real inference.

Regression tests for two defects found by exactly this kind of testing:
  * pages passed a DeviceInfo object where a torch.device was required
  * the zone result panel handed a bare filename to st.video
"""
from __future__ import annotations

import pytest

APP = None


@pytest.fixture(scope="module")
def app_path(app_root):
    return str(app_root / "app.py")


def _new_app(app_path, page: str, timeout: int = 900):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(app_path, default_timeout=timeout)
    at.session_state["page"] = page
    at.session_state["nav_radio"] = page
    at.run()
    return at


def _markdown_text(at) -> str:
    return " ".join(str(m.value) for m in at.markdown)


# --------------------------------------------------------------------------
# Module A
# --------------------------------------------------------------------------
def test_evidence_page_exposes_controls(app_path):
    at = _new_app(app_path, "Immediate Evidence Capture")
    assert not at.exception
    keys = [s.key for s in at.selectbox]
    assert "ev_sample" in keys
    assert "ev_domain" in keys
    assert len(at.get("file_uploader")) == 1
    # The Run button only appears once an input is chosen, so nothing can be
    # "run" against nothing. Selecting a sample must reveal it.
    assert not any(b.key == "ev_run" for b in at.button)
    at.selectbox(key="ev_sample").select(at.selectbox(key="ev_sample").options[1])
    at.run()
    assert any(b.key == "ev_run" for b in at.button)


def test_evidence_run_produces_real_result_from_ui(app_path):
    at = _new_app(app_path, "Immediate Evidence Capture")
    at.selectbox(key="ev_sample").select(at.selectbox(key="ev_sample").options[2])
    at.run()
    at.button(key="ev_run").click()
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    text = _markdown_text(at)
    assert "Run error" not in text, "inference raised inside the UI"

    result = at.session_state.get("evidence_video_result")
    assert result is not None, "no result stored after clicking Run Analysis"
    assert result.n_frames_sampled > 0
    assert 0.0 <= result.trim_score <= 1.0
    assert result.label in ("theft", "normal")

    # verdict panel is actually rendered
    assert "Verdict" in text
    assert "Fused score" in text


def test_evidence_domain_selector_is_explicit(app_path):
    at = _new_app(app_path, "Immediate Evidence Capture")
    sel = at.selectbox(key="ev_domain")
    assert list(sel.options) == [0, 1, 2] or sel.value is not None


# --------------------------------------------------------------------------
# Module D
# --------------------------------------------------------------------------
def test_zone_page_exposes_controls(app_path):
    at = _new_app(app_path, "Zone Violation Detection")
    assert not at.exception
    keys = [s.key for s in at.selectbox]
    assert "zv_pick" in keys
    assert "zv_stride" in keys
    assert not any(b.key == "zv_run" for b in at.button)
    at.selectbox(key="zv_pick").select(at.selectbox(key="zv_pick").options[1])
    at.run()
    assert any(b.key == "zv_run" for b in at.button)


def test_zone_run_produces_real_result_from_ui(app_path):
    at = _new_app(app_path, "Zone Violation Detection")
    at.selectbox(key="zv_pick").select(at.selectbox(key="zv_pick").options[1])
    at.run()
    at.number_input(key="zv_maxf").set_value(12)
    at.run()
    at.selectbox(key="zv_pick").select(at.selectbox(key="zv_pick").options[1])
    at.run()
    at.button(key="zv_run").click()
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    text = _markdown_text(at)
    assert "Page error" not in text
    assert "Run error" not in text

    result = at.session_state.get("zone_result")
    assert result is not None
    assert result.frames_processed == 12
    assert result.source_video_path, "source path must be an absolute path, not a filename"
    assert "/" in result.source_video_path
    assert result.summary()["execution_mode"].startswith("LIVE")


# --------------------------------------------------------------------------
# Static pages
# --------------------------------------------------------------------------
def test_diagnostics_selftest_runs_from_ui(app_path):
    at = _new_app(app_path, "System Diagnostics", timeout=1200)
    assert not at.exception
    buttons = [b for b in at.button if b.key == "diag_run"]
    assert buttons, "self-test button missing"
    buttons[0].click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    results = at.session_state.get("diag_results")
    assert results and len(results) > 20
    # both checkpoints must load in a healthy install
    by_name = {r["name"]: r for r in results}
    assert by_name["Module A strict state-dict load"]["ok"]
    assert by_name["Module D forward pass"]["ok"]


@pytest.mark.parametrize("page", ["Interaction Duration Analysis", "Occlusion Recovery",
                                  "Model Performance", "Evidence Explorer",
                                  "Technical Documentation", "Overview"])
def test_page_has_substantive_content(app_path, page):
    at = _new_app(app_path, page)
    assert not at.exception, [e.value for e in at.exception]
    text = _markdown_text(at)
    assert len(text) > 1500, f"{page} rendered suspiciously little content"


def test_historical_pages_label_mode_clearly(app_path):
    for page, token in (
        ("Interaction Duration Analysis", "Historical"),
        ("Occlusion Recovery", "Historical"),
    ):
        at = _new_app(app_path, page)
        text = _markdown_text(at)
        assert token.lower() in text.lower(), f"{page} must label its execution mode"
        assert "not live" in text.lower() or "archived" in text.lower()

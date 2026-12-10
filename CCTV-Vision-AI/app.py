"""
CCTV Vision AI — Intelligent Surveillance & Incident Analysis System

Local Streamlit entry point. Run with run.bat (Windows) or:
    streamlit run app.py

Every module page reads real repository artifacts or executes real inference.
Nothing in this application fabricates detections, scores or metrics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import config, ui  # noqa: E402
from core.device_manager import get_device_info, set_torch_threads  # noqa: E402
from core.state import header, init_state, sidebar  # noqa: E402


def _page_config() -> None:
    st.set_page_config(
        page_title=f"{config.APP_NAME} — {config.APP_SUBTITLE}",
        page_icon=":material/videocam:",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={"About": f"{config.APP_NAME} v{config.VERSION} — local build."},
    )


ROUTER = {
    "Overview": "modules.overview",
    "Immediate Evidence Capture": "modules.evidence_capture",
    "Zone Violation Detection": "modules.zone_violation",
    "Interaction Duration Analysis": "modules.interaction_analysis",
    "Occlusion Recovery": "modules.occlusion_recovery",
    "Model Performance": "modules.model_performance",
    "Evidence Explorer": "modules.evidence_explorer",
    "Technical Documentation": "modules.documentation",
    "System Diagnostics": "modules.diagnostics",
}


def main() -> None:
    _page_config()
    ui.load_css()
    init_state()
    set_torch_threads()

    device = get_device_info()
    config.ensure_dirs()

    page = sidebar()
    header(page)

    module_name = ROUTER.get(page)
    if module_name is None:
        ui.callout("Unknown page.", "err")
        return

    try:
        module = __import__(module_name, fromlist=["render"])
        module.render(device)
    except Exception as exc:  # never leave a blank screen
        # Sanitised: an exception message can contain absolute paths, a username
        # or the interpreter location. The full traceback is written to the local
        # log for troubleshooting; only the reduced form is shown.
        from core import privacy
        from core.logging_utils import log_exception

        log_exception("page render", exc)
        ui.callout(
            f"This page failed to render: {ui.esc(privacy.safe_exception(exc))}",
            "err",
            title="Page error",
        )
        with st.expander("Technical detail"):
            st.code(privacy.safe_traceback(exc))
            st.caption("Local paths are reduced here. The full traceback is in "
                       "the application log for troubleshooting.")


if __name__ == "__main__":
    main()

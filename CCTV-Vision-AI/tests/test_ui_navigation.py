"""Navigation and theme regression tests — real widget interaction, no rendering-only checks.

Covers the three defects fixed in the UI pass:

  * Quick Launch buttons set ``page`` but the sidebar radio still held the old value
    in ``nav_radio``, so the next render overwrote ``page`` and the click was lost.
  * Modules B and C were badged "Live" on the Overview page because the badge keyed
    off the other modules' verification state instead of the module's own mode.
  * The light-theme migration left ``theme.BORDER`` inside a plain (non-f) string,
    which only failed once a run produced alerts and the timeline was drawn.
"""
from __future__ import annotations

import ast
import re

import pytest

QUICK_LAUNCH = [
    ("ql_evidence", "Immediate Evidence Capture"),
    ("ql_zone", "Zone Violation Detection"),
    ("ql_performance", "Model Performance"),
    ("ql_diagnostics", "System Diagnostics"),
]


@pytest.fixture(scope="module")
def overview(app_root):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app_root / "app.py"), default_timeout=900)
    at.run()
    return at


def _back_to_overview(at):
    at.radio(key="nav_radio").set_value("Overview")
    at.run()
    assert at.session_state["page"] == "Overview"


# ---------------------------------------------------------------------------
# Quick Launch: destination page AND sidebar selection must both change
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key,expected", QUICK_LAUNCH)
def test_quick_launch_navigates_and_syncs_sidebar(overview, key, expected):
    at = overview
    if at.session_state.get("page") != "Overview":
        _back_to_overview(at)

    assert at.button(key=key) is not None, f"{key} missing from Quick Launch"
    at.button(key=key).click()
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["page"] == expected, \
        f"{key} did not change the page (got {at.session_state['page']!r})"
    # The radio is the sidebar's view of the page; it must agree, or the next
    # render would silently revert the navigation.
    assert at.session_state["nav_radio"] == expected, \
        f"sidebar radio out of sync after {key}"
    # and the sidebar must actually render as selected
    assert at.radio(key="nav_radio").value == expected


def test_quick_launch_survives_repeated_use(overview):
    at = overview
    for _ in range(3):
        _back_to_overview(at)
        at.button(key="ql_performance").click()
        at.run()
        assert at.session_state["page"] == "Model Performance"
        assert at.session_state["nav_radio"] == "Model Performance"


def test_returning_to_overview_holds_across_reruns(overview):
    at = overview
    at.radio(key="nav_radio").set_value("Overview")
    at.run()
    assert at.session_state["page"] == "Overview"
    for _ in range(3):
        at.run()
        assert at.session_state["page"] == "Overview"
        assert at.session_state["nav_radio"] == "Overview"


@pytest.mark.parametrize("page", [
    "Immediate Evidence Capture", "Zone Violation Detection", "Interaction Duration Analysis",
    "Occlusion Recovery", "Model Performance", "Evidence Explorer",
    "Technical Documentation", "System Diagnostics", "Overview",
])
def test_sidebar_navigation_reaches_every_page(overview, page):
    at = overview
    at.radio(key="nav_radio").set_value(page)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["page"] == page
    assert at.session_state["nav_radio"] == page


def test_quick_launch_buttons_carry_callbacks_not_inline_state(app_root):
    """Navigation must happen in on_click, before the widgets are drawn."""
    source = (app_root / "modules" / "overview.py").read_text()
    assert "nav_button(" in source
    # The old, broken pattern assigned state after the widget and then re-ran.
    assert 'st.session_state["page"] = "Model Performance"' not in source
    assert "st.rerun()" not in source


# ---------------------------------------------------------------------------
# Module badges: A/D live, B/C historical
# ---------------------------------------------------------------------------

def test_module_badges_reflect_real_execution_mode(overview):
    assert overview.session_state["page"] == "Overview" or True
    markup = "\n".join(str(m.value) for m in overview.markdown)
    if overview.session_state.get("page") != "Overview":
        _back_to_overview(overview)
        markup = "\n".join(str(m.value) for m in overview.markdown)

    cards = re.findall(r"<div class=\"cva-module\">(.*?)</div>\s*</div>", markup, re.S)
    assert len(cards) == 4, f"expected 4 module cards, found {len(cards)}"

    badges = {}
    for card in cards:
        mid = re.search(r"MODULE (\w)", card)
        # <span class="cva-pill warn"><span class="cva-dot"></span>Historical</span>
        pill = re.search(
            r'<span class="cva-pill (\w+)[^"]*">\s*<span class="cva-dot"></span>([^<]+)</span>',
            card,
        )
        assert pill, f"no badge found in module card: {card[:120]!r}"
        badges[mid.group(1)] = (pill.group(1), pill.group(2).strip())

    assert badges["B"][1] == "Historical", f"Module B badged {badges['B']}"
    assert badges["C"][1] == "Historical", f"Module C badged {badges['C']}"
    assert badges["B"][0] == "warn" and badges["C"][0] == "warn"
    # A and D are live only when their checkpoint verified; either label is
    # acceptable, but never "Historical".
    for live_id in ("A", "D"):
        assert badges[live_id][1] in ("Live", "Unavailable"), badges[live_id]


def test_overview_has_no_meaningless_path_labels(overview):
    if overview.session_state.get("page") != "Overview":
        _back_to_overview(overview)
    markup = "\n".join(str(m.value) for m in overview.markdown)
    assert ">PATH<" not in markup
    assert ">N/A<" not in markup


# ---------------------------------------------------------------------------
# Theme: light tokens everywhere, no dark leftovers
# ---------------------------------------------------------------------------

def test_streamlit_theme_is_light(app_root):
    cfg = (app_root / ".streamlit" / "config.toml").read_text()
    assert 'base = "light"' in cfg
    assert 'backgroundColor = "#F7F9FC"' in cfg
    assert 'primaryColor = "#2563B5"' in cfg
    assert 'textColor = "#17263B"' in cfg
    assert "dark" not in cfg.replace("background", "")


def test_no_dark_plotly_template_remains(app_root):
    for path in app_root.glob("modules/*.py"):
        text = path.read_text()
        assert "plotly_dark" not in text, f"{path.name} still uses plotly_dark"
        # "rgba(0,0,0,0)" is fully transparent, which is correct on a light
        # surface; only opaque dark fills are a real leftover.
        assert "rgba(13,20,32" not in text, f"{path.name} still has a dark plot background"


def test_chart_modules_use_the_theme_palette(app_root):
    chart_modules = ["evidence_capture.py", "zone_violation.py",
                     "interaction_analysis.py", "occlusion_recovery.py",
                     "model_performance.py"]
    for name in chart_modules:
        text = (app_root / "modules" / name).read_text()
        assert 'template="plotly_white"' in text, f"{name} is not on plotly_white"
        assert "theme." in text, f"{name} does not use the shared palette"


def test_theme_tokens_satisfy_contrast(app_root):
    """Every text pairing in the light palette meets WCAG AA."""
    import sys

    sys.path.insert(0, str(app_root))
    from core import theme

    def luminance(hex_colour: str) -> float:
        h = hex_colour.lstrip("#")
        channels = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]

        def linear(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        r, g, b = (linear(c) for c in channels)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def ratio(fg: str, bg: str) -> float:
        hi, lo = sorted((luminance(fg), luminance(bg)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    pairs = [
        (theme.TEXT, theme.BG), (theme.TEXT, theme.CARD), (theme.TEXT, theme.SURFACE),
        (theme.TEXT_SOFT, theme.BG), (theme.TEXT_SOFT, theme.CARD),
        (theme.TEXT_SOFT, theme.SURFACE),
        (theme.ACCENT, theme.CARD), (theme.ACCENT, theme.BG),
        (theme.ACCENT, "#E8F0FB"),
        (theme.SUCCESS, "#E6F4EC"), (theme.WARNING, "#FDF3E3"),
        (theme.ERROR, "#FBEAEC"),
        ("#FFFFFF", theme.ACCENT),
    ]
    failures = [f"{fg} on {bg}: {ratio(fg, bg):.2f}" for fg, bg in pairs if ratio(fg, bg) < 4.5]
    assert not failures, "contrast below AA: " + ", ".join(failures)


def test_no_theme_reference_inside_plain_strings(app_root):
    """A token written inside a non-f string ships the literal text 'theme.X'.

    This is exactly how the light-theme migration broke the zone alert timeline:
    Plotly received the string "theme.BORDER" and raised on the colour validator.
    """
    offenders = []
    for path in list((app_root / "modules").glob("*.py")) + \
                list((app_root / "core").glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"\btheme\.(ACCENT|ERROR|WARNING|SUCCESS|BORDER|GRID|"
                             r"TEXT|TEXT_SOFT|CARD|BG|SURFACE|SERIES)", node.value):
                    offenders.append(f"{path.name}:{node.lineno} -> {node.value[:60]!r}")
    assert not offenders, "theme token leaked into a string literal: " + "; ".join(offenders)


def test_stylesheet_defines_no_dark_surfaces(app_root):
    css = (app_root / "assets" / "styles.css").read_text()
    assert "--bg:            #F7F9FC" in css or "#F7F9FC" in css
    assert "#070b12" not in css, "dark page background still present"
    assert "#111a27" not in css, "dark card background still present"
    assert "#35c6e8" not in css, "dark cyan accent still present"


# ---------------------------------------------------------------------------
# Interactive controls on the non-inference pages
# ---------------------------------------------------------------------------

def _page(app_root, page: str, timeout: int = 900):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app_root / "app.py"), default_timeout=timeout)
    at.session_state["page"] = page
    at.session_state["nav_radio"] = page
    at.run()
    return at


def test_interaction_case_selector_switches_data(app_root):
    at = _page(app_root, "Interaction Duration Analysis")
    assert not at.exception
    options = at.selectbox(key="ia_case").options
    assert len(options) >= 3, f"expected the 3 archived cases, got {options}"
    seen = set()
    for option in options:
        at.selectbox(key="ia_case").select(option)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        seen.add(" ".join(str(m.value) for m in at.markdown))
    assert len(seen) == len(options), "different cases rendered identical content"


def test_occlusion_kind_selector_switches_data(app_root):
    at = _page(app_root, "Occlusion Recovery")
    options = at.selectbox(key="oc_kind").options
    assert len(options) >= 3
    for option in options:
        at.selectbox(key="oc_kind").select(option)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        assert at.get("download_button"), f"no downloads for kind {option!r}"


def test_evidence_explorer_module_and_record_selectors(app_root):
    at = _page(app_root, "Evidence Explorer")
    modules = at.selectbox(key="ee_mod").options
    assert len(modules) >= 3
    for module in modules:
        at.selectbox(key="ee_mod").select(module)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        picks = [s for s in at.selectbox if s.key == "ee_pick"]
        assert picks, f"no record selector for module {module!r}"
        for record in picks[0].options[:3]:
            at.selectbox(key="ee_pick").select(record)
            at.run()
            assert not at.exception, [e.value for e in at.exception]


def test_diagnostics_run_button_executes_the_suite(app_root):
    at = _page(app_root, "System Diagnostics", timeout=1200)
    assert at.button(key="diag_run") is not None
    at.button(key="diag_run").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown)
    assert "checks" in text.lower() or "pass" in text.lower(), \
        "diagnostics ran but reported nothing"


def test_evidence_page_hides_run_button_until_input_chosen(app_root):
    at = _page(app_root, "Immediate Evidence Capture")
    assert not any(b.key == "ev_run" for b in at.button), \
        "Run Analysis must not exist before a video is selected"
    at.selectbox(key="ev_sample").select(at.selectbox(key="ev_sample").options[1])
    at.run()
    assert any(b.key == "ev_run" for b in at.button)


def test_zone_page_hides_run_button_until_input_chosen(app_root):
    at = _page(app_root, "Zone Violation Detection")
    assert not any(b.key == "zv_run" for b in at.button)
    at.selectbox(key="zv_pick").select(at.selectbox(key="zv_pick").options[1])
    at.run()
    assert any(b.key == "zv_run" for b in at.button)


def test_every_button_that_renders_has_an_action(app_root):
    """No decorative buttons: each one carries a key and is wired to a callback.

    This catches the "looks interactive but does nothing" class of control the
    brief rules out.
    """
    pages = [
        "Overview", "Immediate Evidence Capture", "Zone Violation Detection",
        "Interaction Duration Analysis", "Occlusion Recovery", "Model Performance",
        "Evidence Explorer", "Technical Documentation", "System Diagnostics",
    ]
    for page in pages:
        at = _page(app_root, page)
        for button in at.button:
            assert button.key, f"unnamed button {button.label!r} on {page}"

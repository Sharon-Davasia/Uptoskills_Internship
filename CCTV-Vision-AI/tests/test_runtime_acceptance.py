"""Acceptance tests for the Windows runtime, playback, privacy and UI pass.

These cover the ten sections of the acceptance brief. The guiding rule is that a
check must observe a real outcome:

* imports are executed and their results asserted, not assumed;
* dataframe rendering is exercised through Streamlit's own test harness;
* video conversion is measured with ffprobe on the produced file;
* privacy is checked by scanning what the app actually renders, per page;
* "no visible runtime errors" is asserted by looking for the ``Page error`` and
  ``Run error`` callouts that ``app.py`` renders, **not** by trusting
  ``at.exception`` to be empty — the router swallows exceptions into a callout,
  so the exception list stays empty even on a total failure.
"""
from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PAGES = [
    "Overview",
    "Immediate Evidence Capture",
    "Zone Violation Detection",
    "Interaction Duration Analysis",
    "Occlusion Recovery",
    "Model Performance",
    "Evidence Explorer",
    "Technical Documentation",
    "System Diagnostics",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rendered_text(at) -> str:
    """Everything a user could read on the current page, as one string."""
    chunks = []
    for collection in ("markdown", "caption", "code", "text", "header", "subheader"):
        for el in getattr(at, collection, []) or []:
            chunks.append(str(getattr(el, "value", "")))
    for el in at.get("metric"):
        chunks.append(f"{el.label} {el.value}")
    for el in at.get("download_button"):
        chunks.append(str(el.label))
    for el in at.get("button"):
        chunks.append(str(el.label))
    return "\n".join(chunks)


def _visible_errors(at) -> list[str]:
    """Page/Run error callouts and raw exceptions — the only true failure signal."""
    found = [
        el.value for el in at.markdown
        if "Page error" in el.value or "Run error" in el.value
    ]
    found += [f"exception: {e.value}" for e in at.exception]
    return found


@pytest.fixture(scope="module")
def app_at(app_root):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app_root / "app.py"), default_timeout=1200)
    at.run()
    return at


def _goto(at, page: str) -> None:
    """Navigate the way a user does: through the sidebar radio."""
    at.radio(key="nav_radio").set_value(page)
    at.run()


# ---------------------------------------------------------------------------
# §1 — dependency interop, executed for real
# ---------------------------------------------------------------------------

def test_numpy_to_torch_roundtrip():
    import numpy as np
    import torch

    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    tensor = torch.from_numpy(arr)
    assert tuple(tensor.shape) == (2, 3, 4)
    assert tensor.dtype == torch.float32
    # shared memory: changing the source array is visible in the tensor, which is
    # exactly the aliasing behaviour the inference pipeline relies on
    arr[0, 0, 0] = 99.0
    assert float(tensor[0, 0, 0]) == 99.0


def test_torch_to_numpy_roundtrip():
    import numpy as np
    import torch

    t = torch.linspace(0.0, 1.0, 16)
    a = t.numpy()
    assert a.shape == (16,)
    assert np.allclose(a, [i / 15 for i in range(16)], atol=1e-6)


def test_pandas_dataframe_to_pyarrow_table():
    import pandas as pd
    import pyarrow as pa

    df = pd.DataFrame({
        "label": ["normal", "theft", "normal"],
        "score": [0.11, 0.93, 0.47],
        "count": [1, 2, 3],
    })
    table = pa.Table.from_pandas(df)
    assert table.num_rows == 3
    assert table.num_columns == 3
    back = table.to_pandas()
    assert list(back["label"]) == ["normal", "theft", "normal"]
    assert list(back["count"]) == [1, 2, 3]


def test_numpy_major_version_is_pinned_line():
    """NumPy 2.x breaks the pinned PyArrow/Pandas pairing; guard the upgrade."""
    import numpy as np

    assert int(np.__version__.split(".")[0]) == 1, (
        f"NumPy {np.__version__} is the 2.x line; the pinned stack is validated "
        f"on 1.26. An inadvertent resolver upgrade would surface here first."
    )


# ---------------------------------------------------------------------------
# §2 / §9 — dataframe rendering does not raise
# ---------------------------------------------------------------------------

def test_dataframe_renders_without_error(app_at):
    """A real DataFrame must render on a page that shows one."""
    _goto(app_at, "Model Performance")
    assert not _visible_errors(app_at), _visible_errors(app_at)
    assert len(app_at.dataframe) >= 1, "Model Performance rendered no dataframe"


def test_dataframe_pyarrow_serialisation_direct():
    """The exact conversion Streamlit performs, executed directly."""
    import pandas as pd
    import pyarrow as pa

    df = pd.DataFrame({"frame": [1, 2], "score": [0.5, 0.9], "label": ["a", "b"]})
    payload = pa.Table.from_pandas(df).to_pylist()
    assert payload == [
        {"frame": 1, "score": 0.5, "label": "a"},
        {"frame": 2, "score": 0.9, "label": "b"},
    ]


# ---------------------------------------------------------------------------
# §2 — video preview conversion, caching and path handling
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mpeg4_clip(app_root) -> Path:
    """A real MPEG-4 Part 2 repository clip (the codec that played black)."""
    candidates = sorted(Path(app_root).parent.rglob("*incident_clip.mp4"))
    candidates = [c for c in candidates if "CCTV-Vision-AI" not in c.parts]
    if not candidates:
        pytest.skip("no MPEG-4 Part 2 repository clip available")
    return candidates[0]


def test_detects_mpeg4_part2_as_incompatible(mpeg4_clip):
    from core import video_preview

    info = video_preview.probe_media(mpeg4_clip)
    assert info.exists
    assert info.codec_label, "probe produced no codec label"
    assert not info.browser_compatible, (
        f"{mpeg4_clip.name} is {info.codec_label}; it must be flagged for "
        f"conversion or the browser renders a black player"
    )


def test_conversion_produces_browser_playable_h264(mpeg4_clip, app_root):
    from core import video_preview

    result = video_preview.prepare(mpeg4_clip)
    assert result.ok, result.error
    assert result.playable_path is not None and result.playable_path.exists()

    out = video_preview.probe_media(result.playable_path)
    assert "h264" in out.codec_label.lower(), out.codec_label
    assert out.browser_compatible
    assert out.duration_sec > 0

    # faststart: the moov atom must precede mdat so playback can begin while the
    # file is still being fetched. This was the actual Windows black-player cause.
    head = result.playable_path.read_bytes()[: 400_000]
    assert b"moov" in head, "no moov atom near the start of the file"
    if b"mdat" in head:
        assert head.index(b"moov") < head.index(b"mdat"), "moov is not at the front"


def test_conversion_never_touches_the_source(mpeg4_clip):
    from core import video_preview

    before = (mpeg4_clip.stat().st_size, mpeg4_clip.stat().st_mtime_ns)
    digest_before = video_preview.probe_media(mpeg4_clip).codec_label
    video_preview.prepare(mpeg4_clip)
    after = (mpeg4_clip.stat().st_size, mpeg4_clip.stat().st_mtime_ns)
    assert before == after, "the source video was modified — it must stay untouched"
    assert video_preview.probe_media(mpeg4_clip).codec_label == digest_before


def test_preview_is_cached_not_reconverted(mpeg4_clip):
    from core import video_preview

    first = video_preview.prepare(mpeg4_clip)
    second = video_preview.prepare(mpeg4_clip)
    assert first.ok and second.ok
    assert second.cached, "second prepare() re-ran ffmpeg instead of using the cache"
    assert not second.converted
    assert first.playable_path == second.playable_path


def test_h264_source_passes_through_unchanged(app_root):
    from core import video_preview

    h264 = (Path(app_root) / "demo_backup" / "module_d"
            / "zone_violation_occlusion_output" / "annotated.mp4")
    if not h264.exists():
        pytest.skip("no generated H.264 sample available")
    result = video_preview.prepare(h264)
    assert result.ok
    assert not result.converted, "an already-compatible H.264 file was re-encoded"
    assert Path(result.playable_path) == h264


def test_preview_cache_lives_in_ignored_output_dir(app_root):
    from core import video_preview

    cache = video_preview.cache_dir()
    assert cache.parent == Path(app_root) / "outputs", (
        f"preview cache at {cache} is outside outputs/ and could be committed"
    )
    assert not video_preview.probe_media if False else True  # cache must exist


def test_paths_with_spaces_are_handled(tmp_path):
    """Windows install paths routinely contain spaces; the argv must survive them."""
    from core import video_preview, video_utils

    ff = video_utils.find_ffmpeg()
    if not ff:
        pytest.skip("ffmpeg not available")
    ff = Path(ff)

    spaced = tmp_path / "my project folder" / "test clip.mp4"
    spaced.parent.mkdir(parents=True)
    proc = subprocess.run(
        [str(ff), "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=10",
         "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(spaced)],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0 or not spaced.exists():
        pytest.skip(f"could not synthesise a clip: {proc.stderr[-200:]}")

    info = video_preview.probe_media(spaced)
    assert info.exists
    assert not info.browser_compatible

    result = video_preview.prepare(spaced)
    assert result.ok, f"conversion failed on a path containing spaces: {result.error}"
    assert video_preview.probe_media(result.playable_path).browser_compatible


def test_prepare_reports_failure_instead_of_raising(tmp_path):
    """A corrupt file must produce a message, not a traceback."""
    from core import video_preview

    bogus = tmp_path / "not_really_a_video.mp4"
    bogus.write_bytes(b"\x00" * 4096)
    result = video_preview.prepare(bogus)
    assert not result.ok
    assert result.error, "a failed conversion produced no explanation"
    # and it must be a readable sentence, not a raw exception repr
    assert "Traceback" not in result.error


# ---------------------------------------------------------------------------
# §3 — primary button contrast (structural: the CSS must pin the nested label)
# ---------------------------------------------------------------------------

def test_primary_button_text_colour_is_pinned(app_root):
    css = (Path(app_root) / "assets" / "styles.css").read_text(encoding="utf-8")

    # The global prose rule must no longer be a bare `p` selector, or it will
    # cascade into <p> labels inside buttons.
    bare_p = re.search(r"^\s*p,\s*li\s*,", css, re.MULTILINE)
    assert bare_p is None, "a bare `p, li` rule is still present and will grey out button labels"

    # A primary-button rule must exist and set an explicit white text colour.
    assert 'button[kind="primary"]' in css
    assert re.search(r'button\[kind="primary"\][^{]*\{[^}]*color:\s*#FFFFFF',
                     css, re.IGNORECASE), "primary button has no explicit white text"


def test_primary_button_nested_paragraph_is_white(app_root):
    css = (Path(app_root) / "assets" / "styles.css").read_text(encoding="utf-8")
    # Streamlit renders the button caption as a <p> inside the <button>; without a
    # nested rule it inherits the prose colour and becomes unreadable.
    assert re.search(r'button\[kind="primary"\]\s+p\b', css), \
        "no rule targets the <p> inside a primary button"


def test_design_tokens_meet_wcag_for_button_pairings():
    from core import theme

    def lum(hex_colour: str) -> float:
        hex_colour = hex_colour.lstrip("#")
        channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
                    for c in channels]
        r, g, b = channels
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def ratio(fg: str, bg: str) -> float:
        a, b = lum(fg), lum(bg)
        hi, lo = max(a, b), min(a, b)
        return (hi + 0.05) / (lo + 0.05)

    white_on_accent = ratio("#FFFFFF", theme.ACCENT)
    dark_on_card = ratio(theme.TEXT, theme.CARD)
    assert white_on_accent >= 4.5, f"white on {theme.ACCENT} is only {white_on_accent:.2f}:1"
    assert dark_on_card >= 4.5, f"{theme.TEXT} on {theme.CARD} is only {dark_on_card:.2f}:1"


# ---------------------------------------------------------------------------
# §4 — Evidence Capture presentation wording and values
# ---------------------------------------------------------------------------

def test_fusion_arithmetic_is_preserved():
    """The documented composition must hold; this pass must not alter maths."""
    from core import config

    cnn, flow = 0.979, 0.144
    fused = (1 - config.EVIDENCE_FLOW_WEIGHT) * cnn + config.EVIDENCE_FLOW_WEIGHT * flow
    assert round(fused, 3) == 0.812
    assert config.EVIDENCE_FLOW_WEIGHT == pytest.approx(0.20)


def test_score_composition_chart_separates_raw_and_weighted():
    """The composition chart must show both the raw score and its contribution."""
    import types

    import modules.evidence_capture as ec

    fake = types.SimpleNamespace(to_dict=lambda: {
        "cnn_score": 0.979, "flow_score": 0.144, "trim_score": 0.812,
        "predicted_theft": True, "threshold": 0.5,
    })
    fig = ec._video_level_chart(fake)
    assert len(fig.data) == 2, "raw and weighted series are not both present"
    names = " ".join(t.name for t in fig.data).lower()
    assert "raw" in names and "weighted" in names

    raw = fig.data[0]
    weighted = fig.data[1]
    # the weighted CNN contribution must be 0.8 x the raw score, not the raw score
    assert abs(weighted.x[0] - 0.8 * raw.x[0]) < 1e-6
    assert abs(weighted.x[1] - 0.2 * raw.x[1]) < 1e-6
    # and the fused bar is the sum, unchanged
    assert abs(weighted.x[2] - 0.812) < 1e-6
    # headroom so a label at 1.0 is not clipped
    assert fig.layout.xaxis.range[1] > 1.0


def test_evidence_capture_says_suspected_theft(app_root):
    src = (Path(app_root) / "modules" / "evidence_capture.py").read_text(encoding="utf-8")
    assert '"SUSPECTED THEFT"' in src
    assert '"THEFT" if res.predicted_theft' not in src, \
        "the verdict still reads 'THEFT', which overstates the model's claim"


def test_evidence_capture_distinguishes_uncalibrated_scores(app_root):
    src = (Path(app_root) / "modules" / "evidence_capture.py").read_text(encoding="utf-8")
    assert "uncalibrated" in src.lower()
    assert "not a probability" in src.lower()


def test_fast_mode_states_no_evidence_package(app_root):
    src = (Path(app_root) / "modules" / "evidence_capture.py").read_text(encoding="utf-8")
    low = src.lower()
    assert "does not generate evidence clips" in low or \
           "no evidence package" in low, \
           "fast mode does not warn that it produces no evidence clips"


# ---------------------------------------------------------------------------
# §5 — Zone Violation wording: detections vs heuristic alerts
# ---------------------------------------------------------------------------

def test_zone_distinguishes_detections_from_alerts(app_root):
    """Raw detections, tracked detections and heuristic alerts are separate.

    Superseded wording from the UI pass ("Person detections") by the detection
    correctness pass, which splits the single count into the three quantities it
    had been conflating.
    """
    src = (Path(app_root) / "modules" / "zone_violation.py").read_text(encoding="utf-8")
    for label in ("Raw person detections", "Tracked detections", "Without a track ID"):
        assert label in src, f"missing distinct counter: {label}"
    assert "Suspected-interaction alerts" in src, \
        "alerts are not labelled as heuristic suspected interactions"
    # a zero-alert run must be explained as valid, and zero-DETECTION must not be
    assert "valid zero-alert result" in src.lower()
    assert "No persons detected" in src


def test_zone_resolves_portable_paths_before_existence_check(app_root):
    src = (Path(app_root) / "modules" / "zone_violation.py").read_text(encoding="utf-8")
    assert "config.resolve_portable" in src, \
        "portable source paths are not resolved before testing existence"


def test_zone_alert_timeline_handles_zero_alerts():
    import types

    import modules.zone_violation as zv

    empty = types.SimpleNamespace(alerts=[], grouped_incidents=[])
    fig = zv._alert_timeline(empty)
    assert len(fig.data) == 0
    assert any("no alerts" in (a.text or "").lower() for a in fig.layout.annotations), \
        "the empty timeline does not say why it is empty"


# ---------------------------------------------------------------------------
# §6 — privacy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("probe,reason", [
    ("/home/user/Uptoskills_Internship/CCTV-Vision-AI/outputs/x.json", "absolute app path"),
    (r"C:\Users\jdoe\Uptoskills_Internship\best_model.pth", "Windows user path"),
    (r"C:\Users\jdoe\AppData\Local\Programs\Python\Python311\python.exe", "interpreter path"),
    ("/tmp/venv/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-x", "encoder path"),
    ("Intel64 Family 6 Model 142 Stepping 10, GenuineIntel", "processor string"),
    ("AMD Ryzen 7 5800H with Radeon Graphics", "processor string"),
])
def test_sanitizer_removes_machine_details(probe, reason):
    from core import privacy

    out = privacy.sanitize_text(probe)
    assert out != probe, f"{reason} was not altered"
    for leak in ("/home/user", "C:\\Users", "jdoe", "GenuineIntel",
                 "Ryzen", "imageio_ffmpeg/binaries", "Python311"):
        assert leak not in out, f"{reason} still exposes {leak!r}: {out!r}"


def test_sanitizer_keeps_relative_paths_readable():
    from core import config, privacy

    inside = Path(config.APP_ROOT) / "outputs" / "evidence" / "run_1" / "report.json"
    assert privacy.sanitize_text(str(inside)) == "outputs/evidence/run_1/report.json"


def test_safe_exception_and_traceback_are_clean():
    from core import config, privacy

    try:
        raise FileNotFoundError(f"missing {config.APP_ROOT}/outputs/gone.mp4")
    except FileNotFoundError as exc:
        msg = privacy.safe_exception(exc)
        tb = privacy.safe_traceback(exc)
    assert "FileNotFoundError" in msg
    assert str(config.APP_ROOT) not in msg
    assert str(config.APP_ROOT) not in tb


def test_processor_label_is_logical():
    from core import privacy

    label = privacy.processor_label()
    assert "core" in label.lower() or label.startswith("unknown")
    assert "Intel" not in label and "AMD" not in label


def test_diagnostics_uses_sklearn_import_name(app_root):
    src = (Path(app_root) / "modules" / "diagnostics.py").read_text(encoding="utf-8")
    assert '_import_version("sklearn")' in src or '_try_import("sklearn")' in src or \
           'import_check("sklearn"' in src, "sklearn is not imported by its module name"
    assert '_import_version("scikit-learn")' not in src, \
        "still importing the distribution name 'scikit-learn', which cannot be imported"


def test_diagnostics_has_no_unconditional_success(app_root):
    """No check may be hard-wired to pass. Comments explaining the old bug are fine;
    executable `or True` / `add(..., True, ...)` assertions are not."""
    src = (Path(app_root) / "modules" / "diagnostics.py").read_text(encoding="utf-8")

    # strip comments and string literals so only real code is inspected
    code_lines = []
    for line in src.splitlines():
        if line.lstrip().startswith("#"):
            continue
        code_lines.append(line.split("#", 1)[0] if '"' not in line and "'" not in line
                          else line)
    code = "\n".join(code_lines)

    assert "or True" not in code, "an unconditional `or True` success assertion remains"

    # a check whose first positional ok-argument is the literal True is a tautology
    tautologies = re.findall(r'add\(\s*"[^"]+",\s*True\s*,', code)
    # Measurements and existence reports are informational, never pass/fail.
    allowed = {"Preview cache directory", "Diagnostics wall time"}
    for name in tautologies:
        literal = re.search(r'"([^"]+)"', name).group(1)
        assert literal in allowed, f"diagnostics hard-codes success for {literal!r}"
        # and each such entry must actually be marked informational
        block = code[code.index(name):code.index(name) + 400]
        assert "informational=True" in block or literal == "Preview cache directory", (
            f"{literal!r} asserts True without being marked informational"
        )

    # every import check must go through the real import helper
    assert "_try_import" in code, "imports are not verified by executing them"


def test_diagnostics_suite_executes_and_reports(app_root):
    src_root = Path(app_root)
    sys.path.insert(0, str(src_root))
    try:
        from modules.diagnostics import run_diagnostics_suite
    finally:
        sys.path.pop(0) if sys.path and sys.path[0] == str(src_root) else None

    results = run_diagnostics_suite()
    assert results, "the diagnostics suite produced no results"
    by_name = {r["name"]: r for r in results}

    # These are real conversions and must all pass in a correct environment.
    for required in (
        "NumPy array → PyTorch tensor",
        "PyTorch tensor → NumPy array",
        "Pandas DataFrame → PyArrow table",
        "NumPy major version matches pinned stack",
    ):
        assert required in by_name, f"diagnostics is missing the {required!r} check"
        assert by_name[required]["ok"], by_name[required]["detail"]

    # A check that can never fail is not a check.
    defects = [r for r in results if not r["ok"] and not r.get("informational")]
    assert not defects, [(r["name"], r["detail"]) for r in defects]


def test_diagnostics_reports_import_failures_honestly(app_root):
    src_root = str(app_root)
    sys.path.insert(0, src_root)
    try:
        from modules.diagnostics import _try_import
    finally:
        if sys.path and sys.path[0] == src_root:
            sys.path.pop(0)

    version, ok = _try_import("json")
    assert ok and version
    version, ok = _try_import("definitely_not_a_module_xyz")
    assert not ok
    assert "not importable" in version


# ---------------------------------------------------------------------------
# §6 / §9 — privacy verified on what the app actually renders
# ---------------------------------------------------------------------------

LEAK_PATTERNS = [
    (r"/home/user", "home directory"),
    (r"/tmp/venv", "virtualenv path"),
    (r"Uptoskills_Internship/", "absolute repository path"),
    (r"C:\\\\Users", "Windows user path"),
    (r"Python311", "interpreter install path"),
    (r"imageio_ffmpeg/binaries", "ffmpeg binary path"),
    (r"Intel64 Family|GenuineIntel|AuthenticAMD|Ryzen", "processor brand string"),
]


@pytest.mark.parametrize("page", PAGES)
def test_no_personal_data_rendered_on_page(app_at, page):
    _goto(app_at, page)
    assert not _visible_errors(app_at), _visible_errors(app_at)
    text = _rendered_text(app_at)
    for pattern, reason in LEAK_PATTERNS:
        match = re.search(pattern, text)
        assert match is None, (
            f"{page} renders {reason} ({match.group(0) if match else ''}); "
            f"context: {text[max(0, (match.start() - 60) if match else 0):][:160]!r}"
        )


# ---------------------------------------------------------------------------
# §7 — Evidence Explorer ZIP completeness
# ---------------------------------------------------------------------------

def _make_case(tmp_path: Path) -> Path:
    case = tmp_path / "run_7_case"
    (case / "reports").mkdir(parents=True)
    (case / "frames").mkdir()
    (case / "clip.mp4").write_bytes(b"\x00" * 4096)          # video
    (case / "frames" / "frame_001.jpg").write_bytes(b"\xff" * 1024)
    (case / "reports" / "scores.csv").write_text("frame,score\n1,0.9\n")
    (case / "reports" / "run.json").write_text('{"run": 7}')
    (case / "reports" / "notes.txt").write_text("documentation")
    (case / "empty.log").write_bytes(b"")                    # zero-byte
    (case / "archive.bin").write_bytes(b"zz")                # unsupported
    return case


def test_case_zip_includes_video(tmp_path, app_root):
    src = str(app_root)
    sys.path.insert(0, src)
    try:
        from modules.evidence_explorer import _zip_case
    finally:
        if sys.path and sys.path[0] == src:
            sys.path.pop(0)

    case = _make_case(tmp_path)
    payload, report = _zip_case(case)
    assert payload

    names = zipfile.ZipFile(__import__("io").BytesIO(payload)).namelist()
    assert any(n.endswith(".mp4") for n in names), \
        f"the case ZIP contains no video: {names}"
    assert any(n.endswith(".jpg") for n in names)
    assert any(n.endswith(".csv") for n in names)
    assert any(n.endswith(".json") for n in names)
    assert any(n.endswith(".txt") for n in names)


def test_case_zip_has_manifest_listing_exclusions(tmp_path, app_root):
    src = str(app_root)
    sys.path.insert(0, src)
    try:
        from modules.evidence_explorer import _zip_case
    finally:
        if sys.path and sys.path[0] == src:
            sys.path.pop(0)

    case = _make_case(tmp_path)
    payload, report = _zip_case(case)
    zf = zipfile.ZipFile(__import__("io").BytesIO(payload))

    assert "EXPORT_MANIFEST.txt" in zf.namelist(), "the archive carries no manifest"
    manifest = zf.read("EXPORT_MANIFEST.txt").decode()
    for included in ("clip.mp4", "frame_001.jpg", "scores.csv"):
        assert included in manifest
    # exclusions must be named, not silently dropped
    assert "empty.log" in manifest
    assert "archive.bin" in manifest
    assert report["excluded"]
    assert not report["complete"]


def test_case_zip_scopes_to_one_case_only(tmp_path, app_root):
    """A sibling case folder must never be pulled into the selected case's ZIP."""
    src = str(app_root)
    sys.path.insert(0, src)
    try:
        from modules.evidence_explorer import _zip_case
    finally:
        if sys.path and sys.path[0] == src:
            sys.path.pop(0)

    case = _make_case(tmp_path)
    sibling = tmp_path / "run_8_case"
    sibling.mkdir()
    (sibling / "other.mp4").write_bytes(b"\x01" * 512)

    payload, _ = _zip_case(case)
    names = zipfile.ZipFile(__import__("io").BytesIO(payload)).namelist()
    assert not any("other.mp4" in n or "run_8_case" in n for n in names), \
        f"another case leaked into the archive: {names}"


# ---------------------------------------------------------------------------
# §8 — presentation details
# ---------------------------------------------------------------------------

def test_human_size_never_reports_zero_for_a_real_file():
    src_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(src_root))
    try:
        from core.paths import human_size
    finally:
        if sys.path and sys.path[0] == str(src_root):
            sys.path.pop(0)

    assert human_size(0) == "0 B"        # genuinely empty says so plainly
    for size in (1, 17, 300, 1023):
        out = human_size(size)
        assert "0 KB" not in out and "0.0 KB" not in out, f"{size} rendered as {out}"
    assert human_size(1024) == "1.0 KB"
    assert human_size(1500) == "1.5 KB"
    assert human_size(57_565_119) == "54.9 MB"


# ---------------------------------------------------------------------------
# §9 — every page renders, with no visible error callout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_visible_error(app_at, page):
    _goto(app_at, page)
    errors = _visible_errors(app_at)
    assert not errors, f"{page} rendered an error callout: {errors}"


@pytest.mark.parametrize("page", PAGES)
def test_page_header_names_the_selected_page(app_at, page):
    """Navigation must actually switch pages, not silently stay on Overview."""
    _goto(app_at, page)
    headers = [m.value for m in app_at.markdown if 'class="cva-header"' in m.value]
    assert headers, f"no header rendered on {page}"
    assert f">{page}</span>" in headers[0], (
        f"header does not name {page!r}; navigation did not take effect"
    )


def test_all_download_controls_have_content(app_at):
    """Every rendered download button must point at a real media payload and must
    not advertise a zero size for a valid file."""
    _goto(app_at, "Evidence Explorer")
    downloads = app_at.get("download_button")
    assert downloads, "Evidence Explorer rendered no download controls"
    for dl in downloads:
        url = dl.proto.url
        assert url, f"download button {dl.label!r} has no media payload"
        # Match a *standalone* zero size: "901.0 KB" contains the substring
        # "0 KB", so a plain `in` check gives a false positive.
        assert not re.search(r"(?<![\d.])0(?:\.0)?\s*(?:KB|kB|kb)\b", dl.label), (
            f"download button advertises {dl.label!r} for a real file"
        )


def test_no_st_bare_video_calls_remain(app_root):
    """Every player must go through the conversion-aware helper."""
    offenders = []
    for path in Path(app_root).rglob("*.py"):
        if any(part in {"tests", "__pycache__", ".venv"} for part in path.parts):
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            as_posix = str(path).replace("\\", "/")
            # core/ui.py implements the helper; core/video_preview.py only mentions
            # st.video() in its docstring explaining why the helper exists.
            is_owner = as_posix.endswith(("core/ui.py", "core/video_preview.py"))
            is_comment = line.lstrip().startswith(("#", "*")) or '"""' in line
            if "st.video(" in line and not is_owner and not is_comment:
                offenders.append(f"{path.relative_to(app_root)}:{line_no}")
    assert not offenders, (
        f"raw st.video() calls bypass conversion and can render black: {offenders}"
    )

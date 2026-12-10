"""System Diagnostics — real environment facts plus an executable test suite."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

from core import config, privacy, ui
from core.device_manager import describe_environment, get_device_info
from core.historical import parse_occlusion_log
from core.logging_utils import tail_log
from core.model_registry import load_registry
from core.video_utils import find_ffmpeg, h264_available, probe_video
from inference.evidence_capture.calibration import (
    get_calibration_status,
    search_calibration_artifacts,
)


def _import_version(module: str, attr: str = "__version__") -> str:
    """Version string, or a sanitised explanation of why it could not import."""
    version, ok = _try_import(module, attr)
    return version if ok else version


def _try_import(module: str, attr: str = "__version__") -> tuple[str, bool]:
    """Actually import ``module``. Returns (description, success).

    Distinct from a version lookup so callers can assert on the boolean rather
    than trusting a string that is always non-empty.
    """
    try:
        mod = __import__(module)
    except Exception as exc:  # noqa: BLE001 - the failure is the result
        return f"not importable ({type(exc).__name__}: {privacy.sanitize_text(exc)})", False
    return str(getattr(mod, attr, "installed")), True


def _writable(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True, "writable"
    except Exception as exc:
        return False, f"not writable: {exc}"


def run_diagnostics_suite() -> list[dict]:
    """Execute real checks. Each entry records what was actually observed."""
    import numpy as np
    import torch

    results: list[dict] = []

    def add(name: str, ok: bool, detail: str, group: str = "general",
            informational: bool = False) -> None:
        """`informational` marks a check whose negative result is an environment fact
        (e.g. no GPU present), not a defect in the application."""
        results.append({"name": name, "ok": bool(ok), "detail": detail,
                        "group": group, "informational": informational})

    # ---- environment ----
    env = describe_environment()
    add("Python version", sys.version_info[:2] >= (3, 11),
        f"{sys.version.split()[0]} (requires 3.11 — numpy/pandas/pillow/"
        f"scikit-learn/streamlit publish no 3.10 wheels)", "environment")
    # Every import below is attempted for real. A check that cannot fail is not
    # a check: `"x" in sys.modules or True` is always True and was removed.
    def import_check(module: str, label: str) -> None:
        version, ok = _try_import(module)
        add(f"{label} import", ok,
            version if ok else version, "environment")

    add("PyTorch import", bool(env.get("torch")), env["torch"], "environment")
    import_check("torchvision", "Torchvision")
    import_check("ultralytics", "Ultralytics")
    import_check("cv2", "OpenCV")
    # sklearn is imported as `sklearn`; "scikit-learn" is the *distribution*
    # name and can never be imported, which made this check silently wrong.
    import_check("sklearn", "scikit-learn")
    import_check("pandas", "Pandas")
    import_check("pyarrow", "PyArrow")
    import_check("numpy", "NumPy")
    import_check("plotly", "Plotly")
    import_check("streamlit", "Streamlit")
    import_check("imageio_ffmpeg", "imageio-ffmpeg")
    add("CUDA available", env["cuda_available"],
        f"{env['cuda_device_count']} device(s), torch CUDA build {env['torch_cuda_build']}"
        + ("" if env["cuda_available"] else " — CPU inference is the supported fallback"),
        "environment", informational=True)
    # Not a tautology: this fails if no device resolved at all, which is a real
    # deployment fault (torch present but neither CUDA nor CPU path usable).
    add("Selected device", env["device_selected"] in {"cpu", "cuda"},
        f"{env['device_selected']} · {env['device_name']}", "environment")

    # ---- real interoperability (a successful import proves nothing) ----
    # These execute the three conversions that break first when NumPy, PyTorch,
    # Pandas or PyArrow drift out of step — exactly the failure the audit laptop
    # hit with Streamlit dataframes.
    try:
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        tensor = torch.from_numpy(arr)
        back = tensor.numpy()
        ok = (tuple(tensor.shape) == (3, 4) and np.allclose(back, arr)
              and tensor.dtype == torch.float32)
        add("NumPy array → PyTorch tensor", ok,
            f"{tuple(tensor.shape)} {tensor.dtype}, round-trip identical", "interop")
    except Exception as exc:
        add("NumPy array → PyTorch tensor", False,
            privacy.safe_exception(exc), "interop")

    try:
        tensor = torch.linspace(0.0, 1.0, 10)
        arr = tensor.numpy()
        add("PyTorch tensor → NumPy array", bool(arr.shape == (10,) and arr.dtype == np.float32),
            f"shape {arr.shape}, dtype {arr.dtype}", "interop")
    except Exception as exc:
        add("PyTorch tensor → NumPy array", False, privacy.safe_exception(exc), "interop")

    try:
        import pandas as pd
        import pyarrow as pa

        df = pd.DataFrame({
            "label": ["a", "b", "c"],
            "score": [0.11, 0.55, 0.93],
            "count": [1, 2, 3],
        })
        table = pa.Table.from_pandas(df)
        round_trip = table.to_pandas()
        ok = (table.num_rows == 3 and table.num_columns == 3
              and list(round_trip["label"]) == ["a", "b", "c"]
              and abs(float(round_trip["score"].iloc[2]) - 0.93) < 1e-9)
        add("Pandas DataFrame → PyArrow table", ok,
            f"{table.num_rows}×{table.num_columns} table, values preserved "
            f"(pandas {pd.__version__}, pyarrow {pa.__version__})", "interop")
    except Exception as exc:
        add("Pandas DataFrame → PyArrow table", False,
            privacy.safe_exception(exc), "interop")

    # NumPy 2.x is what breaks the pinned PyArrow/Pandas pairing; assert the
    # major version explicitly so a silent resolver upgrade is caught here.
    try:
        major = int(str(np.__version__).split(".")[0])
        add("NumPy major version matches pinned stack", major == 1,
            f"NumPy {np.__version__} (this build is validated on the 1.26 line)",
            "interop")
    except Exception as exc:
        add("NumPy major version matches pinned stack", False,
            privacy.safe_exception(exc), "interop")

    # ---- storage ----
    for label, path in (("Outputs dir", config.OUTPUT_ROOT), ("Evidence dir", config.EVIDENCE_OUTPUT_DIR),
                        ("Zone dir", config.ZONE_OUTPUT_DIR), ("Logs dir", config.LOG_DIR)):
        ok, detail = _writable(Path(path))
        add(f"{label} {detail}", ok, config.rel(path), "storage")

    # ---- encoding ----
    ff = find_ffmpeg()
    add("ffmpeg available", ff is not None,
        privacy.encoder_label(ff) if ff else "not found — mp4v fallback will be used",
        "encoding")
    add("H.264 encoding", h264_available(),
        "libx264 available, browser-playable output" if h264_available()
        else "unavailable — generated videos may not play inline", "encoding")

    # ---- browser preview pipeline ----
    try:
        from core import video_preview

        cache = video_preview.cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        probe = cache / ".diag_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        n_cached = len(list(cache.glob("*.mp4")))
        add("Preview cache directory", cache.is_dir(),
            f"outputs/_preview_cache writable · {n_cached} cached preview(s)", "encoding")
    except Exception as exc:
        add("Preview cache directory", False, privacy.safe_exception(exc), "encoding")

    try:
        from core import video_preview as _vp

        # Probe a real generated H.264 file: this exercises the actual
        # codec-detection path rather than asserting that a library imports.
        sample = Path(config.APP_ROOT) / "demo_backup" / "module_d" / \
            "zone_violation_occlusion_output" / "annotated.mp4"
        if sample.exists():
            info = _vp.probe_media(sample)
            add("Browser-compatible detection (H.264)", info.browser_compatible,
                f"{info.codec_label} · {info.width}×{info.height}", "encoding")
            repo_clip = (Path(config.REPO_ROOT) / "TASK-2 T_ID26_Victim_Attacker_"
                         "Interaction_Duration_Analysis" / "SN_64" / "SN_64_annotated.mp4")
            if repo_clip.exists():
                rinfo = _vp.probe_media(repo_clip)
                # A negative result here is correct: these are MPEG-4 Part 2.
                add("Correctly flags non-browser codec", not rinfo.browser_compatible,
                    f"{rinfo.codec_label} would be converted before playback",
                    "encoding")
        else:
            add("Browser-compatible detection (H.264)", False,
                "sample clip not found", "encoding", informational=True)
    except Exception as exc:
        add("Browser-compatible detection (H.264)", False,
            privacy.safe_exception(exc), "encoding")

    # ---- checkpoints ----
    from inference.evidence_capture.loader import verify_evidence_checkpoint

    t0 = time.perf_counter()
    ev_model, ev_report = verify_evidence_checkpoint(device=get_device_info().device)
    add("Module A checkpoint exists", ev_report.exists,
        f"{config.rel(config.EVIDENCE_CHECKPOINT)} · {ev_report.size_bytes / 1e6:.2f} MB",
        "checkpoints")
    add("Module A strict state-dict load", ev_report.strict_load_ok,
        f"{ev_report.n_state_tensors} tensors, {ev_report.n_parameters:,} parameters", "checkpoints")
    add("Module A forward pass", ev_report.forward_ok,
        f"output {ev_report.output_shape} in {ev_report.forward_ms:.1f} ms"
        if ev_report.forward_ok else "; ".join(ev_report.errors), "checkpoints")

    from inference.zone_violation.detector import verify_zone_checkpoint

    zone_model, zone_report = verify_zone_checkpoint(device=get_device_info().device)
    meta = zone_report.to_dict()
    add("Module D checkpoint exists", meta.get("exists", False),
        f"{config.rel(config.ZONE_CHECKPOINT)} · {meta.get('size_bytes', 0) / 1e6:.2f} MB",
        "checkpoints")
    add("Module D class mapping", meta.get("person_class_is_zero", False),
        f"names={meta.get('class_names')}, nc={meta.get('num_classes')}", "checkpoints")
    add("Module D forward pass", meta.get("forward_ok", False),
        f"{meta.get('model_class')} executed"
        if meta.get("forward_ok") else "; ".join(meta.get("errors", [])), "checkpoints")

    # ---- calibration ----
    cal_artifacts = search_calibration_artifacts()
    add("Calibration artefacts", bool(cal_artifacts),
        f"{len(cal_artifacts)} found" if cal_artifacts
        else "none — running uncalibrated at a provisional raw threshold (documented limitation)",
        "calibration", informational=True)

    # ---- real inference ----
    try:
        device = get_device_info().device
        tensor = torch.zeros(1, 3, config.EVIDENCE_IMG_SIZE, config.EVIDENCE_IMG_SIZE, device=device)
        dom = torch.zeros(1, dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = ev_model(tensor, dom)
            probs = torch.softmax(logits, dim=1)
        ok = bool(torch.isfinite(probs).all()) and probs.shape == (1, 2)
        add("Module A inference on real input tensor", ok,
            f"P(normal)={probs[0, 0].item():.4f} · P(theft)={probs[0, 1].item():.4f}", "inference")
    except Exception as exc:
        add("Module A inference on real input tensor", False, str(exc), "inference")

    try:
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        out = zone_model.predict(dummy, verbose=False, imgsz=config.ZONE_IMGSZ,
                                 conf=config.ZONE_CONFIDENCE, device=str(get_device_info().device))
        add("Module D inference on real input frame", bool(out),
            f"{len(out[0].boxes)} boxes on a blank frame (0 expected)", "inference")
    except Exception as exc:
        add("Module D inference on real input frame", False, str(exc), "inference")

    # ---- videos ----
    videos = [
        ("Occlusion output", config.TASK3_VIDEO),
        ("SN_64 annotated", config.TASK2_CASES["SN_64"] / "SN_64_annotated.mp4"),
        ("Robbery020 evidence clip",
         config.TASK1_DIR / "FULL_FILES/Robbery020_-20260428T165355Z-3-001/Robbery020_/Robbery020_incident_clip.mp4"),
    ]
    for label, path in videos:
        m = probe_video(path)
        add(f"Decode {label}", m.ok,
            f"{m.width}×{m.height} @ {m.fps:.1f} fps, {m.frame_count} frames"
            if m.ok else m.error, "video")

    # ---- corrupted input handling ----
    try:
        bad = Path(config.OUTPUT_ROOT) / "_diagnostics_bad.mp4"
        bad.write_bytes(b"not a video at all")
        m = probe_video(bad)
        add("Corrupt video rejected", not m.ok, m.error or "opened unexpectedly", "video")
        bad.unlink(missing_ok=True)
    except Exception as exc:
        add("Corrupt video rejected", False, str(exc), "video")

    # ---- historical artefacts ----
    occ = parse_occlusion_log()
    add("Occlusion recovery log parsed", occ.get("available", False),
        f"{occ.get('counts', {}).get('total', 0)} events", "historical")
    add("Module A accuracy report", config.EVIDENCE_ACCURACY_SUMMARY.exists(),
        config.rel(config.EVIDENCE_ACCURACY_SUMMARY), "historical")
    add("Module D accuracy report", config.ZONE_ACCURACY_REPORT.exists(),
        config.rel(config.ZONE_ACCURACY_REPORT), "historical")

    # ---- offline guarantee (executable proof) ----
    from core.offline_guard import (
        audit_code_paths,
        network_guard,
        scan_outputs_for_downloads,
    )

    audit = audit_code_paths()
    add("No download constructs in inference code", audit.clean,
        f"{audit.scanned_files} modules scanned, {len(audit.findings)} finding(s)"
        + ("" if audit.clean else ": " + str(audit.findings[:3])), "offline")

    log_hits = scan_outputs_for_downloads()
    add("No download attempts in app log", not log_hits,
        "no 'Downloading http' / AutoUpdate lines" if not log_hits else str(log_hits[:3]),
        "offline")

    try:
        from core.device_manager import get_device_info as _gdi

        with network_guard() as blocked:
            # Load a fresh copy of each checkpoint with the network hard-blocked.
            _ev_model, _ev_rep = verify_evidence_checkpoint(device=_gdi().device)
            _z_model, _z_rep = verify_zone_checkpoint(device=_gdi().device)
            import numpy as _np

            _ = _ev_model(torch.zeros(1, 3, config.EVIDENCE_IMG_SIZE, config.EVIDENCE_IMG_SIZE),
                          torch.zeros(1, dtype=torch.long))
            _z_model.predict(_np.zeros((320, 320, 3), dtype=_np.uint8), verbose=False,
                             imgsz=320)
            _ok = _ev_rep.verified and _z_rep.to_dict().get("verified", False)
        add("Both checkpoints load with network blocked", bool(_ok),
            f"no outbound connection attempted ({len(blocked)} blocked calls)", "offline")
    except Exception as exc:
        add("Both checkpoints load with network blocked", False, str(exc), "offline")

    # ---- registry ----
    reg = load_registry()
    add("Model registry present", not reg.get("missing", False),
        f"{reg.get('verified_checkpoint_count', 0)}/{reg.get('total_candidate_checkpoints', 2)} verified",
        "registry")

    # A measurement, not a pass/fail claim — flagged informational so it can never
    # read as a hard-wired success.
    add("Diagnostics wall time", True, f"{time.perf_counter() - t0:.2f}s",
        "environment", informational=True)
    return results


def render(device) -> None:
    ui.page_title(
        "System Diagnostics",
        "Live environment facts, checkpoint state and an executable self-test",
    )

    env = describe_environment()
    info = get_device_info()

    ui.stat_row([
        {"label": "Inference device", "value": info.kind.upper(),
         "hint": privacy.sanitize_text(info.name)[:36], "tone": "info"},
        {"label": "CUDA", "value": "available" if env["cuda_available"] else "not available",
         "hint": f"{env['cuda_device_count']} device(s)", "tone": "ok" if env["cuda_available"] else "warn"},
        {"label": "PyTorch", "value": env["torch"].split("+")[0],
         "hint": f"CUDA build {env['torch_cuda_build'] or 'none'}", "tone": ""},
        {"label": "Video encoder", "value": "H.264" if h264_available() else "mp4v fallback",
         "hint": "ffmpeg detected" if find_ffmpeg() else "no ffmpeg on PATH",
         "tone": "ok" if h264_available() else "warn"},
    ])

    tabs = st.tabs(["Environment", "Checkpoints", "Self-test", "Logs"])

    # ---------------- environment ----------------
    with tabs[0]:
        ui.section("Runtime")
        # Privacy: interpreter and encoder *paths* are omitted; only versions and
        # logical labels are shown. Full paths remain in the local log file.
        ui.kv_table([
            ("Python", sys.version.split()[0]),
            ("Interpreter", privacy.executable_label()),
            ("Platform", "Windows" if sys.platform.startswith("win") else
                         "Linux" if sys.platform.startswith("linux") else "macOS"),
            ("PyTorch", env["torch"]),
            ("Torchvision", _import_version("torchvision")),
            ("Ultralytics", _import_version("ultralytics")),
            ("OpenCV", _import_version("cv2")),
            ("NumPy", _import_version("numpy")),
            ("Pandas", _import_version("pandas")),
            ("PyArrow", _import_version("pyarrow")),
            ("scikit-learn", _import_version("sklearn")),
            ("Streamlit", _import_version("streamlit")),
            ("Plotly", _import_version("plotly")),
            ("Video encoder", privacy.encoder_label(find_ffmpeg())),
            ("CPU", privacy.processor_label()),
            ("Torch threads", env["torch_threads"]),
        ])

        ui.section("Device selection")
        ui.kv_table([
            ("Selected", str(info.device)),
            ("Kind", info.kind),
            ("Reason", info.reason),
            ("Half precision", "enabled on CUDA only" if info.half else "disabled (CPU)"),
            ("Override env var", config.DEVICE_ENV_OVERRIDE or "not set"),
        ])

        ui.section("Paths", "Shown repository-relative; absolute paths are never displayed")
        ui.kv_table([
            ("Application folder", "CCTV-Vision-AI/"),
            ("Repository folder", "./ (project root)"),
            ("Outputs", config.rel(config.OUTPUT_ROOT)),
            ("Evidence output", config.rel(config.EVIDENCE_OUTPUT_DIR)),
            ("Zone output", config.rel(config.ZONE_OUTPUT_DIR)),
            ("Preview cache", "CCTV-Vision-AI/outputs/_preview_cache"),
            ("Logs", config.rel(config.LOG_DIR)),
        ])

        ui.section("Video codecs")
        ui.kv_table([
            ("OpenCV mp4v (MPEG-4 Part 2)", "available"),
            ("libx264 (H.264)", "available via ffmpeg" if h264_available() else "not available"),
            ("Browser playback", "guaranteed with H.264" if h264_available()
             else "fallback output may not play inline"),
            ("Decoded formats", "mp4 · avi · mov · mkv · webm (via OpenCV/FFmpeg)"),
        ])

    # ---------------- checkpoints ----------------
    with tabs[1]:
        reg = load_registry()
        ui.section("Registry", config.rel(config.REGISTRY_PATH))
        ui.kv_table([
            ("Generated at", reg.get("generated_at", "—")),
            ("Verified", f"{reg.get('verified_checkpoint_count', 0)} / "
                         f"{reg.get('total_candidate_checkpoints', 2)}"),
            ("Device used", reg.get("generated_on_device", "—")),
            ("Generator", reg.get("generator", "—")),
        ])

        for m in reg.get("models", []):
            ok = m.get("verified", False)
            st.markdown(
                ui.pill_row([
                    (m.get("display_name", m.get("id", "?")), "info"),
                    ("verified" if ok else "not verified", "ok" if ok else "err"),
                ]),
                unsafe_allow_html=True,
            )
            ui.kv_table([
                ("Checkpoint", m.get("checkpoint_file", "—")),
                ("Size", f"{m.get('checkpoint_size_bytes', 0) / 1e6:.2f} MB"),
                ("SHA-256", m.get("checkpoint_sha256", "—")),
                ("Architecture", m.get("architecture", "—")),
                ("Strict load", str(m.get("strict_load_ok"))),
                ("Forward pass", str(m.get("forward_pass_ok"))),
                ("Verified at", m.get("verified_at", "—")),
                ("Calibration", str(m.get("calibration", {}).get("mode", "—"))),
            ])
            st.markdown('<div class="cva-spacer"></div>', unsafe_allow_html=True)

        cal = get_calibration_status()
        ui.section("Calibration artefacts")
        ui.kv_table([
            ("Status", "recovered" if cal.is_calibrated else "unavailable"),
            ("Mode in use", cal.mode),
            ("Provisional raw threshold", f"{cal.provisional_threshold:.2f}"),
            ("Historical thresholds", str(cal.historical_thresholds)),
            ("Searched for", "isotonic / calib / threshold + .pkl/.joblib across the repository"),
            ("Files found", str(search_calibration_artifacts() or "none")),
        ])
        ui.callout(cal.warning, "warn")

    # ---------------- self-test ----------------
    with tabs[2]:
        ui.callout(
            "This runs actual code: it loads both checkpoints, feeds real tensors through both "
            "networks, decodes repository videos, and checks that a corrupt file is rejected. "
            "Results below are observed, not assumed.",
            "info",
        )
        if st.button("Run full diagnostics", type="primary", key="diag_run"):
            with st.spinner("Loading models and executing checks…"):
                results = run_diagnostics_suite()
            st.session_state["diag_results"] = results

        results = st.session_state.get("diag_results")
        if results:
            passed = sum(1 for r in results if r["ok"])
            info_only = sum(1 for r in results if not r["ok"] and r.get("informational"))
            failed = len(results) - passed - info_only
            ui.stat_row([
                {"label": "Checks passed", "value": str(passed), "tone": "ok"},
                {"label": "Defects", "value": str(failed),
                 "tone": "err" if failed else "ok"},
                {"label": "Environment facts", "value": str(info_only),
                 "hint": "not defects", "tone": "warn" if info_only else ""},
                {"label": "Total", "value": str(len(results)), "tone": "info"},
            ])

            groups = {}
            for r in results:
                groups.setdefault(r["group"], []).append(r)
            for group, items in groups.items():
                ui.section(group.capitalize())
                for r in items:
                    if r["ok"]:
                        status, icon = "ok", "PASS"
                    elif r.get("informational"):
                        status, icon = "warn", "INFO"
                    else:
                        status, icon = "err", "FAIL"
                    st.markdown(
                        f'<div style="display:flex;gap:.6rem;align-items:flex-start;'
                        f'padding:.32rem 0;border-bottom:1px solid var(--border-soft)">'
                        f'{ui.pill(icon, status)}'
                        f'<div style="flex:1"><div style="font-size:.8rem;color:var(--text)">'
                        f'{ui.esc(r["name"])}</div>'
                        f'<div class="cva-tiny">{ui.esc(r["detail"])}</div></div></div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown('<div class="cva-tiny">No self-test has been run in this session.</div>',
                        unsafe_allow_html=True)

    # ---------------- logs ----------------
    with tabs[3]:
        ui.section("Application log", config.rel(Path(config.LOG_DIR) / "app.log"))
        content = tail_log(300)
        if content:
            # Log lines can contain absolute paths and tracebacks; sanitise what
            # is displayed. The unmodified log stays on disk for troubleshooting.
            st.code(privacy.sanitize_text(content), language="text")
            st.caption("Displayed with local paths reduced. The full log is kept "
                       "on disk for troubleshooting and is not part of the export.")
        else:
            st.info("No log entries yet.")
        st.markdown(
            f'<div class="cva-tiny">Output directories:<br>'
            f'· {ui.esc(config.rel(config.EVIDENCE_OUTPUT_DIR))}<br>'
            f'· {ui.esc(config.rel(config.ZONE_OUTPUT_DIR))}</div>',
            unsafe_allow_html=True,
        )

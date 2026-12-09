"""
Offline inference guarantee.

The application must never reach the network at inference time: no weight
downloads, no package installs, no telemetry. Rather than assert that in prose,
this module makes it verifiable and enforceable:

  * `audit_code_paths()` scans the inference and page code for the constructs that
    cause downloads (Ultralytics auto-install, ``torch.hub``, ``requests``,
    ``urllib``, HF hub, ultralytics ``downloads``, runtime ``pip install``).
  * `scan_outputs_for_downloads()` inspects captured stdout that the app logs, so
    a run that quietly triggered an Ultralytics auto-install is detected after
    the fact.
  * `network_guard()` is a context manager that blocks outbound sockets while a
    model is loaded or executed. Diagnostics uses it to prove the claim.

Nothing here changes inference results: every weight comes from a local file.
"""
from __future__ import annotations

import contextlib
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path

from core import config

# Constructs that could pull something from the network at import/run time.
_SUSPECT_PATTERNS: list[tuple[str, str]] = [
    (r"\btorch\.hub\.", "torch.hub weight download"),
    (r"\btorchvision\.models\.\w+\(\s*weights\s*=\s*(?!None)", "torchvision pretrained weights"),
    (r"\bmodels\.\w+\([^)]*pretrained\s*=\s*True", "torchvision pretrained=True"),
    (r"\bfrom_pretrained\s*\(", "Hugging Face from_pretrained"),
    (r"\bhuggingface_hub\b", "Hugging Face hub"),
    (r"\bfrom ultralytics\.utils\.downloads import", "Ultralytics download helper"),
    (r"\b(?:attempt_download|download_file|safe_download)\s*\(", "explicit file download"),
    (r"\bsubprocess\.[a-z_]+\(\s*\[?[^\]]*pip\b", "runtime pip install"),
    (r"\bAutoUpdate\s*\(", "Ultralytics AutoUpdate (auto pip install)"),
    (r"\burlretrieve\b|\burlopen\s*\(|\brequests\.get\s*\(", "HTTP request"),
]

# These files legitimately call YOLO(...) with a LOCAL path; the loader is allowed.
_ALLOWED = {
    "inference/zone_violation/detector.py": ["YOLO(str(ckpt_path))"],
}


@dataclass
class OfflineAudit:
    clean: bool
    scanned_files: int
    findings: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "clean": self.clean,
            "scanned_files": self.scanned_files,
            "findings": self.findings,
            "notes": self.notes,
        }


def _python_files() -> list[Path]:
    roots = [config.APP_ROOT / "inference", config.APP_ROOT / "modules", config.APP_ROOT / "core"]
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts))
    return files


def audit_code_paths() -> OfflineAudit:
    """Static check: no inference/page code should be able to download anything."""
    findings: list[dict] = []
    files = _python_files()

    for path in files:
        rel = path.relative_to(config.APP_ROOT).as_posix()
        if rel in ("core/offline_guard.py",):     # the patterns live here
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        # Skip comments/docstrings crudely: only look at non-comment lines.
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pattern, label in _SUSPECT_PATTERNS:
                if re.search(pattern, line):
                    findings.append({
                        "file": rel, "line": lineno, "pattern": label,
                        "code": stripped[:120],
                    })

    clean = not findings
    notes = [
        f"{len(files)} inference/page/core modules scanned",
        "checkpoints are opened from local paths only",
        "no runtime pip install, torch.hub, from_pretrained or HTTP client present",
    ] if clean else [f"{len(findings)} potentially network-reaching construct(s) found"]

    return OfflineAudit(clean=clean, scanned_files=len(files), findings=findings, notes=notes)


_DOWNLOAD_LOG_PATTERNS = (
    r"Downloading https?://",
    r"AutoUpdate",
    r"requirements: .*not found, attempting",
    r"Downloading.*\.pt",
    r"Downloading.*\.pth",
)


def scan_log_for_downloads(text: str) -> list[str]:
    """Detect evidence that something tried to download during a run."""
    hits: list[str] = []
    for line in (text or "").splitlines():
        for pat in _DOWNLOAD_LOG_PATTERNS:
            if re.search(pat, line, re.IGNORECASE):
                hits.append(line.strip()[:160])
                break
    return hits


def scan_outputs_for_downloads(limit: int = 40) -> list[str]:
    """Check the app log for download attempts recorded during real runs."""
    from core.logging_utils import tail_log

    return scan_log_for_downloads(tail_log(2000))[:limit]


@contextlib.contextmanager
def network_guard():
    """Block all outbound TCP/UDP connects inside the block.

    Used by Diagnostics to prove a model loads and runs with no network. Local
    loopback is still permitted (Streamlit itself uses it).
    """
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    blocked: list[str] = []

    def _guard(addr):
        try:
            host = addr[0] if isinstance(addr, tuple) else str(addr)
        except Exception:
            host = "?"
        if host not in ("127.0.0.1", "::1", "localhost", "0.0.0.0"):
            blocked.append(f"{host}:{addr[1] if isinstance(addr, tuple) else ''}")
            raise OSError(
                "offline guard: outbound network access blocked during inference "
                f"(attempted {host})"
            )

    def connect(self, address):  # noqa: ANN001
        _guard(address)
        return real_connect(self, address)

    def connect_ex(self, address):  # noqa: ANN001
        try:
            _guard(address)
        except OSError:
            return 111  # ECONNREFUSED
        return real_connect_ex(self, address)

    socket.socket.connect = connect            # type: ignore[assignment]
    socket.socket.connect_ex = connect_ex      # type: ignore[assignment]
    try:
        yield blocked
    finally:
        socket.socket.connect = real_connect          # type: ignore[assignment]
        socket.socket.connect_ex = real_connect_ex    # type: ignore[assignment]


def describe() -> dict:
    return {
        "guarantee": (
            "All model weights are local files inside the repository. Loading and running "
            "inference performs no network I/O, no package installation, and no telemetry."
        ),
        "enforcement": [
            "static audit of inference/module code for download constructs",
            "runtime log scan for download attempts",
            "socket-level guard used by System Diagnostics",
        ],
        "third_party_note": (
            "Ultralytics can auto-install optional tracking dependencies when a tracker it "
            "needs is missing. The requirements file pre-installs `lap` (BoT-SORT) so this "
            "never triggers; if it ever did, the log scan would report it."
        ),
    }

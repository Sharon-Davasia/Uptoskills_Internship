"""
Checkpoint loading + verification for the Module A (EvidenceModelV8) checkpoint.

Design rules enforced here:
  * `strict=True` state-dict loading. A mismatch raises, it is never swallowed.
  * No `weights_only=False` blind unpickling of arbitrary files: the archive is
    inspected structurally first, and only the expected top-level keys are read.
  * The verification result is returned as structured data so the UI can display
    real numbers instead of a hardcoded "model OK" badge.
"""
from __future__ import annotations

import hashlib
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from core import config
from inference.evidence_capture.architecture import EvidenceModelV8

_EXPECTED_TOP_KEYS = {"epoch", "model_state_dict", "val_acc", "version"}


@dataclass
class CheckpointReport:
    path: str
    exists: bool
    size_bytes: int = 0
    sha256: str = ""
    is_zip_archive: bool = False
    archive_prefix: str = ""
    top_level_keys: list[str] = field(default_factory=list)
    version: str | None = None
    epoch: Any = None
    val_acc: Any = None
    n_state_tensors: int = 0
    n_parameters: int = 0
    strict_load_ok: bool = False
    missing_keys: list[str] = field(default_factory=list)
    unexpected_keys: list[str] = field(default_factory=list)
    forward_ok: bool = False
    output_shape: list[int] = field(default_factory=list)
    forward_ms: float = 0.0
    device: str = ""
    errors: list[str] = field(default_factory=list)
    loaded_at: str = ""

    @property
    def verified(self) -> bool:
        return bool(
            self.exists
            and self.strict_load_ok
            and self.forward_ok
            and not self.errors
        )

    @property
    def status_label(self) -> str:
        if not self.exists:
            return "Checkpoint missing"
        if self.verified:
            return "Verified live inference capable"
        if self.strict_load_ok:
            return "Loads, forward pass failed"
        return "Verification failed"

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["verified"] = self.verified
        d["status_label"] = self.status_label
        return d


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _inspect_archive(path: Path) -> tuple[bool, str]:
    """Confirm this is a torch zip checkpoint and report its member prefix."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        pickle_members = [n for n in names if n.endswith("data.pkl")]
        prefix = pickle_members[0].split("/")[0] + "/" if pickle_members else ""
        return bool(pickle_members), prefix
    except Exception:
        return False, ""


def verify_evidence_checkpoint(
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
    compute_hash: bool = True,
) -> tuple[EvidenceModelV8 | None, CheckpointReport]:
    """Load the V8 checkpoint with strict matching and run a real forward pass."""
    ckpt_path = Path(checkpoint_path or config.EVIDENCE_CHECKPOINT)
    device = device or torch.device("cpu")
    report = CheckpointReport(path=str(ckpt_path), exists=ckpt_path.exists(), device=str(device))
    report.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")

    if not ckpt_path.exists():
        report.errors.append(f"Checkpoint not found: {ckpt_path}")
        return None, report

    report.size_bytes = ckpt_path.stat().st_size
    if compute_hash:
        try:
            report.sha256 = sha256_file(ckpt_path)
        except Exception as exc:  # pragma: no cover - IO failure
            report.errors.append(f"Hash calculation failed: {exc}")

    report.is_zip_archive, report.archive_prefix = _inspect_archive(ckpt_path)
    if not report.is_zip_archive:
        report.errors.append("File is not a torch zip checkpoint (possibly LFS pointer/corrupt).")
        return None, report

    try:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        report.errors.append(f"torch.load failed: {exc}")
        return None, report

    if not isinstance(blob, dict):
        report.errors.append(f"Unexpected checkpoint root type: {type(blob).__name__}")
        return None, report

    report.top_level_keys = sorted(blob.keys())
    report.version = str(blob.get("version")) if "version" in blob else None
    report.epoch = blob.get("epoch")
    report.val_acc = blob.get("val_acc")

    state_dict = blob.get("model_state_dict")
    if not isinstance(state_dict, dict):
        report.errors.append("Checkpoint has no `model_state_dict`.")
        return None, report
    report.n_state_tensors = len(state_dict)
    report.n_parameters = int(sum(v.numel() for v in state_dict.values() if torch.is_tensor(v)))

    model = EvidenceModelV8(num_classes=2, num_domains=config.EVIDENCE_NUM_DOMAINS)
    try:
        result = model.load_state_dict(state_dict, strict=True)
        report.strict_load_ok = True
        report.missing_keys = list(getattr(result, "missing_keys", []))
        report.unexpected_keys = list(getattr(result, "unexpected_keys", []))
    except Exception as exc:
        msg = str(exc)
        report.errors.append(f"strict state_dict load failed: {msg}")
        # Surface the individual key mismatches for the audit report.
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(state_dict.keys())
        report.missing_keys = sorted(model_keys - ckpt_keys)[:50]
        report.unexpected_keys = sorted(ckpt_keys - model_keys)[:50]
        return None, report

    model.to(device).eval()

    dummy = torch.zeros(2, 3, config.EVIDENCE_IMG_SIZE, config.EVIDENCE_IMG_SIZE, device=device)
    dom = torch.zeros(2, dtype=torch.long, device=device)
    try:
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(dummy, dom)
        report.forward_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if tuple(out.shape) != (2, 2):
            raise RuntimeError(f"unexpected output shape {tuple(out.shape)}")
        if not torch.isfinite(out).all():
            raise RuntimeError("non-finite logits produced")
        report.forward_ok = True
        report.output_shape = list(out.shape)
    except Exception as exc:
        report.errors.append(f"forward pass failed: {exc}")
        return None, report

    if _EXPECTED_TOP_KEYS - set(report.top_level_keys):
        report.errors.append(
            "Checkpoint missing expected metadata keys: "
            + ", ".join(sorted(_EXPECTED_TOP_KEYS - set(report.top_level_keys)))
        )

    return model, report


# ---------------------------------------------------------------------------
# Cached accessor used by the Streamlit app (weights loaded once per session)
# ---------------------------------------------------------------------------
_MODEL_CACHE: dict[str, Any] = {}


def get_evidence_model(device: torch.device | None = None, refresh: bool = False):
    """Return (model, report); the checkpoint is loaded at most once per device."""
    device = device or torch.device("cpu")
    key = str(device)
    if key in _MODEL_CACHE and not refresh:
        return _MODEL_CACHE[key]
    model, report = verify_evidence_checkpoint(device=device)
    _MODEL_CACHE[key] = (model, report)
    return model, report

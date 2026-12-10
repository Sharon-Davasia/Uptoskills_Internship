"""
Checkpoint loading + verification for Module D (zone violation YOLO detector).

The original pipeline calls ``YOLO(best_model_path).track(...)``. This module keeps
that behaviour but records what the checkpoint actually is, instead of assuming
"YOLOv8m because the training script used one".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core import config
from inference.evidence_capture.loader import sha256_file


@dataclass
class YoloCheckpointReport:
    path: str
    exists: bool
    size_bytes: int = 0
    sha256: str = ""
    task: str = ""
    model_class: str = ""
    num_classes: int = 0
    class_names: dict = field(default_factory=dict)
    params: int = 0
    gflops: float = 0.0
    stride: list[int] = field(default_factory=list)
    checkpoint_version: str | None = None
    train_args_model: str | None = None
    train_args_imgsz: Any = None
    train_metrics: dict = field(default_factory=dict)
    person_class_is_zero: bool = False
    forward_ok: bool = False
    device: str = ""
    errors: list[str] = field(default_factory=list)
    loaded_at: str = ""

    @property
    def verified(self) -> bool:
        return bool(self.exists and self.forward_ok and self.person_class_is_zero and not self.errors)

    @property
    def status_label(self) -> str:
        if not self.exists:
            return "Checkpoint missing"
        if self.verified:
            return "Verified live inference capable"
        return "Verification failed"

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["verified"] = self.verified
        d["status_label"] = self.status_label
        return d


def verify_zone_checkpoint(
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
    compute_hash: bool = True,
) -> tuple[Any, YoloCheckpointReport]:
    """Load the YOLO checkpoint and execute a genuine forward pass."""
    from ultralytics import YOLO

    ckpt_path = Path(checkpoint_path or config.ZONE_CHECKPOINT)
    device = device or torch.device("cpu")
    report = YoloCheckpointReport(path=str(ckpt_path), exists=ckpt_path.exists(), device=str(device))
    report.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")

    if not ckpt_path.exists():
        report.errors.append(f"Checkpoint not found: {ckpt_path}")
        return None, report

    report.size_bytes = ckpt_path.stat().st_size
    if compute_hash:
        try:
            report.sha256 = sha256_file(ckpt_path)
        except Exception as exc:
            report.errors.append(f"Hash calculation failed: {exc}")

    try:
        model = YOLO(str(ckpt_path))
    except Exception as exc:
        report.errors.append(f"YOLO() load failed: {exc}")
        return None, report

    net = getattr(model, "model", None)
    if net is None:
        report.errors.append("Loaded object has no `.model` attribute.")
        return None, report

    report.task = getattr(model, "task", "") or ""
    report.model_class = type(net).__name__
    report.num_classes = int(getattr(net, "nc", 0) or 0)
    names = getattr(model, "names", None) or {}
    report.class_names = {int(k): str(v) for k, v in names.items()}
    report.person_class_is_zero = report.class_names.get(0, "").lower() == "person"

    try:
        report.params = int(sum(p.numel() for p in net.parameters()))
    except Exception:
        pass
    try:
        report.gflops = float(getattr(net, "gflops", 0.0) or 0.0)
    except Exception:
        pass
    try:
        stride = getattr(net, "stride", None)
        report.stride = [int(x) for x in (stride.tolist() if hasattr(stride, "tolist") else stride or [])]
    except Exception:
        pass

    ckpt = getattr(model, "ckpt", None) or {}
    report.checkpoint_version = str(ckpt.get("version")) if ckpt.get("version") is not None else None
    train_args = ckpt.get("train_args") or {}
    if isinstance(train_args, dict):
        report.train_args_model = train_args.get("model")
        report.train_args_imgsz = train_args.get("imgsz")
    metrics = ckpt.get("train_metrics") or {}
    if isinstance(metrics, dict):
        report.train_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    # Genuine forward pass: a deterministic synthetic frame through the network.
    probe = np.zeros((480, 640, 3), dtype=np.uint8)
    probe[100:380, 200:440] = 128
    try:
        t0 = time.perf_counter()
        results = model.predict(
            probe, verbose=False, imgsz=config.ZONE_IMGSZ, conf=config.ZONE_CONFIDENCE,
            device=str(device), classes=[0],
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        if not results:
            raise RuntimeError("predict() returned no results")
        _ = results[0].boxes
        report.forward_ok = True
        report.errors = [e for e in report.errors]
        report.train_metrics = dict(report.train_metrics)
        report.train_metrics["_probe_ms"] = round(elapsed, 2)
    except Exception as exc:
        report.errors.append(f"forward pass failed: {exc}")
        return None, report

    if not report.person_class_is_zero:
        report.errors.append(
            f"Class 0 is '{report.class_names.get(0)}', not 'person' — classes=[0] filter would be wrong."
        )

    return model, report


_YOLO_CACHE: dict[tuple[str, str], Any] = {}


def get_zone_model(device: torch.device | None = None, refresh: bool = False):
    """Return (model, report) with the YOLO weights loaded once per device."""
    device = device or torch.device("cpu")
    key = (str(config.ZONE_CHECKPOINT), str(device))
    if key in _YOLO_CACHE and not refresh:
        return _YOLO_CACHE[key]
    model, report = verify_zone_checkpoint(device=device)
    _YOLO_CACHE[key] = (model, report)
    return model, report

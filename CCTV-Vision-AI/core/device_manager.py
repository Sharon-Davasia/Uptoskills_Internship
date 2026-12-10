"""Torch device selection with automatic CUDA detection and safe CPU fallback."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from core import config


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    kind: str            # "cuda" | "cpu"
    name: str
    cuda_available: bool
    cuda_device_count: int
    torch_cuda_version: str | None
    reason: str          # why this device was chosen

    @property
    def label(self) -> str:
        if self.kind == "cuda":
            return f"CUDA · {self.name}"
        return f"CPU · {self.name}"

    @property
    def half(self) -> bool:
        """fp16 is only safe on CUDA; CPU stays fp32."""
        return self.kind == "cuda"


_cached: DeviceInfo | None = None


def _cpu_name() -> str:
    try:
        import platform
        return platform.processor() or platform.machine() or "CPU"
    except Exception:
        return "CPU"


def get_device_info(force_refresh: bool = False) -> DeviceInfo:
    """Resolve the inference device once, respecting an explicit env override."""
    global _cached
    if _cached is not None and not force_refresh:
        return _cached

    override = (config.DEVICE_ENV_OVERRIDE or "").strip().lower()
    cuda_available = bool(torch.cuda.is_available())
    count = torch.cuda.device_count() if cuda_available else 0

    if override == "cpu":
        info = DeviceInfo(
            device=torch.device("cpu"),
            kind="cpu",
            name=_cpu_name(),
            cuda_available=cuda_available,
            cuda_device_count=count,
            torch_cuda_version=torch.version.cuda,
            reason="Forced CPU via CCTV_VISION_DEVICE=cpu",
        )
    elif cuda_available:
        idx = 0
        if override and override.startswith("cuda:"):
            try:
                idx = int(override.split(":", 1)[1])
                idx = max(0, min(idx, count - 1))
            except Exception:
                idx = 0
        info = DeviceInfo(
            device=torch.device(f"cuda:{idx}"),
            kind="cuda",
            name=torch.cuda.get_device_name(idx),
            cuda_available=True,
            cuda_device_count=count,
            torch_cuda_version=torch.version.cuda,
            reason="CUDA available — GPU selected automatically",
        )
    else:
        info = DeviceInfo(
            device=torch.device("cpu"),
            kind="cpu",
            name=_cpu_name(),
            cuda_available=False,
            cuda_device_count=0,
            torch_cuda_version=torch.version.cuda,
            reason=(
                "No CUDA device visible to PyTorch — running on CPU"
                if torch.version.cuda
                else "PyTorch build without CUDA — running on CPU"
            ),
        )

    _cached = info
    return info


def set_torch_threads() -> int:
    """Cap intra-op threads so the Streamlit thread stays responsive."""
    try:
        n = max(1, min(4, os.cpu_count() or 1))
        torch.set_num_threads(n)
        return n
    except Exception:
        return 1


def describe_environment() -> dict:
    """Facts about the runtime, used by System Diagnostics."""
    info = get_device_info()
    return {
        "python": _py_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": info.cuda_available,
        "cuda_device_count": info.cuda_device_count,
        "device_selected": str(info.device),
        # Sanitised: a CPU name string ("Intel64 Family 6 Model 142…") is
        # machine-identifying, so only the logical label is published here.
        "device_name": info.name if str(info.device).startswith("cuda")
        else f"{os.cpu_count() or 0} logical core(s)",
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
    }


def _py_version() -> str:
    import platform
    return platform.python_version()

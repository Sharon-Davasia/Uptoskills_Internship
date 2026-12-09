"""Read models/registry.json for the UI. Registry is produced by real verification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core import config


def load_registry(refresh: bool = False) -> dict[str, Any]:
    if not config.REGISTRY_PATH.exists():
        return {
            "models": [],
            "verified_checkpoint_count": 0,
            "total_candidate_checkpoints": 2,
            "generated_at": None,
            "missing": True,
        }
    try:
        with open(config.REGISTRY_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["missing"] = False
        return data
    except Exception as exc:
        return {
            "models": [],
            "verified_checkpoint_count": 0,
            "total_candidate_checkpoints": 2,
            "generated_at": None,
            "missing": True,
            "error": str(exc),
        }


def get_model(model_id: str, registry: dict | None = None) -> dict | None:
    reg = registry or load_registry()
    for m in reg.get("models", []):
        if m.get("id") == model_id:
            return m
    return None


def model_path(model_id: str) -> Path | None:
    m = get_model(model_id)
    if not m:
        return None
    return config.REPO_ROOT / m["checkpoint_file"]

"""Checkpoint integrity, architecture matching and strict loading."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from core import config


def test_evidence_checkpoint_exists():
    p = Path(config.EVIDENCE_CHECKPOINT)
    assert p.exists(), f"missing {p}"
    assert p.stat().st_size > 1_000_000, "checkpoint suspiciously small"


def test_zone_checkpoint_exists():
    p = Path(config.ZONE_CHECKPOINT)
    assert p.exists(), f"missing {p}"
    assert p.stat().st_size > 1_000_000, "checkpoint suspiciously small"


def test_checkpoints_are_not_git_lfs_pointers():
    """LFS pointers are tiny text files, not 19 MB / 50 MB archives."""
    for p in (config.EVIDENCE_CHECKPOINT, config.ZONE_CHECKPOINT):
        head = Path(p).read_bytes()[:64]
        assert b"git-lfs" not in head, f"{p} looks like an LFS pointer"


def test_evidence_sha256_matches_registry():
    from core.model_registry import load_registry

    reg = load_registry()
    model = next((m for m in reg.get("models", []) if m["id"] == "evidence_capture_v8"), None)
    if model is None:
        pytest.skip("registry not built")
    from inference.evidence_capture.loader import sha256_file

    assert sha256_file(Path(config.EVIDENCE_CHECKPOINT)) == model["checkpoint_sha256"]


def test_zone_sha256_matches_registry():
    from core.model_registry import load_registry

    reg = load_registry()
    model = next((m for m in reg.get("models", []) if m["id"] == "zone_violation_yolo"), None)
    if model is None:
        pytest.skip("registry not built")
    from inference.evidence_capture.loader import sha256_file

    assert sha256_file(Path(config.ZONE_CHECKPOINT)) == model["checkpoint_sha256"]


def test_evidence_metadata_keys():
    blob = torch.load(config.EVIDENCE_CHECKPOINT, map_location="cpu", weights_only=False)
    assert isinstance(blob, dict)
    for key in ("epoch", "model_state_dict", "val_acc", "version"):
        assert key in blob, f"missing {key}"
    assert blob["version"] == "v8"


def test_evidence_strict_load(evidence_model):
    _, report = evidence_model
    assert report.strict_load_ok, report.errors
    assert report.missing_keys == []
    assert report.unexpected_keys == []


def test_evidence_forward_pass(evidence_model):
    model, report = evidence_model
    assert report.forward_ok, report.errors
    assert report.output_shape == [2, 2]
    with torch.inference_mode():
        out = model(torch.zeros(2, 3, 224, 224), torch.tensor([0, 1]))
    assert out.shape == (2, 2)
    assert torch.isfinite(out).all()


def test_evidence_architecture_dimensions(evidence_model):
    model, _ = evidence_model
    assert model.feat_dim == 1280
    assert isinstance(model.cls, torch.nn.Sequential)
    linears = [m for m in model.cls if isinstance(m, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in linears] == [(1280, 384), (384, 128), (128, 2)]
    dom_linears = [m for m in model.dom_cls if isinstance(m, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in dom_linears] == [(1280, 256), (256, 3)]
    assert model.dom_scale.weight.shape == (3, 1280)


def test_zone_class_mapping(zone_model):
    model, report = zone_model
    d = report.to_dict()
    assert d["num_classes"] == 1
    assert d["class_names"] == {0: "person"}
    assert d["person_class_is_zero"], "classes=[0] filter would be wrong"
    assert d["task"] == "detect"


def test_zone_forward_pass(zone_model):
    import numpy as np

    model, report = zone_model
    assert report.to_dict()["forward_ok"], report.errors
    out = model.predict(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False, imgsz=640)
    assert len(out) == 1
    assert out[0].boxes is not None


def test_registry_is_consistent():
    from core.model_registry import load_registry

    reg = load_registry()
    assert not reg.get("missing"), "models/registry.json not generated"
    assert reg["verified_checkpoint_count"] == 2
    assert len(reg["models"]) == 2
    for m in reg["models"]:
        assert m["verified"] is True
        assert m["forward_pass_ok"] is True
        assert len(m["checkpoint_sha256"]) == 64
        assert m["checkpoint_size_bytes"] > 1_000_000

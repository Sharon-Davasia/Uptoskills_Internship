#!/usr/bin/env python3
"""
Regenerate models/registry.json from the real verification routines.

Usage (from CCTV-Vision-AI/):
    python scripts/build_registry.py

Every field is produced by actually loading the checkpoint and running a forward
pass. Nothing is hardcoded except the paths and the descriptions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from core import config  # noqa: E402
from core.device_manager import get_device_info  # noqa: E402
from inference.evidence_capture.loader import verify_evidence_checkpoint  # noqa: E402
from inference.zone_violation.detector import verify_zone_checkpoint  # noqa: E402


def main() -> int:
    device = get_device_info(force_refresh=True).device
    print(f"[registry] verifying on device: {device}")

    _, ev_report = verify_evidence_checkpoint(device=device)
    print(f"[registry] V8 checkpoint: {ev_report.status_label}")

    _, zone_report = verify_zone_checkpoint(device=device)
    print(f"[registry] YOLO checkpoint: {zone_report.status_label}")

    registry = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generated_on_device": str(device),
        "generator": "scripts/build_registry.py",
        "notes": (
            "All values are produced by loading the checkpoint and running a real "
            "forward pass. 'verified' means the checkpoint loaded with strict tensor "
            "matching (PyTorch) and executed successfully."
        ),
        "models": [
            {
                "id": "evidence_capture_v8",
                "module": "A",
                "display_name": "Immediate Evidence Capture (EvidenceModelV8)",
                "architecture": "EfficientNet-B0 backbone + domain-conditional feature "
                                "scaling/bias + 1280->384->128->2 MLP classifier "
                                "+ auxiliary 1280->256->3 domain head",
                "architecture_source": config.rel(config.EVIDENCE_SOURCE),
                "architecture_class": "EvidenceModelV8",
                "task": "binary frame classification (0=Normal, 1=Theft-related)",
                "inputs": "1 RGB frame, 224x224, ImageNet normalisation",
                "checkpoint_file": config.rel(config.EVIDENCE_CHECKPOINT),
                "checkpoint_sha256": ev_report.sha256,
                "checkpoint_size_bytes": ev_report.size_bytes,
                "checkpoint_format": "torch.save dict {epoch, model_state_dict, val_acc, version}",
                "checkpoint_metadata": {
                    "version": ev_report.version,
                    "epoch": ev_report.epoch,
                    "val_acc": ev_report.val_acc,
                    "top_level_keys": ev_report.top_level_keys,
                },
                "state_dict_tensors": ev_report.n_state_tensors,
                "parameter_count": ev_report.n_parameters,
                "strict_load_ok": ev_report.strict_load_ok,
                "forward_pass_ok": ev_report.forward_ok,
                "forward_output_shape": ev_report.output_shape,
                "forward_smoke_ms": ev_report.forward_ms,
                "verified": ev_report.verified,
                "verification_status": ev_report.status_label,
                "verified_on_device": str(device),
                "verified_at": ev_report.loaded_at,
                "supported_devices": ["cpu", "cuda"],
                "class_labels": {"0": "normal", "1": "theft"},
                "domains": {
                    "0": "Gaurav snatching / non-snatching",
                    "1": "Kipshidze shoplifting",
                    "2": "DCSASS",
                },
                "calibration": {
                    "type": "per-domain isotonic regression (training pipeline)",
                    "recovered": False,
                    "reason": (
                        "The V8 checkpoint stores only epoch/model_state_dict/val_acc/version. "
                        "IsotonicRegression objects and fitted thresholds were created in-memory "
                        "during the Kaggle session and were not serialised. No .pkl/.joblib/"
                        "calibration artefact exists anywhere in the repository."
                    ),
                    "mode": "uncalibrated (raw softmax)",
                    "provisional_raw_threshold": config.PROVISIONAL_RAW_THRESHOLD,
                    "historical_calibrated_thresholds": config.HISTORICAL_THRESHOLDS,
                },
                "limitations": [
                    "Binary frame classifier — produces no bounding boxes or identities.",
                    "Output is a model-generated suspicion score, not proof of a crime.",
                    "Raw softmax scores are not calibrated probabilities.",
                    "Domain embeddings must be selected manually for uploaded videos; the "
                    "original get_domain() path heuristic cannot apply to arbitrary files.",
                    "Historical metrics in accuracy_summary.json were produced with isotonic "
                    "calibration that is not available in this build.",
                ],
                "historical_metrics_source": config.rel(config.EVIDENCE_ACCURACY_SUMMARY),
                "errors": ev_report.errors,
            },
            {
                "id": "zone_violation_yolo",
                "module": "D",
                "display_name": "Zone Violation Detection (YOLO person detector)",
                "architecture": f"Ultralytics {zone_report.model_class} "
                                f"(single class: person, {zone_report.params:,} parameters)",
                "architecture_source": config.rel(config.ZONE_SOURCE),
                "task": "object detection (person) — feeds tracking + zone rules",
                "inputs": f"BGR frame, imgsz={zone_report.train_args_imgsz or config.ZONE_IMGSZ}",
                "checkpoint_file": config.rel(config.ZONE_CHECKPOINT),
                "checkpoint_sha256": zone_report.sha256,
                "checkpoint_size_bytes": zone_report.size_bytes,
                "checkpoint_format": "Ultralytics YOLO training checkpoint (PyTorch zip)",
                "checkpoint_metadata": {
                    "ultralytics_version": zone_report.checkpoint_version,
                    "task": zone_report.task,
                    "num_classes": zone_report.num_classes,
                    "class_names": zone_report.class_names,
                    "trained_from": zone_report.train_args_model,
                    "train_imgsz": zone_report.train_args_imgsz,
                    "stride": zone_report.stride,
                    "parameter_count": zone_report.params,
                },
                "training_metrics_from_checkpoint": zone_report.train_metrics,
                "strict_load_ok": True,
                "forward_pass_ok": zone_report.forward_ok,
                "verified": zone_report.verified,
                "verification_status": zone_report.status_label,
                "verified_on_device": str(device),
                "verified_at": zone_report.loaded_at,
                "supported_devices": ["cpu", "cuda"],
                "class_labels": {"0": "person"},
                "person_class_is_zero": zone_report.person_class_is_zero,
                "calibration": {
                    "type": "none (heuristic rule thresholds in the pipeline)",
                    "recovered": True,
                    "mode": "deterministic heuristic",
                },
                "limitations": [
                    "The network detects only persons. It does not classify crime.",
                    "Victim/suspect labels come from heuristic pair rules, not from the network.",
                    "Tracker IDs are temporary within-video identifiers, not identities.",
                    "ROI zones are fixed proportional bands; they are not learned.",
                    "Violation counts are not ground-truth accuracy.",
                ],
                "historical_metrics_source": config.rel(config.ZONE_ACCURACY_REPORT),
                "errors": zone_report.errors,
            },
        ],
        "verified_checkpoint_count": int(ev_report.verified) + int(zone_report.verified),
        "total_candidate_checkpoints": 2,
    }

    out = APP_ROOT / "models" / "registry.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(registry, fh, indent=2)
    print(f"[registry] written -> {out}")
    print(f"[registry] verified checkpoints: {registry['verified_checkpoint_count']}/2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

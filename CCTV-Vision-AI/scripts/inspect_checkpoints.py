#!/usr/bin/env python3
"""
Inspect both checkpoints without starting the UI.

Prints file identity, metadata, state-dict summary, strict-load result and a real
forward-pass timing. Useful for an examiner who wants to see the verification happen.

    python scripts/inspect_checkpoints.py
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from core import config  # noqa: E402


def hr(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def describe_container(path: Path) -> None:
    if not path.exists():
        print(f"  MISSING: {path}")
        return
    print(f"  size      : {path.stat().st_size:,} bytes "
          f"({path.stat().st_size / 1e6:.2f} MB)")
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        pickles = [n for n in names if n.endswith("data.pkl")]
        print(f"  container : torch zip archive, {len(names)} members")
        print(f"  pickle    : {pickles[0] if pickles else 'not found'}")
    except Exception:
        print("  container : NOT a zip archive — possibly an LFS pointer or corrupt")


def inspect_evidence() -> bool:
    hr("CHECKPOINT 1 — Module A (EvidenceModelV8)")
    path = Path(config.EVIDENCE_CHECKPOINT)
    describe_container(path)
    if not path.exists():
        return False

    from inference.evidence_capture.loader import verify_evidence_checkpoint

    model, report = verify_evidence_checkpoint()
    print(f"  sha256    : {report.sha256}")
    print(f"  keys      : {report.top_level_keys}")
    print(f"  version   : {report.version}   epoch: {report.epoch}   val_acc: {report.val_acc}")
    print(f"  tensors   : {report.n_state_tensors}")
    print(f"  params    : {report.n_parameters:,}")
    print(f"  strict    : {'PASS' if report.strict_load_ok else 'FAIL'}")
    if report.missing_keys:
        print(f"    missing    : {report.missing_keys[:8]}")
    if report.unexpected_keys:
        print(f"    unexpected : {report.unexpected_keys[:8]}")
    print(f"  forward   : {'PASS' if report.forward_ok else 'FAIL'}"
          f"  shape={report.output_shape}  {report.forward_ms:.1f} ms")
    for err in report.errors:
        print(f"  ERROR     : {err}")
    print(f"  VERDICT   : {report.status_label}")
    return report.verified


def inspect_zone() -> bool:
    hr("CHECKPOINT 2 — Module D (YOLO person detector)")
    path = Path(config.ZONE_CHECKPOINT)
    describe_container(path)
    if not path.exists():
        return False

    from inference.zone_violation.detector import verify_zone_checkpoint

    model, report = verify_zone_checkpoint()
    d = report.to_dict()
    print(f"  sha256    : {d['sha256']}")
    print(f"  task      : {d['task']}")
    print(f"  class     : {d['model_class']}")
    print(f"  classes   : nc={d['num_classes']}  names={d['class_names']}")
    print(f"  params    : {d['params']:,}")
    print(f"  stride    : {d['stride']}")
    print(f"  base      : {d['train_args_model']}   imgsz={d['train_args_imgsz']}")
    print(f"  version   : {d['checkpoint_version']}")
    print(f"  class 0 is person : {d['person_class_is_zero']}")
    print(f"  forward   : {'PASS' if d['forward_ok'] else 'FAIL'}")
    for err in d.get("errors", []):
        print(f"  ERROR     : {err}")
    print(f"  VERDICT   : {d['status_label']}")
    return bool(d["verified"])


def calibration_report() -> None:
    hr("CALIBRATION ARTIFACT SEARCH")
    from inference.evidence_capture.calibration import (
        get_calibration_status,
        search_calibration_artifacts,
    )

    hits = search_calibration_artifacts()
    status = get_calibration_status()
    print("  searched   : *isotonic* *calib* *calibrat* *threshold* *.pkl *.joblib")
    print(f"  found      : {hits if hits else 'none'}")
    print(f"  mode       : {status.mode}")
    print(f"  threshold  : {status.provisional_threshold:.2f} (provisional raw)")
    print(f"  historical : {status.historical_thresholds} (context only, not applied)")


def main() -> int:
    print("\nCCTV Vision AI — checkpoint inspection")
    print(f"repository root : {config.REPO_ROOT}")
    print(f"python          : {sys.version.split()[0]}")

    a = inspect_evidence()
    b = inspect_zone()
    calibration_report()

    hr("SUMMARY")
    print(f"  Module A verified : {a}")
    print(f"  Module D verified : {b}")
    print(f"  Total             : {int(a) + int(b)} / 2")
    print()
    return 0 if (a and b) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Preprocessing parity with the original V8 source."""
from __future__ import annotations

import numpy as np
import torch

from core import config
from inference.evidence_capture.preprocessing import (
    base_transform,
    bgr_to_pil,
    center_crop_transform,
    describe_preprocessing,
    preprocess_batch,
    tta_variants,
)


def test_imagenet_constants_match_source():
    assert config.IMAGENET_MEAN == [0.485, 0.456, 0.406]
    assert config.IMAGENET_STD == [0.229, 0.224, 0.225]
    assert config.EVIDENCE_IMG_SIZE == 224


def test_bgr_to_pil_converts_channel_order():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[..., 0] = 255  # pure blue in BGR
    pil = bgr_to_pil(frame)
    arr = np.array(pil)
    assert arr[0, 0, 2] == 255, "blue channel should land in RGB index 2"
    assert arr[0, 0, 0] == 0


def test_base_transform_shape_and_normalisation():
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    t = base_transform()(bgr_to_pil(frame))
    assert t.shape == (3, 224, 224)
    assert t.dtype == torch.float32
    # value 128/255 ~= 0.502, minus mean then divided by std
    expected = (128 / 255 - config.IMAGENET_MEAN[0]) / config.IMAGENET_STD[0]
    assert abs(float(t[0].mean()) - expected) < 0.05


def test_center_crop_transform_output_size():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    t = center_crop_transform()(bgr_to_pil(frame))
    assert t.shape == (3, 224, 224)


def test_tta_returns_three_variants():
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    variants = tta_variants(frame, torch.device("cpu"))
    assert len(variants) == 3
    for v in variants:
        assert v.shape == (1, 3, 224, 224)


def test_tta_flip_variant_is_horizontally_flipped():
    """_tta[1] uses RandomHorizontalFlip(1.0) — deterministic, so it must be a mirror."""
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    frame[:, :100, 0] = 255  # blue block on the left in BGR
    base, flip, _ = tta_variants(frame, torch.device("cpu"))
    assert not torch.allclose(base, flip), "flip variant must differ from base"
    # BGR blue (index 0) becomes RGB channel 2 after bgr_to_pil.
    # base has the blue block on the left, so flipped must have it on the right.
    assert base[0, 2, :, :112].mean() > base[0, 2, :, 112:].mean()
    assert flip[0, 2, :, 112:].mean() > flip[0, 2, :, :112].mean()


def test_tta_is_deterministic():
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    a = tta_variants(frame, torch.device("cpu"))
    b = tta_variants(frame, torch.device("cpu"))
    for x, y in zip(a, b):
        assert torch.equal(x, y), "TTA must be deterministic at inference time"


def test_preprocess_batch_stacks():
    frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
    batch = preprocess_batch(frames, torch.device("cpu"))
    assert batch.shape == (3, 3, 224, 224)


def test_describe_preprocessing_reports_source_values():
    d = describe_preprocessing()
    assert d["normalise_mean"] == config.IMAGENET_MEAN
    assert d["normalise_std"] == config.IMAGENET_STD
    assert len(d["tta"]) == 3

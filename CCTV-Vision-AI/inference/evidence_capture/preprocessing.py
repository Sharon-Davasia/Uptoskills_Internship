"""
Preprocessing for Module A, copied from the V8 source.

Training pipeline (`build_tfs`) is NOT used at inference — only the validation /
test-time transforms (`_tta`), which are:

    T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize(mean, std)])
    T.Compose([T.Resize((224,224)), T.RandomHorizontalFlip(1.0), ToTensor, Normalize])
    T.Compose([T.Resize((240,240)), T.CenterCrop(224), ToTensor, Normalize])

The original converts BGR (OpenCV) -> RGB -> PIL before applying these transforms.
`RandomHorizontalFlip(1.0)` is deterministic (always flips) and is re-implemented as
a numpy flip so the pipeline has no RNG dependence at inference time.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from core import config

MN = config.IMAGENET_MEAN
SD = config.IMAGENET_STD
IMG_SIZE = config.EVIDENCE_IMG_SIZE


def base_transform() -> T.Compose:
    """`_tta[0]` — the transform used frame-by-frame during evidence capture."""
    return T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MN, SD)])


def center_crop_transform() -> T.Compose:
    """`_tta[2]` — resize to 240 then centre-crop 224."""
    return T.Compose([
        T.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(MN, SD),
    ])


def bgr_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    """Original: Image.fromarray(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))."""
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def preprocess_batch(frames_bgr: list[np.ndarray], device: torch.device) -> torch.Tensor:
    tf = base_transform()
    tensors = [tf(bgr_to_pil(f)) for f in frames_bgr]
    return torch.stack(tensors).to(device)


def tta_variants(frame_bgr: np.ndarray, device: torch.device) -> list[torch.Tensor]:
    """The three TTA inputs for a single frame, as 1x3x224x224 batches."""
    pil = bgr_to_pil(frame_bgr)
    base = base_transform()
    crop = center_crop_transform()

    t0 = base(pil)
    flipped_pil = pil.transpose(Image.FLIP_LEFT_RIGHT)
    t1 = base(flipped_pil)
    t2 = crop(pil)
    return [t.unsqueeze(0).to(device) for t in (t0, t1, t2)]


def describe_preprocessing() -> dict:
    return {
        "decode": "OpenCV VideoCapture (BGR)",
        "colour": "BGR -> RGB",
        "pil": "PIL.Image.fromarray",
        "resize": f"{IMG_SIZE}x{IMG_SIZE}",
        "normalise_mean": MN,
        "normalise_std": SD,
        "tta": [
            "resize 224 + ImageNet normalise",
            "resize 224 + horizontal flip + normalise",
            "resize 240 + centre-crop 224 + normalise",
        ],
        "evidence_capture_transform": "resize 224 + normalise only (no flip / crop)",
    }

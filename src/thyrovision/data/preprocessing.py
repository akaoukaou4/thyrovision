"""Shared deterministic preprocessing for validation, test and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

TARGET_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(source: str | Path | Image.Image) -> Image.Image:
    """Decode an image consistently: grayscale becomes 3 channels, RGB is kept."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img.load()
    if img.mode in ("L", "1", "I", "I;16", "F", "LA"):
        if img.mode == "LA":
            img = img.getchannel("L")
        elif img.mode in ("I", "I;16", "F"):
            arr = np.asarray(img, dtype=np.float64)
            top = arr.max()
            arr = arr / top * 255.0 if top > 0 else arr
            img = Image.fromarray(arr.astype(np.uint8), mode="L")
        else:
            img = img.convert("L")
        return Image.merge("RGB", (img, img, img))  # channel replication
    return img.convert("RGB")  # keeps genuine RGB; drops alpha/palette


def fit_and_pad(img: Image.Image, size: int = TARGET_SIZE) -> Image.Image:
    """Keep aspect ratio, fit within size x size, center-pad with black."""
    w, h = img.size
    scale = min(size / w, size / h)
    new_w = max(1, min(size, round(w * scale)))
    new_h = max(1, min(size, round(h * scale)))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def preprocess(source: str | Path | Image.Image) -> torch.Tensor:
    """Return a normalized float32 tensor of shape [3, 224, 224]."""
    img = fit_and_pad(load_image(source))
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return ((tensor - mean) / std).to(torch.float32)

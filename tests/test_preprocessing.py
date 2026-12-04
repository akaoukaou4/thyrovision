import numpy as np
import pytest
import torch
from PIL import Image

from thyrovision.data.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    fit_and_pad,
    preprocess,
)


def _gray(w, h, value=128):
    return Image.fromarray(np.full((h, w), value, dtype=np.uint8), mode="L")


def test_shape_and_dtype():
    out = preprocess(_gray(300, 100))
    assert out.shape == (3, 224, 224)
    assert out.dtype == torch.float32


def test_grayscale_is_replicated():
    out = preprocess(_gray(224, 224, 200))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    raw = out * std + mean
    assert torch.allclose(raw[0], raw[1], atol=1e-5)
    assert torch.allclose(raw[1], raw[2], atol=1e-5)


def test_genuine_rgb_is_kept():
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[..., 0] = 255
    out = preprocess(Image.fromarray(arr, mode="RGB"))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    raw = out * std + mean
    assert raw[0].mean() > 0.99
    assert raw[1].mean() < 0.01


def test_aspect_ratio_and_black_padding():
    padded = fit_and_pad(_gray(400, 100, 255).convert("RGB"))
    arr = np.asarray(padded)
    assert arr.shape == (224, 224, 3)
    assert arr[0, :, :].max() == 0
    assert arr[-1, :, :].max() == 0
    assert arr[112, 112, 0] == 255
    rows = np.where(arr[:, 112, 0] > 0)[0]
    assert abs((rows.max() - rows.min() + 1) - 56) <= 1


def test_padding_is_normalized_black():
    out = preprocess(_gray(400, 100, 255))
    expected = torch.tensor([(0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
    assert torch.allclose(out[:, 0, 0], expected, atol=1e-5)


def test_deterministic():
    img = _gray(321, 123, 90)
    assert torch.equal(preprocess(img), preprocess(img))


def test_accepts_png_path(tmp_path):
    p = tmp_path / "a.png"
    _gray(150, 200).save(p)
    assert preprocess(p).shape == (3, 224, 224)


def test_rgba_is_converted_to_rgb():
    img = Image.new("RGBA", (50, 50), (10, 20, 30, 255))
    assert preprocess(img).shape == (3, 224, 224)


def test_small_image_is_scaled_up_to_fit():
    arr = np.asarray(fit_and_pad(_gray(50, 50, 255).convert("RGB")))
    assert arr[112, 112, 0] == 255
    assert arr[2, 2, 0] == 255


def test_invalid_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess(tmp_path / "missing.png")

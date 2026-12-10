"""Inference tests: synthetic images and random weights only."""

import numpy as np
import pytest
import torch
from PIL import Image

from thyrovision.inference import load_model, predict_malignant


def _image(mode: str) -> Image.Image:
    rng = np.random.default_rng(42)
    shape = (60, 80) if mode == "L" else (60, 80, 3)
    return Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8), mode=mode)


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_predict_is_a_probability(mode):
    torch.manual_seed(42)
    model = load_model("efficientnet_b0")
    assert 0.0 <= predict_malignant(model, _image(mode)) <= 1.0


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(42)
    model = load_model("efficientnet_b0")
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict()}, path)
    loaded = load_model("efficientnet_b0", path)
    image = _image("L")
    assert predict_malignant(loaded, image) == predict_malignant(model, image)


def test_unknown_model_name_fails():
    with pytest.raises(ValueError):
        load_model("not_a_model")


def test_temperature_one_changes_nothing():
    torch.manual_seed(42)
    model = load_model("efficientnet_b0")
    image = _image("RGB")
    plain = predict_malignant(model, image)
    assert predict_malignant(model, image, temperature=1.0) == pytest.approx(
        plain, abs=1e-5
    )


def test_temperature_above_one_moves_toward_one_half():
    torch.manual_seed(42)
    model = load_model("efficientnet_b0")
    image = _image("RGB")
    plain = predict_malignant(model, image)
    softened = predict_malignant(model, image, temperature=2.0)
    assert abs(softened - 0.5) <= abs(plain - 0.5)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_bad_temperature_fails(bad):
    model = load_model("efficientnet_b0")
    with pytest.raises(ValueError):
        predict_malignant(model, _image("L"), temperature=bad)

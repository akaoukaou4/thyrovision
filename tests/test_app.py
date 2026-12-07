"""App tests: synthetic images and random weights only. No server is started."""

import numpy as np
import pytest
import torch
from PIL import Image

from thyrovision.app import NOTICE, build_app, load_model, predict_malignant


def _image(mode: str) -> Image.Image:
    rng = np.random.default_rng(42)
    shape = (60, 80) if mode == "L" else (60, 80, 3)
    return Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8), mode=mode)


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_predict_is_a_probability(mode):
    torch.manual_seed(42)
    model = load_model("efficientnet_b0")
    p = predict_malignant(model, _image(mode))
    assert 0.0 <= p <= 1.0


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


def test_app_builds_without_starting_a_server():
    model = load_model("efficientnet_b0")
    app = build_app(model, checkpoint_loaded=False)
    assert hasattr(app, "launch")
    assert "not a diagnostic tool" in NOTICE

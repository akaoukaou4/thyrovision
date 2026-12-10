"""Shared inference path: load a model, predict one image's malignant probability."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn

from thyrovision.data.preprocessing import preprocess
from thyrovision.models import build_model
from thyrovision.postprocess import apply_temperature
from thyrovision.training import load_checkpoint


def load_model(name: str, checkpoint: str | Path | None = None) -> nn.Module:
    """Build the model (never downloads weights) and load our own checkpoint if given."""
    model = build_model(name, pretrained=False)
    if checkpoint is not None:
        model.load_state_dict(load_checkpoint(checkpoint)["model"])
    model.eval()
    return model


@torch.inference_mode()
def predict_malignant(
    model: nn.Module, image: Image.Image, temperature: float | None = None
) -> float:
    """Probability of the malignant class for one image.

    temperature None means uncalibrated. Otherwise the logit is divided by the
    temperature (fitted on validation only) with postprocess.apply_temperature.
    """
    batch = preprocess(image).unsqueeze(0)
    probability = float(torch.sigmoid(model(batch)).item())
    if temperature is None:
        return probability
    return float(apply_temperature([probability], temperature)[0])

"""Gradio app skeleton: upload one ultrasound image, show a model probability.

Educational prototype, not a diagnostic tool. The model comes from an optional
checkpoint (environment variable); without one it has random weights.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from thyrovision.data.preprocessing import preprocess
from thyrovision.models import build_model
from thyrovision.training import load_checkpoint

NOTICE = (
    "Educational prototype, not a diagnostic tool. "
    "Do not use it for any medical decision. "
    "The probability is not calibrated."
)
RANDOM_NOTICE = (
    "No checkpoint is loaded: the model has RANDOM weights, so the output is "
    "meaningless. It only shows that the app works."
)


def load_model(name: str, checkpoint: str | Path | None = None) -> nn.Module:
    """Build the model (never downloads weights) and load our own checkpoint if given."""
    model = build_model(name, pretrained=False)
    if checkpoint is not None:
        model.load_state_dict(load_checkpoint(checkpoint)["model"])
    model.eval()
    return model


@torch.inference_mode()
def predict_malignant(model: nn.Module, image: Image.Image) -> float:
    """Probability of the malignant class for one image (uncalibrated)."""
    batch = preprocess(image).unsqueeze(0)
    return float(torch.sigmoid(model(batch)).item())


def build_app(model: nn.Module, checkpoint_loaded: bool):
    """Build the Gradio interface. Does not start a server."""
    import gradio as gr

    def classify(image: Image.Image | None) -> dict[str, float]:
        if image is None:
            raise gr.Error("Upload one image first.")
        p = predict_malignant(model, image)
        return {"malignant": p, "benign": 1.0 - p}

    description = NOTICE if checkpoint_loaded else f"{NOTICE}\n\n{RANDOM_NOTICE}"
    return gr.Interface(
        fn=classify,
        inputs=gr.Image(type="pil", label="Thyroid ultrasound image"),
        outputs=gr.Label(num_top_classes=2, label="Model output"),
        title="ThyroVision AI",
        description=description,
        flagging_mode="never",
        analytics_enabled=False,
    )


def main() -> None:
    name = os.environ.get("THYROVISION_MODEL", "resnet50")
    checkpoint = os.environ.get("THYROVISION_CHECKPOINT") or None
    model = load_model(name, checkpoint)
    app = build_app(model, checkpoint_loaded=checkpoint is not None)
    app.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()

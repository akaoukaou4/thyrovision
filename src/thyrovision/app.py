"""Gradio app: upload one ultrasound image, show a model probability.

Educational prototype, not a diagnostic tool. The model comes from an optional
checkpoint (environment variable); without one it has random weights.
"""

from __future__ import annotations

import math
import os

from PIL import Image
from torch import nn

from thyrovision.inference import load_model, predict_malignant

NOTICE = (
    "Educational prototype, not a diagnostic tool. "
    "Do not use it for any medical decision."
)
UNCALIBRATED_NOTICE = "The probability is not calibrated."
RANDOM_NOTICE = (
    "No checkpoint is loaded: the model has RANDOM weights, so the output is "
    "meaningless. It only shows that the app works."
)


def parse_temperature(text: str | None) -> float | None:
    """Read THYROVISION_TEMPERATURE: empty means none, otherwise a positive number."""
    if text is None or not text.strip():
        return None
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise ValueError("temperature must be a positive number")
    return value


def build_description(checkpoint_loaded: bool, temperature: float | None) -> str:
    parts = [NOTICE]
    if not checkpoint_loaded:
        parts.append(RANDOM_NOTICE)
    if temperature is None:
        parts.append(UNCALIBRATED_NOTICE)
    else:
        parts.append(
            f"Temperature scaling (T = {temperature:g}) fitted on the validation "
            "split was applied. Calibration on other data is not guaranteed."
        )
    return "\n\n".join(parts)


def build_app(
    model: nn.Module, checkpoint_loaded: bool, temperature: float | None = None
):
    """Build the Gradio interface. Does not start a server."""
    import gradio as gr

    def classify(image: Image.Image | None) -> dict[str, float]:
        if image is None:
            raise gr.Error("Upload one image first.")
        p = predict_malignant(model, image, temperature)
        return {"malignant": p, "benign": 1.0 - p}

    return gr.Interface(
        fn=classify,
        inputs=gr.Image(type="pil", label="Thyroid ultrasound image"),
        outputs=gr.Label(num_top_classes=2, label="Model output"),
        title="ThyroVision AI",
        description=build_description(checkpoint_loaded, temperature),
        flagging_mode="never",
        analytics_enabled=False,
    )


def main() -> None:
    name = os.environ.get("THYROVISION_MODEL", "resnet50")
    checkpoint = os.environ.get("THYROVISION_CHECKPOINT") or None
    try:
        temperature = parse_temperature(os.environ.get("THYROVISION_TEMPERATURE"))
    except ValueError as error:
        raise SystemExit(f"THYROVISION_TEMPERATURE: {error}") from error
    if temperature is not None and checkpoint is None:
        raise SystemExit("THYROVISION_TEMPERATURE needs THYROVISION_CHECKPOINT")
    model = load_model(name, checkpoint)
    app = build_app(model, checkpoint is not None, temperature)
    app.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()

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


def parse_threshold(text: str | None) -> float | None:
    """Read THYROVISION_THRESHOLD: empty means none, otherwise a number in (0, 1)."""
    if text is None or not text.strip():
        return None
    value = float(text)
    if not (math.isfinite(value) and 0 < value < 1):
        raise ValueError("threshold must be a number between 0 and 1")
    return value


def check_settings(
    checkpoint: str | None, temperature: float | None, threshold: float | None
) -> None:
    """Refuse settings that would give a misleading page."""
    if temperature is not None and checkpoint is None:
        raise SystemExit("THYROVISION_TEMPERATURE needs THYROVISION_CHECKPOINT")
    if threshold is not None and checkpoint is None:
        raise SystemExit("THYROVISION_THRESHOLD needs THYROVISION_CHECKPOINT")
    if threshold is not None and temperature is None:
        raise SystemExit(
            "THYROVISION_THRESHOLD needs THYROVISION_TEMPERATURE "
            "(the threshold is on the calibrated scale)"
        )


def decide(p: float, threshold: float | None) -> str | None:
    """Decision at the threshold (malignant if p >= threshold), None without one."""
    if threshold is None:
        return None
    return "malignant" if p >= threshold else "benign"


CARD_STYLE = """
<style>
.tv-card{font-family:inherit;color:var(--body-text-color,#1f2937);padding:4px 2px}
.tv-head{font-size:2rem;font-weight:700;margin:0 0 14px;text-transform:capitalize}
.tv-row{display:flex;align-items:center;gap:12px;margin:10px 0}
.tv-name{width:5.5rem;font-family:monospace;font-size:1rem}
.tv-track{position:relative;flex:1;height:14px;border-radius:7px;
background:var(--border-color-primary,#e5e7eb)}
.tv-fill{height:100%;border-radius:7px}
.tv-mark{position:absolute;top:-5px;width:2px;height:24px;background:currentColor;
opacity:.8}
.tv-val{width:4.5rem;text-align:right;font-family:monospace;font-size:1rem}
.tv-legend{margin:16px 0 0;padding:0;list-style:none;font-size:.9rem;line-height:1.4}
.tv-legend li{display:flex;gap:10px;margin:6px 0;opacity:.85}
.tv-legend b{flex:0 0 8.5rem}
</style>
"""


def _bar(name: str, value: float, color: str, strong: bool, marker: float | None):
    mark = (
        f'<div class="tv-mark" style="left:{marker * 100:.2f}%"></div>'
        if marker is not None
        else ""
    )
    opacity = 1.0 if strong else 0.45
    return (
        f'<div class="tv-row"><div class="tv-name">{name}</div>'
        f'<div class="tv-track"><div class="tv-fill" style="width:{value * 100:.1f}%;'
        f'background:{color};opacity:{opacity}"></div>{mark}</div>'
        f'<div class="tv-val">{value * 100:.1f}%</div></div>'
    )


def _legend(p: float, threshold: float | None) -> str:
    """Short, one-line explanations of what the card shows."""
    items = [
        ("Probability", f"model estimate that the image is malignant ({p:.1%})."),
        ("Scale", "after temperature scaling."),
    ]
    if threshold is not None:
        gap = p - threshold
        side = "above" if gap >= 0 else "below"
        items += [
            ("Marker |", f"decision threshold {threshold:.3f}."),
            ("Rule", "right of the marker: malignant. Left of it: benign."),
            ("Distance", f"{abs(gap):.3f} {side} the threshold."),
            ("Weak decision", "if the distance is small, the result is uncertain."),
            ("Why not 50%", "threshold chosen on validation (Youden's J)."),
        ]
    else:
        items.append(("No threshold", "no decision is shown, only probabilities."))
    items += [
        ("One image", "the evaluation averaged all images of a patient."),
        ("Scope", "trained and tested on ThyroidXL only. Not a diagnosis."),
    ]
    rows = "".join(f"<li><b>{k}</b><span>{v}</span></li>" for k, v in items)
    return f'<ul class="tv-legend">{rows}</ul>'


def format_result(p: float, threshold: float | None) -> str:
    """HTML card shown on the page. A decision is shown only if a threshold is set."""
    decision = decide(p, threshold)
    strong = decision or ("malignant" if p >= 0.5 else "benign")
    head = f'<div class="tv-head">{decision}</div>' if decision else ""
    return (
        CARD_STYLE
        + '<div class="tv-card">'
        + head
        + _bar("malignant", p, "#f97316", strong == "malignant", threshold)
        + _bar("benign", 1 - p, "#f97316", strong == "benign", None)
        + _legend(p, threshold)
        + "</div>"
    )


def build_description(
    checkpoint_loaded: bool,
    temperature: float | None,
    threshold: float | None = None,
) -> str:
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
    if threshold is None:
        parts.append("No decision threshold is set: only probabilities are shown.")
    return "\n\n".join(parts)


def build_app(
    model: nn.Module,
    checkpoint_loaded: bool,
    temperature: float | None = None,
    threshold: float | None = None,
):
    """Build the Gradio interface. Does not start a server."""
    import gradio as gr

    def classify(image: Image.Image | None) -> str:
        if image is None:
            raise gr.Error("Upload one image first.")
        p = predict_malignant(model, image, temperature)
        return format_result(p, threshold)

    return gr.Interface(
        fn=classify,
        inputs=gr.Image(
            type="pil", label="Thyroid ultrasound image", height=338, width=600
        ),
        outputs=gr.HTML(label="Model output"),
        title="ThyroVision AI",
        description=build_description(checkpoint_loaded, temperature, threshold),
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
    try:
        threshold = parse_threshold(os.environ.get("THYROVISION_THRESHOLD"))
    except ValueError as error:
        raise SystemExit(f"THYROVISION_THRESHOLD: {error}") from error
    check_settings(checkpoint, temperature, threshold)
    model = load_model(name, checkpoint)
    app = build_app(model, checkpoint is not None, temperature, threshold)
    app.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()

"""Binary classifiers: ResNet50 and EfficientNet-B0 with a one-logit head."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)

DEEP_MODELS = ("resnet50", "efficientnet_b0")


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Build a model with a single-logit head (for BCEWithLogitsLoss).

    pretrained=False gives random weights and never downloads anything (tests, CI).
    """
    if name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model


def _head(model: nn.Module) -> nn.Module:
    if hasattr(model, "fc"):
        return model.fc
    if hasattr(model, "classifier"):
        return model.classifier[1]
    raise ValueError("Model has no known head")


def head_parameters(model: nn.Module) -> Iterator[torch.nn.Parameter]:
    return _head(model).parameters()


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the head. The head is always trainable."""
    for param in model.parameters():
        param.requires_grad = trainable
    for param in head_parameters(model):
        param.requires_grad = True

"""Training building blocks: epoch loop, validation AUROC, config overrides."""

from __future__ import annotations

import dataclasses
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from thyrovision.config import ExperimentConfig, validate
from thyrovision.postprocess import aggregate_by_patient

BATCH_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def apply_overrides(
    cfg: ExperimentConfig,
    num_workers: int | None = None,
    max_epochs: int | None = None,
) -> ExperimentConfig:
    """Return a validated copy of cfg with num_workers and/or max_epochs replaced."""
    changes: dict[str, int] = {}
    if num_workers is not None:
        changes["num_workers"] = num_workers
    if max_epochs is not None:
        changes["max_epochs"] = max_epochs
    new_cfg = dataclasses.replace(cfg, **changes)
    validate(new_cfg)
    return new_cfg


def set_train_mode(model: nn.Module, head_only: bool) -> None:
    """Train mode; during head-only training the backbone BatchNorm layers stay in eval."""
    model.train()
    if head_only:
        for module in model.modules():
            if isinstance(module, BATCH_NORM_TYPES):
                module.eval()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    head_only: bool,
) -> float:
    """One training epoch. Returns the mean loss per image."""
    set_train_mode(model, head_only)
    total, count = 0.0, 0
    for images, labels, _patient_ids, _image_ids in loader:
        optimizer.zero_grad()
        logits = model(images).squeeze(1)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * labels.shape[0]
        count += labels.shape[0]
    if count == 0:
        raise ValueError("Empty loader")
    return total / count


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-image patient ids, probabilities and labels (model in eval mode)."""
    model.eval()
    patient_ids: list[str] = []
    probs: list[float] = []
    labels: list[float] = []
    for images, batch_labels, batch_patients, _image_ids in loader:
        batch_probs = torch.sigmoid(model(images).squeeze(1))
        patient_ids.extend(batch_patients)
        probs.extend(batch_probs.tolist())
        labels.extend(batch_labels.tolist())
    return patient_ids, np.asarray(probs), np.asarray(labels)


def validation_auroc(
    patient_ids: list[str], probs: np.ndarray, labels: np.ndarray
) -> float:
    """Patient-level AUROC: mean probability per patient, labels in the order of the ids."""
    ids, mean_probs = aggregate_by_patient(patient_ids, probs)
    label_by_patient: dict[str, float] = {}
    for patient_id, label in zip(patient_ids, labels.tolist(), strict=True):
        if label_by_patient.setdefault(patient_id, label) != label:
            raise ValueError("A patient has images with different labels")
    patient_labels = np.array([label_by_patient[i] for i in ids])
    if len(set(patient_labels.tolist())) < 2:
        raise ValueError("AUROC needs both classes among validation patients")
    return float(roc_auc_score(patient_labels, mean_probs))

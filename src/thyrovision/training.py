"""Training building blocks: epoch loop, validation AUROC, config overrides."""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from thyrovision.config import ExperimentConfig, validate
from thyrovision.models import build_model, head_parameters, set_backbone_trainable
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
    device: str = "cpu",
) -> float:
    """One training epoch. Returns the mean loss per image."""
    set_train_mode(model, head_only)
    total, count = 0.0, 0
    for images, labels, _patient_ids, _image_ids in loader:
        images, labels = images.to(device), labels.to(device)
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
    model: nn.Module, loader: DataLoader, device: str = "cpu"
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-image patient ids, probabilities and labels (model in eval mode)."""
    model.eval()
    patient_ids: list[str] = []
    probs: list[float] = []
    labels: list[float] = []
    for images, batch_labels, batch_patients, _image_ids in loader:
        batch_probs = torch.sigmoid(model(images.to(device)).squeeze(1)).cpu()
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


def make_optimizer(
    model: nn.Module, cfg: ExperimentConfig, stage: str
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW and a constant-lr scheduler for stage "head" or "finetune"."""
    if stage == "head":
        set_backbone_trainable(model, False)
        params = list(head_parameters(model))
        lr = cfg.lr_head
    elif stage == "finetune":
        set_backbone_trainable(model, True)
        params = list(model.parameters())
        lr = cfg.lr_finetune
    else:
        raise ValueError(f"Unknown stage: {stage}")
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    return optimizer, scheduler


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    cuda = state.get("cuda")  # absent in older checkpoints
    if (
        cuda is not None
        and torch.cuda.is_available()
        and len(cuda) == torch.cuda.device_count()
    ):
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state: dict,
) -> None:
    """Save model, optimizer, scheduler, RNG state and epoch. Never overwrites."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": _rng_state(),
            "epoch": state["epoch"],
            "state": state,
        },
        path,
    )


def load_checkpoint(path: str | Path) -> dict:
    """Load one of our own checkpoints (trusted local file, not downloaded)."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    out_dir: str | Path,
    head_epochs: int | None = None,
    resume_from: str | Path | None = None,
    device: str = "cpu",
) -> list[dict]:
    """Head-only stage, then fine-tuning; early stopping on validation AUROC.

    head_epochs comes from the config unless passed explicitly (the argument wins).
    Stage 1 ends after head_epochs or when patience runs out; stage 2 ends at
    max_epochs or when patience runs out. Every epoch writes a new checkpoint
    epoch_NNN.pt, and every improvement also writes best_epoch_NNN.pt.
    """
    if cfg.max_epochs is None:
        raise ValueError("max_epochs must be set (override it or use the S2 caps)")
    if head_epochs is None:
        head_epochs = cfg.head_epochs
    if head_epochs is None:
        raise ValueError("head_epochs must be set (pass it or set it in the config)")
    if head_epochs < 1:
        raise ValueError("head_epochs must be >= 1")
    out_dir = Path(out_dir)
    loss_fn = nn.BCEWithLogitsLoss()
    model.to(device)  # before any optimizer is created

    state: dict = {
        "epoch": 0,
        "stage": "head",
        "best_auroc": -1.0,
        "bad_epochs": 0,
        "stopped": False,
        "history": [],
    }
    optimizer, scheduler = make_optimizer(model, cfg, state["stage"])

    if resume_from is not None:
        ckpt = load_checkpoint(resume_from)
        state = ckpt["state"]
        model.load_state_dict(ckpt["model"])
        optimizer, scheduler = make_optimizer(model, cfg, state["stage"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        _set_rng_state(ckpt["rng"])

    while not state["stopped"] and state["epoch"] < cfg.max_epochs:
        epoch = state["epoch"] + 1
        stage = state["stage"]
        train_loss = run_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            head_only=stage == "head",
            device=device,
        )
        auroc = validation_auroc(*predict(model, val_loader, device))
        scheduler.step()

        improved = auroc > state["best_auroc"]
        if improved:
            state["best_auroc"] = auroc
            state["bad_epochs"] = 0
        else:
            state["bad_epochs"] += 1
        state["history"].append(
            {
                "epoch": epoch,
                "stage": stage,
                "train_loss": train_loss,
                "val_auroc": auroc,
            }
        )
        state["epoch"] = epoch

        out_of_patience = state["bad_epochs"] >= cfg.patience
        if stage == "head" and (out_of_patience or epoch >= head_epochs):
            state["stage"] = "finetune"
            state["bad_epochs"] = 0
            optimizer, scheduler = make_optimizer(model, cfg, "finetune")
        elif stage == "finetune" and out_of_patience:
            state["stopped"] = True

        save_checkpoint(
            out_dir / f"epoch_{epoch:03d}.pt", model, optimizer, scheduler, state
        )
        if improved:
            save_checkpoint(
                out_dir / f"best_epoch_{epoch:03d}.pt",
                model,
                optimizer,
                scheduler,
                state,
            )
    return state["history"]


def feature_extractor(pretrained: bool = True) -> nn.Module:
    """Frozen ResNet50 without its head: outputs 2048 features per image."""
    model = build_model("resnet50", pretrained=pretrained)
    model.fc = nn.Identity()
    return model


@torch.no_grad()
def extract_features(
    extractor: nn.Module, loader: DataLoader, device: str = "cpu"
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Per-image features, patient ids and labels (extractor in eval mode)."""
    extractor.eval()
    features: list[np.ndarray] = []
    patient_ids: list[str] = []
    labels: list[float] = []
    for images, batch_labels, batch_patients, _image_ids in loader:
        features.append(extractor(images.to(device)).flatten(1).cpu().numpy())
        patient_ids.extend(batch_patients)
        labels.extend(batch_labels.tolist())
    if not features:
        raise ValueError("Empty loader")
    return np.concatenate(features), patient_ids, np.asarray(labels)


def fit_baseline(
    extractor: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    device: str = "cpu",
) -> tuple[LogisticRegression, dict[str, float]]:
    """M0: logistic regression on frozen features, patient-level validation AUROC."""
    if cfg.model != "logistic_regression":
        raise ValueError("fit_baseline needs a logistic_regression config")
    extractor.to(device)
    x_train, _train_patients, y_train = extract_features(
        extractor, train_loader, device
    )
    x_val, val_patients, y_val = extract_features(extractor, val_loader, device)
    classifier = LogisticRegression(max_iter=cfg.logreg_max_iter)
    classifier.fit(x_train, y_train.astype(int))
    train_loss = log_loss(
        y_train.astype(int), classifier.predict_proba(x_train)[:, 1], labels=[0, 1]
    )
    val_probs = classifier.predict_proba(x_val)[:, 1]
    metrics = {
        "train_log_loss": float(train_loss),
        "val_auroc": validation_auroc(val_patients, val_probs, y_val),
    }
    return classifier, metrics

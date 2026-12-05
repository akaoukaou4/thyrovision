"""Experiment configuration: one YAML per experiment, validated by a dataclass."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

MODELS = ("resnet50", "efficientnet_b0", "logistic_regression")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model: str
    seed: int
    batch_size: int
    weight_decay: float
    num_workers: int
    lr_head: float | None
    lr_finetune: float | None
    patience: int | None
    max_epochs: int | None  # null until the S2 benchmark sets the epoch cap
    head_epochs: int | None  # null until the S2 benchmark sets the head-only length
    logreg_max_iter: int | None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(cfg: ExperimentConfig) -> None:
    if not isinstance(cfg.name, str) or not cfg.name:
        raise ValueError("name must be a non-empty string")
    if cfg.model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if not _is_int(cfg.seed):
        raise ValueError("seed must be an integer")
    if not _is_int(cfg.batch_size) or cfg.batch_size < 1:
        raise ValueError("batch_size must be an integer >= 1")
    if not _is_number(cfg.weight_decay) or cfg.weight_decay < 0:
        raise ValueError("weight_decay must be a number >= 0")
    if not _is_int(cfg.num_workers) or cfg.num_workers < 0:
        raise ValueError("num_workers must be an integer >= 0")

    if cfg.model == "logistic_regression":
        for key in ("lr_head", "lr_finetune", "patience", "max_epochs", "head_epochs"):
            if getattr(cfg, key) is not None:
                raise ValueError(f"{key} must be null for logistic_regression")
        if not _is_int(cfg.logreg_max_iter) or cfg.logreg_max_iter < 1:
            raise ValueError("logreg_max_iter must be an integer >= 1")
    else:
        for key in ("lr_head", "lr_finetune"):
            value = getattr(cfg, key)
            if not _is_number(value) or value <= 0:
                raise ValueError(f"{key} must be a number > 0")
        if not _is_int(cfg.patience) or cfg.patience < 1:
            raise ValueError("patience must be an integer >= 1")
        if cfg.max_epochs is not None and (
            not _is_int(cfg.max_epochs) or cfg.max_epochs < 1
        ):
            raise ValueError("max_epochs must be null or an integer >= 1")
        if cfg.head_epochs is not None and (
            not _is_int(cfg.head_epochs) or cfg.head_epochs < 1
        ):
            raise ValueError("head_epochs must be null or an integer >= 1")
        if cfg.logreg_max_iter is not None:
            raise ValueError("logreg_max_iter must be null for deep models")


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise TypeError("Config must be a YAML mapping")
    expected = {f.name for f in fields(ExperimentConfig)}
    missing = expected - raw.keys()
    unknown = raw.keys() - expected
    if missing:
        raise ValueError(f"Missing config keys: {sorted(missing)}")
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg = ExperimentConfig(**raw)
    validate(cfg)
    return cfg

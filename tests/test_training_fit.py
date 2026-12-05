import dataclasses
from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from thyrovision import training
from thyrovision.config import ExperimentConfig
from thyrovision.training import fit, load_checkpoint, save_checkpoint, set_seed


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, 3),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        return self.fc(self.features(x))


class Synthetic(Dataset):
    patients: ClassVar[list[str]] = ["a", "a", "b", "b", "c", "c", "d", "d"]
    labels: ClassVar[list[int]] = [1, 1, 0, 0, 1, 1, 0, 0]

    def __init__(self):
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(8, 3, 8, 8, generator=generator)

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.x[i], torch.tensor(float(self.labels[i])), self.patients[i], f"i{i}"


def _cfg(max_epochs, patience=50):
    return ExperimentConfig(
        name="t",
        model="resnet50",
        seed=42,
        batch_size=2,
        weight_decay=0.0001,
        num_workers=0,
        lr_head=0.01,
        lr_finetune=0.001,
        patience=patience,
        max_epochs=max_epochs,
        head_epochs=None,
        logreg_max_iter=None,
    )


def _fit(out_dir, max_epochs, resume_from=None, patience=50):
    set_seed(42)
    model = Tiny()
    data = Synthetic()
    train = DataLoader(data, batch_size=2, shuffle=True)
    val = DataLoader(data, batch_size=4)
    cfg = _cfg(max_epochs, patience)
    return fit(model, train, val, cfg, out_dir, head_epochs=2, resume_from=resume_from)


def test_resume_matches_uninterrupted_run(tmp_path):
    full = _fit(tmp_path / "full", 5)
    _fit(tmp_path / "part", 3)
    resumed = _fit(
        tmp_path / "resumed", 5, resume_from=tmp_path / "part" / "epoch_003.pt"
    )
    assert [h["epoch"] for h in resumed] == [1, 2, 3, 4, 5]
    assert [h["stage"] for h in resumed] == [
        "head",
        "head",
        "finetune",
        "finetune",
        "finetune",
    ]
    for a, b in zip(full, resumed, strict=True):
        assert b["train_loss"] == pytest.approx(a["train_loss"], abs=1e-6)
        assert b["val_auroc"] == pytest.approx(a["val_auroc"], abs=1e-6)


def test_every_epoch_writes_a_checkpoint_with_all_state(tmp_path):
    _fit(tmp_path, 3)
    for epoch in (1, 2, 3):
        assert (tmp_path / f"epoch_{epoch:03d}.pt").is_file()
    ckpt = load_checkpoint(tmp_path / "epoch_003.pt")
    assert {"model", "optimizer", "scheduler", "rng", "epoch"} <= ckpt.keys()
    assert ckpt["epoch"] == 3


def test_checkpoint_is_never_overwritten(tmp_path):
    _fit(tmp_path, 1)
    with pytest.raises(FileExistsError):
        _fit(tmp_path, 1)


def test_save_checkpoint_refuses_existing_file(tmp_path):
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    path = tmp_path / "c.pt"
    save_checkpoint(path, model, optimizer, scheduler, {"epoch": 1})
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, optimizer, scheduler, {"epoch": 1})


def test_early_stopping_and_best_checkpoint(tmp_path, monkeypatch):
    values = iter([0.9, 0.8, 0.7, 0.6, 0.5])
    monkeypatch.setattr(training, "validation_auroc", lambda *a: next(values))
    history = _fit(tmp_path, 10, patience=1)
    assert [h["stage"] for h in history] == ["head", "head", "finetune"]
    assert (tmp_path / "best_epoch_001.pt").is_file()
    assert not (tmp_path / "best_epoch_002.pt").exists()


def test_max_epochs_is_required(tmp_path):
    cfg = dataclasses.replace(_cfg(1), max_epochs=None)
    data = Synthetic()
    with pytest.raises(ValueError, match="max_epochs"):
        fit(Tiny(), DataLoader(data), DataLoader(data), cfg, tmp_path, head_epochs=1)


def _loaders():
    data = Synthetic()
    return DataLoader(data, batch_size=2, shuffle=True), DataLoader(data, batch_size=4)


def test_head_epochs_comes_from_config(tmp_path):
    cfg = dataclasses.replace(_cfg(3), head_epochs=1)
    train, val = _loaders()
    history = fit(Tiny(), train, val, cfg, tmp_path)
    assert [h["stage"] for h in history] == ["head", "finetune", "finetune"]


def test_explicit_head_epochs_wins_over_config(tmp_path):
    cfg = dataclasses.replace(_cfg(3), head_epochs=1)
    train, val = _loaders()
    history = fit(Tiny(), train, val, cfg, tmp_path, head_epochs=2)
    assert [h["stage"] for h in history] == ["head", "head", "finetune"]


def test_head_epochs_missing_everywhere_raises(tmp_path):
    train, val = _loaders()
    with pytest.raises(ValueError, match="head_epochs"):
        fit(Tiny(), train, val, _cfg(1), tmp_path)

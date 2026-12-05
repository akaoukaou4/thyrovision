import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from thyrovision.config import load_config
from thyrovision.training import feature_extractor, fit_baseline

ROOT = Path(__file__).resolve().parents[1]


class Synthetic(Dataset):
    patients: ClassVar[list[str]] = ["a", "a", "b", "b", "c", "c", "d", "d"]
    labels: ClassVar[list[int]] = [1, 1, 0, 0, 1, 1, 0, 0]

    def __init__(self):
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(8, 3, 8, 8, generator=generator)

    def __len__(self):
        return 8

    def __getitem__(self, i):
        label = torch.tensor(float(self.labels[i]))
        return self.x[i], label, self.patients[i], f"i{i}"


def _extractor():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())


def test_fit_baseline_returns_patient_level_auroc():
    cfg = load_config(ROOT / "configs" / "baseline_logistic_regression.yaml")
    loader = DataLoader(Synthetic(), batch_size=4)
    _, metrics = fit_baseline(_extractor(), loader, loader, cfg)
    assert 0.0 <= metrics["val_auroc"] <= 1.0
    assert metrics["train_log_loss"] >= 0.0


def test_fit_baseline_rejects_a_deep_config():
    cfg = load_config(ROOT / "configs" / "resnet50.yaml")
    loader = DataLoader(Synthetic(), batch_size=4)
    with pytest.raises(ValueError, match="logistic_regression"):
        fit_baseline(_extractor(), loader, loader, cfg)


def test_feature_extractor_gives_2048_features_without_weights():
    extractor = feature_extractor(pretrained=False).eval()
    with torch.no_grad():
        out = extractor(torch.zeros(1, 3, 224, 224))
    assert tuple(out.shape) == (1, 2048)


def test_train_script_refuses_without_smoke():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--config",
            str(ROOT / "configs" / "resnet50.yaml"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "--smoke" in result.stderr


def test_baseline_smoke_run_prints_val_auroc():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--config",
            str(ROOT / "configs" / "baseline_logistic_regression.yaml"),
            "--smoke",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "val_auroc" in result.stdout

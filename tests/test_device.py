from pathlib import Path
from typing import ClassVar

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from thyrovision.config import ExperimentConfig
from thyrovision.training import extract_features, fit, load_checkpoint, predict


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten()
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
        label = torch.tensor(float(self.labels[i]))
        return self.x[i], label, self.patients[i], f"i{i}"


def _cfg():
    return ExperimentConfig(
        name="t",
        model="resnet50",
        seed=42,
        batch_size=2,
        weight_decay=0.0001,
        num_workers=0,
        lr_head=0.01,
        lr_finetune=0.001,
        patience=50,
        max_epochs=2,
        head_epochs=1,
        logreg_max_iter=None,
    )


def test_fit_with_explicit_cpu_device(tmp_path):
    data = Synthetic()
    model = Tiny()
    history = fit(
        model,
        DataLoader(data, batch_size=2),
        DataLoader(data, batch_size=4),
        _cfg(),
        tmp_path,
        device="cpu",
    )
    assert [h["epoch"] for h in history] == [1, 2]
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_predict_and_extract_features_accept_cpu_device():
    loader = DataLoader(Synthetic(), batch_size=4)
    patient_ids, probs, labels = predict(Tiny(), loader, device="cpu")
    assert len(patient_ids) == len(probs) == len(labels) == 8
    features, _ids, _labels = extract_features(Tiny().features, loader, device="cpu")
    assert features.shape == (8, 4)


def test_load_checkpoint_maps_tensors_to_cpu(tmp_path):
    data = Synthetic()
    fit(
        Tiny(),
        DataLoader(data, batch_size=2),
        DataLoader(data, batch_size=4),
        _cfg(),
        tmp_path,
    )
    ckpt = load_checkpoint(Path(tmp_path) / "epoch_001.pt")
    assert all(t.device.type == "cpu" for t in ckpt["model"].values())

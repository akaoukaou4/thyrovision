import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from thyrovision.config import ExperimentConfig
from thyrovision.models import head_parameters, set_backbone_trainable
from thyrovision.training import (
    apply_overrides,
    predict,
    run_epoch,
    set_train_mode,
    validation_auroc,
)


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
    def __init__(self, patients, labels):
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(len(patients), 3, 8, 8, generator=generator)
        self.patients = patients
        self.labels = labels

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, i):
        return (
            self.x[i],
            torch.tensor(float(self.labels[i])),
            self.patients[i],
            f"img{i}",
        )


def _loader():
    data = Synthetic(["a", "a", "b", "c"], [1, 1, 0, 0])
    return DataLoader(data, batch_size=2)


def _config():
    return ExperimentConfig(
        name="t",
        model="resnet50",
        seed=42,
        batch_size=32,
        weight_decay=0.0001,
        num_workers=0,
        lr_head=0.001,
        lr_finetune=0.0001,
        patience=3,
        max_epochs=None,
        head_epochs=None,
        logreg_max_iter=None,
    )


def test_head_only_keeps_batchnorm_in_eval():
    model = Tiny()
    set_train_mode(model, head_only=True)
    assert not model.features[1].training
    assert model.fc.training


def test_full_training_puts_batchnorm_in_train_mode():
    model = Tiny()
    set_train_mode(model, head_only=False)
    assert model.features[1].training


def test_head_only_epoch_changes_only_the_head():
    model = Tiny()
    set_backbone_trainable(model, False)
    optimizer = torch.optim.AdamW(head_parameters(model), lr=1e-2)
    conv_before = model.features[0].weight.clone()
    running_before = model.features[1].running_mean.clone()
    fc_before = model.fc.weight.clone()
    run_epoch(model, _loader(), nn.BCEWithLogitsLoss(), optimizer, head_only=True)
    assert torch.equal(model.features[0].weight, conv_before)
    assert torch.equal(model.features[1].running_mean, running_before)
    assert not torch.equal(model.fc.weight, fc_before)


def test_run_epoch_returns_finite_loss():
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = run_epoch(model, _loader(), nn.BCEWithLogitsLoss(), optimizer, False)
    assert loss > 0
    assert math.isfinite(loss)


def test_predict_returns_probabilities_per_image():
    ids, probs, labels = predict(Tiny(), _loader())
    assert ids == ["a", "a", "b", "c"]
    assert probs.shape == (4,)
    assert ((probs > 0) & (probs < 1)).all()
    assert labels.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_auroc_uses_labels_in_sorted_id_order():
    # sorted ids are a, b, c: labels 1, 0, 0 and mean probs 0.85, 0.1, 0.2
    auroc = validation_auroc(
        ["c", "a", "b", "a"],
        torch.tensor([0.2, 0.9, 0.1, 0.8]).numpy(),
        torch.tensor([0.0, 1.0, 0.0, 1.0]).numpy(),
    )
    assert auroc == pytest.approx(1.0)


def test_auroc_inconsistent_patient_label_raises():
    with pytest.raises(ValueError, match="different labels"):
        validation_auroc(
            ["a", "a", "b"],
            torch.tensor([0.5, 0.5, 0.5]).numpy(),
            torch.tensor([0.0, 1.0, 0.0]).numpy(),
        )


def test_auroc_single_class_raises():
    with pytest.raises(ValueError, match="both classes"):
        validation_auroc(
            ["a", "b"],
            torch.tensor([0.4, 0.6]).numpy(),
            torch.tensor([1.0, 1.0]).numpy(),
        )


def test_overrides_replace_values_without_touching_the_original():
    cfg = _config()
    new = apply_overrides(cfg, num_workers=2, max_epochs=5)
    assert (new.num_workers, new.max_epochs) == (2, 5)
    assert (cfg.num_workers, cfg.max_epochs) == (0, None)


def test_overrides_are_validated():
    with pytest.raises(ValueError, match="max_epochs"):
        apply_overrides(_config(), max_epochs=0)

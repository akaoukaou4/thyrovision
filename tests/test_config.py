from pathlib import Path

import pytest
import yaml

from thyrovision.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NAMES = ["resnet50", "efficientnet_b0", "baseline_logistic_regression"]

VALID = {
    "name": "t",
    "model": "resnet50",
    "seed": 42,
    "batch_size": 32,
    "weight_decay": 0.0001,
    "num_workers": 0,
    "lr_head": 0.001,
    "lr_finetune": 0.0001,
    "patience": 3,
    "max_epochs": None,
    "head_epochs": None,
    "logreg_max_iter": None,
}


def _write(tmp_path, **changes):
    data = {**VALID, **changes}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("name", NAMES)
def test_repository_configs_are_valid(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    assert cfg.seed == 42
    assert cfg.batch_size == 32


def test_deep_configs_have_roadmap_starting_values():
    for name in ("resnet50", "efficientnet_b0"):
        cfg = load_config(CONFIGS / f"{name}.yaml")
        assert (cfg.lr_head, cfg.lr_finetune) == (0.001, 0.0001)
        assert (cfg.weight_decay, cfg.patience) == (0.0001, 3)


def test_baseline_uses_max_iter_1000():
    assert (
        load_config(CONFIGS / "baseline_logistic_regression.yaml").logreg_max_iter
        == 1000
    )


def test_valid_config_loads(tmp_path):
    assert load_config(_write(tmp_path)).model == "resnet50"


def test_unknown_model_raises(tmp_path):
    with pytest.raises(ValueError, match="model must be one of"):
        load_config(_write(tmp_path, model="vgg16"))


def test_missing_key_raises(tmp_path):
    data = {k: v for k, v in VALID.items() if k != "seed"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing config keys"):
        load_config(path)


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(_write(tmp_path, extra=1))


def test_non_positive_learning_rate_raises(tmp_path):
    with pytest.raises(ValueError, match="lr_head"):
        load_config(_write(tmp_path, lr_head=0))


def test_bool_is_not_an_integer(tmp_path):
    with pytest.raises(ValueError, match="batch_size"):
        load_config(_write(tmp_path, batch_size=True))


def test_deep_model_requires_patience(tmp_path):
    with pytest.raises(ValueError, match="patience"):
        load_config(_write(tmp_path, patience=None))


def test_logistic_regression_rejects_deep_fields(tmp_path):
    with pytest.raises(ValueError, match="must be null"):
        load_config(_write(tmp_path, model="logistic_regression", logreg_max_iter=1000))


def test_non_mapping_raises(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        load_config(path)


def test_head_epochs_can_be_set(tmp_path):
    assert load_config(_write(tmp_path, head_epochs=2)).head_epochs == 2


def test_head_epochs_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="head_epochs"):
        load_config(_write(tmp_path, head_epochs=0))


def test_logistic_regression_rejects_head_epochs(tmp_path):
    path = _write(
        tmp_path,
        model="logistic_regression",
        lr_head=None,
        lr_finetune=None,
        patience=None,
        logreg_max_iter=1000,
        head_epochs=2,
    )
    with pytest.raises(ValueError, match="head_epochs"):
        load_config(path)

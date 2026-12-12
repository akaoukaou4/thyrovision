"""Synthetic tests for temperature, threshold on calibrated values, Brier, ECE, --out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from thyrovision.evaluation import (
    bootstrap_metric_ci,
    brier_score,
    check_mode,
    check_out_path,
    expected_calibration_error,
    fit_temperature,
    summarize,
)


def make_data(k: float, n: int = 2000, seed: int = 0):
    """True probability sigmoid(z); the model says sigmoid(k * z), so k > 1 is overconfident."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    p = 1 / (1 + np.exp(-k * z))
    ids = [f"p{i}" for i in range(n)]
    return ids, p, y


def test_temperature_above_one_on_overconfident_data() -> None:
    _, p, y = make_data(k=3.0)
    assert fit_temperature("validation", y, p) > 1.5


def test_temperature_near_one_on_calibrated_data() -> None:
    _, p, y = make_data(k=1.0)
    assert 0.6 < fit_temperature("validation", y, p) < 1.6


def test_temperature_refused_on_test() -> None:
    _, p, y = make_data(k=3.0)
    with pytest.raises(SystemExit, match="never fitted on test"):
        fit_temperature("test", y, p)


def test_summarize_refuses_fit_on_test() -> None:
    ids, p, y = make_data(k=3.0)
    with pytest.raises(SystemExit, match="never fitted on test"):
        summarize("test", ids, p, y, threshold=0.5, fit_calibration=True)


def test_fit_and_given_temperature_are_exclusive() -> None:
    ids, p, y = make_data(k=3.0)
    with pytest.raises(SystemExit, match="not both"):
        summarize("validation", ids, p, y, temperature=2.0, fit_calibration=True)


def test_auroc_unchanged_by_temperature() -> None:
    ids, p, y = make_data(k=3.0)
    plain = summarize("validation", ids, p, y)
    fitted = summarize("validation", ids, p, y, fit_calibration=True)
    assert fitted["temperature"] > 1.0
    assert fitted["temperature_source"] == "fitted_on_validation"
    assert plain["temperature_source"] == "none"
    assert fitted["auroc"] == pytest.approx(plain["auroc"])


def test_validation_threshold_is_picked_on_calibrated_values() -> None:
    ids, p, y = make_data(k=3.0)
    fitted = summarize("validation", ids, p, y, fit_calibration=True)
    # Same temperature given as an input gives the same calibrated values, so the same threshold.
    given = summarize("validation", ids, p, y, temperature=fitted["temperature"])
    assert fitted["threshold"] == pytest.approx(given["threshold"])
    assert fitted["threshold_source"] == "fitted_on_validation"


def test_calibration_improves_brier_and_ece_on_overconfident_data() -> None:
    ids, p, y = make_data(k=3.0)
    plain = summarize("validation", ids, p, y)
    fitted = summarize("validation", ids, p, y, fit_calibration=True)
    assert fitted["brier"] < plain["brier"]
    assert fitted["ece_10_bins"] < plain["ece_10_bins"]


def test_temperature_refused_without_final() -> None:
    with pytest.raises(SystemExit, match="--temperature is only for --final"):
        check_mode("validation", final=False, threshold=None, temperature=2.0)


def test_brier_known_value() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.6, 0.4, 0.9])
    # (0.04 + 0.36 + 0.36 + 0.01) / 4
    assert brier_score(y, p) == pytest.approx(0.1925)


def test_ece_known_value() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.05, 0.95, 0.95])
    # Two bins, each 0.05 away from the observed rate, each holding half the patients.
    assert expected_calibration_error(y, p) == pytest.approx(0.05)


def test_out_path_refused_when_it_exists(tmp_path: Path) -> None:
    existing = tmp_path / "result.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        check_out_path(existing)


def test_out_path_refused_when_folder_is_missing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="folder does not exist"):
        check_out_path(tmp_path / "missing" / "result.json")


def test_out_path_accepts_none_and_a_new_file(tmp_path: Path) -> None:
    check_out_path(None)
    check_out_path(tmp_path / "result.json")


def test_brier_ci_brackets_the_point_value_and_is_reproducible() -> None:
    ids, p, y = make_data(k=3.0)
    first = summarize("validation", ids, p, y, fit_calibration=True)
    second = summarize("validation", ids, p, y, fit_calibration=True)
    low, high = first["brier_ci95"]
    assert low < first["brier"] < high
    assert first["brier_ci95"] == second["brier_ci95"]


def test_ece_ci_is_a_valid_reproducible_interval() -> None:
    ids, p, y = make_data(k=3.0)
    first = summarize("validation", ids, p, y, fit_calibration=True)
    second = summarize("validation", ids, p, y, fit_calibration=True)
    low, high = first["ece_10_bins_ci95"]
    assert 0.0 <= low < high <= 1.0
    assert first["ece_10_bins_ci95"] == second["ece_10_bins_ci95"]


def test_metric_bootstrap_depends_on_the_seed() -> None:
    _, p, y = make_data(k=3.0, n=300)
    assert bootstrap_metric_ci(y, p, brier_score, n_boot=200, seed=42) != (
        bootstrap_metric_ci(y, p, brier_score, n_boot=200, seed=7)
    )

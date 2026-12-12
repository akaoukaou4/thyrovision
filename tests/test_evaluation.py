"""Tests for evaluation.py on synthetic data (no real data, no weights, no GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from thyrovision.evaluation import (
    bootstrap_auroc_ci,
    check_mode,
    evaluate_checkpoint,
    sensitivity_specificity,
    summarize,
    youden_threshold,
)


def test_known_toy_case() -> None:
    # Positives 0.4 and 0.9, negatives 0.2 and 0.6: 3 of 4 pairs are ordered, AUROC 0.75.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.6, 0.4, 0.9])
    result = summarize("validation", list("abcd"), p, y.astype(float), threshold=None)
    assert result["auroc"] == pytest.approx(0.75)
    # At threshold 0.5 one positive of two and one negative of two are right.
    sensitivity, specificity = sensitivity_specificity(y, p, 0.5)
    assert sensitivity == pytest.approx(0.5)
    assert specificity == pytest.approx(0.5)


def test_youden_on_separable_data() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    threshold = youden_threshold(y, p)
    assert threshold == pytest.approx(0.7)
    assert sensitivity_specificity(y, p, threshold) == (1.0, 1.0)


def test_metrics_are_patient_level() -> None:
    # Patient "a" has 3 images, "b" 1, "c" 2: the counts are per patient, not per image.
    ids = ["a", "a", "a", "b", "c", "c"]
    probs = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    labels = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    result = summarize("validation", ids, probs, labels)
    assert result["patients"] == 3
    assert result["images"] == 6


def test_test_split_refused_without_final() -> None:
    with pytest.raises(SystemExit, match="refused without --final"):
        check_mode("test", final=False, threshold=None)


def test_final_without_threshold_refused() -> None:
    with pytest.raises(SystemExit, match="--final needs --threshold"):
        check_mode("test", final=True, threshold=None)


def test_threshold_without_final_refused() -> None:
    with pytest.raises(SystemExit, match="only for --final"):
        check_mode("validation", final=False, threshold=0.5)


def test_final_is_only_for_test() -> None:
    with pytest.raises(SystemExit, match="only for the test split"):
        check_mode("validation", final=True, threshold=0.5)


def test_refusal_happens_before_any_file_is_touched() -> None:
    missing = Path("does-not-exist")
    with pytest.raises(SystemExit, match="refused without --final"):
        evaluate_checkpoint(
            "resnet50", missing, missing, missing, "x", split="test", final=False
        )


def test_threshold_never_picked_on_test() -> None:
    ids = list("abcd")
    probs = np.array([0.2, 0.6, 0.4, 0.9])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    with pytest.raises(SystemExit, match="never picked on test"):
        summarize("test", ids, probs, labels, threshold=None)


def test_threshold_is_picked_on_validation_only() -> None:
    ids = list("abcdef")
    probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    validation = summarize("validation", ids, probs, labels)
    assert validation["threshold_source"] == "fitted_on_validation"
    assert validation["threshold"] == pytest.approx(0.7)
    # On test the given threshold is used as is, even if another one would score better.
    test = summarize("test", ids, probs, labels, threshold=0.85)
    assert test["threshold_source"] == "given"
    assert test["threshold"] == 0.85
    assert test["sensitivity"] == pytest.approx(1 / 3)


def test_bootstrap_reproducible_with_seed_42() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0] * 30 + [1] * 30)
    p = np.clip(y * 0.3 + rng.random(60) * 0.7, 0, 1)
    first = bootstrap_auroc_ci(y, p, n_boot=200, seed=42)
    second = bootstrap_auroc_ci(y, p, n_boot=200, seed=42)
    assert first == second
    assert first[0] < first[1]
    assert first != bootstrap_auroc_ci(y, p, n_boot=200, seed=7)


def test_temperature_is_an_input_and_keeps_auroc() -> None:
    ids = list("abcdef")
    probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    plain = summarize("test", ids, probs, labels, threshold=0.85)
    scaled = summarize("test", ids, probs, labels, threshold=0.85, temperature=2.0)
    assert scaled["temperature"] == 2.0
    assert plain["temperature"] is None
    # Temperature is monotonic: the ranking, so the AUROC, does not change.
    assert scaled["auroc"] == pytest.approx(plain["auroc"])
    # It pulls 0.9 down to about 0.75, below the threshold 0.85.
    assert plain["sensitivity"] == pytest.approx(1 / 3)
    assert scaled["sensitivity"] == pytest.approx(0.0)


def test_validation_threshold_is_in_the_calibrated_scale() -> None:
    ids = list("abcdef")
    probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    raw = summarize("validation", ids, probs, labels)
    scaled = summarize("validation", ids, probs, labels, temperature=2.0)
    # 0.7 becomes sigmoid(logit(0.7) / 2), about 0.604: the threshold moves with it.
    assert raw["threshold"] == pytest.approx(0.7)
    assert scaled["threshold"] == pytest.approx(0.604, abs=1e-3)
    assert scaled["sensitivity"] == pytest.approx(1.0)
    assert scaled["specificity"] == pytest.approx(1.0)

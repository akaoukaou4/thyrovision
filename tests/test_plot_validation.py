"""Tests for scripts/plot_validation.py on synthetic predictions (no real data)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "plot_validation",
    Path(__file__).resolve().parents[1] / "scripts" / "plot_validation.py",
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def _write(tmp_path, rows, header="label,probability", split="validation"):
    csv_path = tmp_path / "predictions_anon.csv"
    csv_path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    meta_path = tmp_path / "predictions_meta.json"
    meta_path.write_text(
        json.dumps({"model": "toy", "split": split, "threshold": 0.35}),
        encoding="utf-8",
    )
    return csv_path, meta_path


def _synthetic_rows(n=200):
    rng = np.random.default_rng(0)
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, n), 0, 1)
    return [f"{a},{b:.6f}" for a, b in zip(y, p, strict=True)]


def test_refuses_a_file_with_patient_ids(tmp_path):
    csv_path, _ = _write(
        tmp_path, ["a1,0,0.2", "a2,1,0.9"], header="patient_id,label,probability"
    )
    with pytest.raises(SystemExit, match="patient_id is refused"):
        mod.read_predictions(csv_path)


@pytest.mark.parametrize(
    "rows",
    [["2,0.5", "0,0.1"], ["0,1.5", "1,0.2"], ["0,nan", "1,0.2"], ["0,0.1", "0,0.2"]],
)
def test_refuses_bad_values_and_single_class(tmp_path, rows):
    csv_path, _ = _write(tmp_path, rows)
    with pytest.raises(SystemExit):
        mod.read_predictions(csv_path)


def test_threshold_rows_known_case():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.6, 0.4, 0.9])
    row = next(r for r in mod.threshold_rows(y, p, None) if r["threshold"] == 0.5)
    # 0.6 is a false alarm, 0.9 is detected, 0.4 is missed, 0.2 is correct.
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 1, 1, 1)
    assert row["sensitivity"] == 0.5
    assert row["specificity"] == 0.5


def test_threshold_equal_to_probability_counts_as_positive():
    y = np.array([0, 1])
    p = np.array([0.2, 0.5])
    rows = mod.threshold_rows(y, p, 0.5)
    fixed = next(r for r in rows if r["note"] == "fixed value")
    assert fixed["tp"] == 1 and fixed["sensitivity"] == 1.0


def test_reliability_bins_cover_every_patient_and_keep_one_in_the_last_bin():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.05, 0.95, 1.0, 0.5])
    _, _, count = mod.reliability_bins(y, p)
    assert count.sum() == 4
    mean_p, _, _ = mod.reliability_bins(y, p)
    assert mean_p.max() == pytest.approx(0.975)


def test_run_writes_the_figures_and_the_table(tmp_path):
    csv_path, meta_path = _write(tmp_path, _synthetic_rows())
    out = tmp_path / "plots"
    text = mod.run(csv_path, meta_path, out)
    for name in ("score_dots.png", "roc.png", "reliability.png", "threshold_table.csv"):
        assert (out / name).stat().st_size > 0
    assert "fixed value" in text


def test_run_is_deterministic(tmp_path):
    csv_path, meta_path = _write(tmp_path, _synthetic_rows())
    first = mod.run(csv_path, meta_path, tmp_path / "a")
    second = mod.run(csv_path, meta_path, tmp_path / "b")
    assert first == second
    assert (tmp_path / "a" / "threshold_table.csv").read_text() == (
        tmp_path / "b" / "threshold_table.csv"
    ).read_text()


def test_run_refuses_an_existing_folder_and_the_test_split(tmp_path):
    csv_path, meta_path = _write(tmp_path, _synthetic_rows())
    (tmp_path / "exists").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        mod.run(csv_path, meta_path, tmp_path / "exists")
    csv2, meta2 = _write(tmp_path, _synthetic_rows(), split="test")
    with pytest.raises(SystemExit, match="validation predictions only"):
        mod.run(csv2, meta2, tmp_path / "new")

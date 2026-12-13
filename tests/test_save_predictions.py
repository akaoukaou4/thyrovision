"""Tests for --save-predictions on synthetic data (no real data, no weights, no GPU)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from thyrovision.evaluation import (
    PREDICTION_FILES,
    REPO_ROOT,
    check_save_dir,
    evaluate_checkpoint,
    patient_table,
    summarize,
    write_predictions,
)
from thyrovision.postprocess import apply_temperature

IDS = [f"p{i}" for i in range(1, 9) for _ in range(2)]
PROBS = np.array(
    [0.1, 0.2, 0.3, 0.2, 0.6, 0.5, 0.4, 0.6, 0.2, 0.1, 0.7, 0.8, 0.9, 0.7, 0.5, 0.8]
)
PATIENT_LABELS = [0, 0, 0, 1, 0, 1, 1, 1]
LABELS = np.array([float(x) for x in PATIENT_LABELS for _ in range(2)])


def make_result() -> dict:
    result = summarize("validation", IDS, PROBS, LABELS, fit_calibration=True)
    result.update(model="resnet50", checkpoint_epoch=3, manifest_sha256="abc")
    return result


def read_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.reader(file))


def test_refused_on_test_split(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="refused on the test split"):
        check_save_dir(tmp_path, "test", final=False)


def test_refused_with_final(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="refused with --final"):
        check_save_dir(tmp_path, "validation", final=True)


def test_refused_inside_repository() -> None:
    with pytest.raises(SystemExit, match="inside the repository"):
        check_save_dir(REPO_ROOT, "validation", final=False)


def test_refused_if_a_file_exists(tmp_path: Path) -> None:
    (tmp_path / PREDICTION_FILES[1]).write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        check_save_dir(tmp_path, "validation", final=False)


def test_refused_if_folder_is_missing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="does not exist"):
        check_save_dir(tmp_path / "missing", "validation", final=False)


def test_no_folder_means_nothing_to_check() -> None:
    check_save_dir(None, "test", final=True)


def test_refusal_happens_before_any_file_is_touched(tmp_path: Path) -> None:
    missing = Path("does-not-exist")
    with pytest.raises(SystemExit, match="refused on the test split"):
        evaluate_checkpoint(
            "resnet50",
            missing,
            missing,
            missing,
            "x",
            split="test",
            final=True,
            threshold=0.5,
            save_predictions=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_files_and_columns(tmp_path: Path) -> None:
    write_predictions(tmp_path, IDS, PROBS, LABELS, make_result())
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(PREDICTION_FILES)
    private = read_rows(tmp_path / PREDICTION_FILES[0])
    anon = read_rows(tmp_path / PREDICTION_FILES[1])
    assert private[0] == ["patient_id", "label", "probability"]
    assert anon[0] == ["label", "probability"]
    assert len(private) == len(anon) == 9


def test_probability_is_the_calibrated_patient_mean(tmp_path: Path) -> None:
    result = make_result()
    write_predictions(tmp_path, IDS, PROBS, LABELS, result)
    rows = read_rows(tmp_path / PREDICTION_FILES[0])[1:]
    p, y = patient_table(IDS, PROBS, LABELS)
    expected = apply_temperature(p, result["temperature"])
    assert [r[0] for r in rows] == sorted(set(IDS))
    assert [int(r[1]) for r in rows] == y.astype(int).tolist()
    assert np.allclose([float(r[2]) for r in rows], expected)
    # The same values give the same AUROC as the metrics.
    auroc = roc_auc_score([int(r[1]) for r in rows], [float(r[2]) for r in rows])
    assert auroc == pytest.approx(result["auroc"])


def test_anonymous_file_has_no_patient_id_and_same_rows(tmp_path: Path) -> None:
    write_predictions(tmp_path, IDS, PROBS, LABELS, make_result())
    private = read_rows(tmp_path / PREDICTION_FILES[0])[1:]
    anon = read_rows(tmp_path / PREDICTION_FILES[1])[1:]
    text = (tmp_path / PREDICTION_FILES[1]).read_text(encoding="utf-8")
    assert "patient_id" not in text
    assert not any(patient in text for patient in set(IDS))
    assert sorted(r[1:] for r in private) == sorted(anon)


def test_shuffle_is_reproducible_with_seed_42(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    write_predictions(first, IDS, PROBS, LABELS, make_result())
    write_predictions(second, IDS, PROBS, LABELS, make_result())
    name = PREDICTION_FILES[1]
    assert (first / name).read_bytes() == (second / name).read_bytes()


def test_meta_file(tmp_path: Path) -> None:
    result = make_result()
    write_predictions(tmp_path, IDS, PROBS, LABELS, result)
    meta = json.loads((tmp_path / PREDICTION_FILES[2]).read_text(encoding="utf-8"))
    assert set(meta) == {
        "model",
        "checkpoint_epoch",
        "temperature",
        "threshold",
        "manifest_sha256",
        "split",
    }
    assert meta["split"] == "validation"
    assert meta["temperature"] == result["temperature"]


def test_never_overwrites(tmp_path: Path) -> None:
    write_predictions(tmp_path, IDS, PROBS, LABELS, make_result())
    before = (tmp_path / PREDICTION_FILES[0]).read_bytes()
    with pytest.raises(FileExistsError):
        write_predictions(tmp_path, IDS, PROBS, LABELS, make_result())
    assert (tmp_path / PREDICTION_FILES[0]).read_bytes() == before

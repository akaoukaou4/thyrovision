import json

import pytest

from thyrovision.data.labels import read_patient_labels


def _write_label(root, split, name, label):
    folder = root / split / "labels_orig"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"label": label}), encoding="utf-8")


def test_default_reads_both_folders(tmp_path):
    _write_label(tmp_path, "train", "1_aa_0", "lanhtinh")
    _write_label(tmp_path, "test", "2_bb_0", "actinh")
    assert read_patient_labels(tmp_path) == {"1": 0, "2": 1}


def test_train_only_works_without_test_folder(tmp_path):
    _write_label(tmp_path, "train", "1_aa_0", "lanhtinh")
    assert read_patient_labels(tmp_path, splits=("train",)) == {"1": 0}


def test_unknown_split_raises(tmp_path):
    _write_label(tmp_path, "train", "1_aa_0", "lanhtinh")
    with pytest.raises(ValueError):
        read_patient_labels(tmp_path, splits=("val",))

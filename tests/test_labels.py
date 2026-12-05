import json

import pytest

from thyrovision.data.labels import read_patient_labels


def put(root, split, name, label):
    folder = root / split / "labels_orig"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"label": label}))


def make_root(tmp_path):
    put(tmp_path, "train", "00000001_AAAA0001_0", "lanhtinh")
    put(tmp_path, "train", "00000001_AAAA0002_1", "lanhtinh")
    put(tmp_path, "train", "00000002_BBBB0001_0", "actinh")
    put(tmp_path, "test", "00000003_CCCC0001_0", "actinh")
    return tmp_path


def test_maps_labels_per_patient(tmp_path):
    labels = read_patient_labels(make_root(tmp_path))
    assert labels == {"00000001": 0, "00000002": 1, "00000003": 1}


def test_patient_ids_stay_strings(tmp_path):
    labels = read_patient_labels(make_root(tmp_path))
    assert all(isinstance(pid, str) for pid in labels)
    assert "00000001" in labels  # leading zeros kept


def test_unknown_label_raises(tmp_path):
    root = make_root(tmp_path)
    put(root, "train", "00000004_DDDD0001_0", "other")
    with pytest.raises(ValueError, match="unknown label"):
        read_patient_labels(root)


def test_none_label_raises(tmp_path):
    root = make_root(tmp_path)
    put(root, "train", "00000004_DDDD0001_0", None)
    with pytest.raises(ValueError, match="unknown label"):
        read_patient_labels(root)


def test_conflicting_labels_raise(tmp_path):
    root = make_root(tmp_path)
    put(root, "train", "00000001_AAAA0003_2", "actinh")
    with pytest.raises(ValueError, match="conflicting"):
        read_patient_labels(root)


def test_off_pattern_files_are_skipped(tmp_path):
    root = make_root(tmp_path)
    put(root, "train", "stats_summary", None)
    assert len(read_patient_labels(root)) == 3


def test_missing_folder_raises(tmp_path):
    put(tmp_path, "train", "00000001_AAAA0001_0", "lanhtinh")
    with pytest.raises(FileNotFoundError):
        read_patient_labels(tmp_path)  # no test/labels_orig


def test_empty_dataset_raises(tmp_path):
    (tmp_path / "train" / "labels_orig").mkdir(parents=True)
    (tmp_path / "test" / "labels_orig").mkdir(parents=True)
    with pytest.raises(ValueError, match="no label file"):
        read_patient_labels(tmp_path)

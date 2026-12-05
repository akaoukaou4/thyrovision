import csv

import numpy as np
import pytest
import torch
from PIL import Image

from thyrovision.data.dataset import ThyroidDataset


def _save_png(path, shape, value):
    Image.fromarray(np.full(shape, value, dtype=np.uint8)).save(path)


def create_dataset_files(tmp_path):
    """Synthetic layout: root/train/images and root/test/images."""
    train_images = tmp_path / "train" / "images"
    test_images = tmp_path / "test" / "images"
    train_images.mkdir(parents=True)
    test_images.mkdir(parents=True)

    _save_png(train_images / "image_001.png", (100, 150), 128)
    _save_png(train_images / "image_002.png", (120, 100), 200)
    _save_png(test_images / "image_003.png", (90, 90), 60)

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "patient_id", "image_id"])
        writer.writerow(["train", "patient_001", "image_001"])
        writer.writerow(["validation", "patient_002", "image_002"])
        writer.writerow(["test", "patient_003", "image_003"])

    return manifest, tmp_path


def test_loads_only_requested_split(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    dataset = ThyroidDataset(
        manifest,
        image_root,
        "train",
        {"patient_001": 0, "patient_002": 1},
    )

    assert len(dataset) == 1


def test_returns_preprocessed_image_and_metadata(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    dataset = ThyroidDataset(
        manifest,
        image_root,
        "train",
        {"patient_001": 0},
    )

    image, label, patient_id, image_id = dataset[0]

    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert label.item() == 0
    assert patient_id == "patient_001"
    assert image_id == "image_001"


def test_test_split_reads_test_folder(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    dataset = ThyroidDataset(manifest, image_root, "test", {"patient_003": 1})

    image, label, patient_id, image_id = dataset[0]
    assert image.shape == (3, 224, 224)
    assert label.item() == 1
    assert patient_id == "patient_003"
    assert image_id == "image_003"


def test_validation_split_reads_train_folder(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    dataset = ThyroidDataset(manifest, image_root, "validation", {"patient_002": 1})

    assert len(dataset) == 1
    assert dataset[0][0].shape == (3, 224, 224)


def test_test_split_does_not_read_train_folder(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)
    (image_root / "test" / "images" / "image_003.png").unlink()

    with pytest.raises(FileNotFoundError):
        ThyroidDataset(manifest, image_root, "test", {"patient_003": 1})


def test_empty_split_raises(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "split,patient_id,image_id\ntrain,patient_001,image_001\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Empty split"):
        ThyroidDataset(manifest, tmp_path, "test", {})


def test_invalid_split_raises(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    with pytest.raises(ValueError, match="Invalid split"):
        ThyroidDataset(manifest, image_root, "unknown", {})


def test_missing_patient_label_raises(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    with pytest.raises(ValueError, match="Missing label"):
        ThyroidDataset(manifest, image_root, "train", {})


def test_invalid_label_raises(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)

    with pytest.raises(ValueError, match="Invalid binary label"):
        ThyroidDataset(manifest, image_root, "train", {"patient_001": 2})


def test_missing_image_raises(tmp_path):
    manifest, image_root = create_dataset_files(tmp_path)
    (image_root / "train" / "images" / "image_001.png").unlink()

    with pytest.raises(FileNotFoundError):
        ThyroidDataset(manifest, image_root, "train", {"patient_001": 0})


def test_invalid_manifest_header_raises(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("patient_id,image_id\np1,a.png\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Manifest must contain"):
        ThyroidDataset(manifest, tmp_path, "train", {})

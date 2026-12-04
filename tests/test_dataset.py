import csv

import numpy as np
import pytest
import torch
from PIL import Image

from thyrovision.data.dataset import ThyroidDataset


def create_dataset_files(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()

    Image.fromarray(np.full((100, 150), 128, dtype=np.uint8)).save(
        image_root / "image_001.png"
    )

    Image.fromarray(np.full((120, 100), 200, dtype=np.uint8)).save(
        image_root / "image_002.png"
    )

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "patient_id", "image_id"])
        writer.writerow(["train", "patient_001", "image_001.png"])
        writer.writerow(["validation", "patient_002", "image_002.png"])

    return manifest, image_root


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
    assert image_id == "image_001.png"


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
    (image_root / "image_001.png").unlink()

    with pytest.raises(FileNotFoundError):
        ThyroidDataset(manifest, image_root, "train", {"patient_001": 0})


def test_invalid_manifest_header_raises(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("patient_id,image_id\np1,a.png\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Manifest must contain"):
        ThyroidDataset(manifest, tmp_path, "train", {})

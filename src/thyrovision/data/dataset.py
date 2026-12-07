from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import torch
from PIL import Image
from torch.utils.data import Dataset

from thyrovision.data.preprocessing import load_image, preprocess


class ThyroidDataset(Dataset):
    """Load preprocessed images from a split manifest."""

    VALID_SPLITS: ClassVar[set[str]] = {"train", "validation", "test"}

    def __init__(
        self,
        manifest_path: str | Path,
        image_root: str | Path,
        split: str,
        labels_by_patient: dict[str, int],
        augment: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        if split not in self.VALID_SPLITS:
            raise ValueError(f"Invalid split: {split}")

        self.split = split
        self.image_root = Path(image_root)
        self.labels_by_patient = labels_by_patient
        self.augment = augment
        self.samples: list[dict[str, str]] = []

        with Path(manifest_path).open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            required_columns = {"split", "patient_id", "image_id"}
            if reader.fieldnames is None or not required_columns.issubset(
                reader.fieldnames
            ):
                raise ValueError(
                    "Manifest must contain split, patient_id and image_id columns"
                )

            for row in reader:
                if row["split"] == split:
                    self.samples.append(row)

        if not self.samples:
            raise ValueError(f"Empty split: {split}")

        for sample in self.samples:
            patient_id = sample["patient_id"]
            if patient_id not in self.labels_by_patient:
                raise ValueError(f"Missing label for patient: {patient_id}")

            label = self.labels_by_patient[patient_id]
            if label not in (0, 1):
                raise ValueError(f"Invalid binary label for patient: {patient_id}")

            image_path = self._image_path(sample["image_id"])
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

    def _image_path(self, image_id: str) -> Path:
        """Resolve root/(test if split == 'test' else train)/images/<image_id>.png."""
        folder = "test" if self.split == "test" else "train"
        return self.image_root / folder / "images" / f"{image_id}.png"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        sample = self.samples[index]
        image_path = self._image_path(sample["image_id"])

        if self.augment is None:
            image = preprocess(image_path)
        else:
            image = preprocess(self.augment(load_image(image_path)))
        label = torch.tensor(
            self.labels_by_patient[sample["patient_id"]],
            dtype=torch.float32,
        )

        return image, label, sample["patient_id"], sample["image_id"]

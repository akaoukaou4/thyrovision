"""Read patient-level labels from the ThyroidXL folder layout.

Layout: <root>/<train|test>/labels_orig/<image_id>.json, one JSON per image with a
"label" string. Error messages carry counts only, never identifiers.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

# Verified on the real data: this mapping reproduces the published patient counts.
LABEL_MAP = {"lanhtinh": 0, "actinh": 1}  # benign, malignant
SPLITS = ("train", "test")
_NAME = re.compile(r"^(\d+)_([0-9A-Fa-f]+)_(\d+)$")


def read_patient_labels(
    dataset_root: Path, splits: tuple[str, ...] = SPLITS
) -> dict[str, int]:
    """Return {patient_id: 0 (benign) or 1 (malignant)} for the given splits.

    Default splits: train and test. The patient id is the first block of the file
    name, kept as a string.
    Files whose name does not match the image pattern are skipped.
    Raises ValueError on an unknown label, on a patient whose images carry
    different labels, or when no label file is found.
    """
    if not splits or set(splits) - set(SPLITS):
        raise ValueError(f"splits must be a non-empty subset of {SPLITS}")
    root = Path(dataset_root)
    found: dict[str, set[int]] = defaultdict(set)
    unknown = 0
    for split in splits:
        folder = root / split / "labels_orig"
        if not folder.is_dir():
            raise FileNotFoundError(f"missing folder: {split}/labels_orig")
        for path in sorted(folder.glob("*.json")):
            match = _NAME.match(path.stem)
            if match is None:
                continue
            label = json.loads(path.read_text(encoding="utf-8")).get("label")
            if not isinstance(label, str) or label not in LABEL_MAP:
                unknown += 1
                continue
            found[match.group(1)].add(LABEL_MAP[label])
    if unknown:
        raise ValueError(f"{unknown} file(s) with an unknown label")
    if not found:
        raise ValueError("no label file found")
    conflicting = sum(1 for labels in found.values() if len(labels) > 1)
    if conflicting:
        raise ValueError(f"{conflicting} patient(s) have conflicting labels")
    return {pid: next(iter(labels)) for pid, labels in found.items()}

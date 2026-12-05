"""Patient-level split and canonical manifest for ThyroidXL.

The manifest has columns split, patient_id, image_id. It never holds paths.
Its hash is the SHA-256 of the canonical CSV bytes (see canonical_bytes).
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

HEADER = ("split", "patient_id", "image_id")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Record:
    """One image of the official dataset. split is "train" or "test"."""

    split: str
    patient_id: str
    image_id: str
    label: int  # 0 benign, 1 malignant


def patient_labels(records: Iterable[Record]) -> dict[str, int]:
    """Return one label per patient; raise if a patient has conflicting labels."""
    seen: dict[str, set[int]] = defaultdict(set)
    for r in records:
        seen[r.patient_id].add(r.label)
    conflicting = sum(1 for v in seen.values() if len(v) > 1)
    if conflicting:
        raise ValueError(f"{conflicting} patient(s) have conflicting labels")
    return {pid: next(iter(v)) for pid, v in seen.items()}


def build_split(
    records: list[Record],
    remove_image_ids: Iterable[str] = (),
    val_fraction: float = 0.15,
    seed: int = 42,
) -> list[tuple[str, str, str]]:
    """Build manifest rows (split, patient_id, image_id).

    Order of operations: 1) remove the listed images from official train,
    2) draw the validation patients from the remaining train patients,
    stratified by patient label. Test is the official test, never touched.
    """
    if any(r.split not in ("train", "test") for r in records):
        raise ValueError("records must come from the official train or test split")
    train_all = [r for r in records if r.split == "train"]
    test = [r for r in records if r.split == "test"]

    shared = {r.patient_id for r in train_all} & {r.patient_id for r in test}
    if shared:
        raise ValueError(
            f"{len(shared)} patient(s) appear in both official train and test"
        )
    patient_labels(records)  # raises on conflicting labels

    removed = set(remove_image_ids)
    unknown = removed - {r.image_id for r in train_all}
    if unknown:
        raise ValueError(f"{len(unknown)} image(s) to remove are not in official train")
    train = [r for r in train_all if r.image_id not in removed]

    by_label: dict[int, list[str]] = defaultdict(list)
    for pid, lab in patient_labels(train).items():
        by_label[lab].append(pid)

    rng = random.Random(seed)
    val_patients: set[str] = set()
    for lab in sorted(by_label):
        ids = sorted(by_label[lab], key=lambda s: s.encode("utf-8"))
        rng.shuffle(ids)
        val_patients.update(ids[: int(len(ids) * val_fraction + 0.5)])

    rows = [
        (
            "validation" if r.patient_id in val_patients else "train",
            r.patient_id,
            r.image_id,
        )
        for r in train
    ]
    rows += [("test", r.patient_id, r.image_id) for r in test]
    return rows


def canonical_bytes(rows: Iterable[tuple[str, str, str]]) -> bytes:
    """UTF-8 (no BOM), fixed header, comma, QUOTE_MINIMAL, LF, NFC, sorted by UTF-8 bytes."""
    norm = [tuple(unicodedata.normalize("NFC", str(v)) for v in row) for row in rows]
    norm.sort(key=lambda row: tuple(v.encode("utf-8") for v in row))
    buf = io.StringIO(newline="")
    writer = csv.writer(
        buf, delimiter=",", quoting=csv.QUOTE_MINIMAL, lineterminator="\n"
    )
    writer.writerow(HEADER)
    writer.writerows(norm)
    return buf.getvalue().encode("utf-8")


def manifest_hash(rows: Iterable[tuple[str, str, str]]) -> str:
    return hashlib.sha256(canonical_bytes(rows)).hexdigest()


def write_manifest(rows: Iterable[tuple[str, str, str]], path: Path) -> str:
    """Write the canonical manifest (binary mode, so LF stays LF on Windows); return its hash."""
    data = canonical_bytes(rows)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def verify_manifest(
    path: Path, image_root: Path | None = None
) -> tuple[list[str], dict]:
    """Check a manifest file. Returns (errors, summary). Never reports identifiers."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ["file is not valid UTF-8"], {}
    parsed = list(csv.reader(io.StringIO(text, newline="")))
    if not parsed or tuple(parsed[0]) != HEADER:
        return ["header is not exactly split,patient_id,image_id"], {}

    errors: list[str] = []
    rows: list[tuple[str, str, str]] = []
    malformed = 0
    for row in parsed[1:]:
        if len(row) != 3 or not all(row):
            malformed += 1
        else:
            rows.append((row[0], row[1], row[2]))
    if malformed:
        errors.append(f"{malformed} malformed or empty row(s)")

    bad_split = sum(1 for r in rows if r[0] not in SPLITS)
    if bad_split:
        errors.append(f"{bad_split} row(s) with an unknown split name")

    patient_splits: dict[str, set[str]] = defaultdict(set)
    for split, pid, _ in rows:
        patient_splits[pid].add(split)
    shared = sum(1 for v in patient_splits.values() if len(v) > 1)
    if shared:
        errors.append(f"{shared} patient(s) appear in more than one split")

    image_counts = Counter(r[2] for r in rows)
    repeated = sum(1 for c in image_counts.values() if c > 1)
    if repeated:
        errors.append(f"{repeated} image(s) assigned more than once")

    if image_root is not None:
        root = Path(image_root)
        missing = 0
        for split, _, image_id in rows:
            folder = "test" if split == "test" else "train"
            if not (root / folder / "images" / f"{image_id}.png").is_file():
                missing += 1
        if missing:
            errors.append(f"{missing} listed image(s) not found on disk")

    if canonical_bytes(rows) != raw:
        errors.append("file is not in canonical form (order, NFC, LF or quoting)")

    summary = {
        "images": {s: sum(1 for r in rows if r[0] == s) for s in SPLITS},
        "patients": {
            s: sum(1 for v in patient_splits.values() if s in v) for s in SPLITS
        },
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return errors, summary

"""Check whether image size (width, height) alone predicts the label.

Reads only train and validation rows of the manifest. Sizes come from the PNG
header (no pixel decoding). The test split is never read. The output holds
counts and the AUROC only, never file names or patient ids.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from thyrovision.data.labels import LABEL_MAP
from thyrovision.data.split import verify_manifest
from thyrovision.postprocess import aggregate_by_patient

USED_SPLITS = ("train", "validation")


def read_rows(manifest: Path) -> list[tuple[str, str, str]]:
    """Return (split, patient_id, image_id) rows of train and validation only."""
    with Path(manifest).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header, already checked by verify_manifest
        return [tuple(r) for r in reader if r[0] in USED_SPLITS]


def image_label(root: Path, image_id: str) -> int:
    """Label of one train-folder image (validation images live there too)."""
    path = root / "train" / "labels_orig" / f"{image_id}.json"
    label = json.loads(path.read_text(encoding="utf-8")).get("label")
    if label not in LABEL_MAP:
        raise ValueError("a label file has an unknown label")
    return LABEL_MAP[label]


def image_size(root: Path, image_id: str) -> tuple[int, int]:
    """(width, height) from the file header only."""
    with Image.open(root / "train" / "images" / f"{image_id}.png") as im:
        return im.size


def features(root: Path, rows: list[tuple[str, str, str]]):
    X = np.array([image_size(root, r[2]) for r in rows], dtype=float)
    y = np.array([image_label(root, r[2]) for r in rows])
    pids = [r[1] for r in rows]
    return X, y, pids


def run(manifest: Path, root: Path) -> dict:
    errors, _ = verify_manifest(manifest, root)
    if errors:
        raise SystemExit("verify_manifest failed: " + "; ".join(errors))
    rows = read_rows(manifest)
    train = [r for r in rows if r[0] == "train"]
    val = [r for r in rows if r[0] == "validation"]
    X_tr, y_tr, pid_tr = features(root, train)
    X_va, y_va, pid_va = features(root, val)
    if len(set(y_tr)) < 2 or len(set(y_va)) < 2:
        raise ValueError("train and validation must each contain both classes")

    model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    probs = model.predict_proba(X_va)[:, 1]
    ids, mean_probs = aggregate_by_patient(pid_va, probs)
    patient_label = dict(zip(pid_va, y_va.tolist()))
    y_patient = [patient_label[str(p)] for p in ids]
    return {
        "train_images": len(train),
        "train_patients": len(set(pid_tr)),
        "val_images": len(val),
        "val_patients": len(set(pid_va)),
        "auroc": float(roc_auc_score(y_patient, mean_probs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    r = run(args.manifest, args.root)
    print("size-only check (width, height; LogisticRegression, max_iter=1000)")
    print(f"train: {r['train_images']} images, {r['train_patients']} patients")
    print(f"validation: {r['val_images']} images, {r['val_patients']} patients")
    print(f"patient-level validation AUROC: {r['auroc']:.3f} (chance = 0.5)")


if __name__ == "__main__":
    main()

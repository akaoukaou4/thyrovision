"""Shared evaluation: patient-level AUROC with bootstrap CI, sensitivity, specificity.

Numbers only. On validation the temperature is fitted, then the threshold is picked
on the calibrated probabilities. On test both are inputs and nothing is fitted.
The temperature is applied to the mean probability per patient before the threshold.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from thyrovision.data.dataset import ThyroidDataset
from thyrovision.data.labels import read_patient_labels
from thyrovision.data.split import verify_manifest
from thyrovision.models import build_model
from thyrovision.postprocess import aggregate_by_patient, apply_temperature
from thyrovision.training import load_checkpoint, predict

SEED = 42
N_BOOT = 1000
ECE_BINS = 10
TEMPERATURE_RANGE = (0.05, 20.0)
REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTION_FILES = (
    "predictions_private.csv",
    "predictions_anon.csv",
    "predictions_meta.json",
)


def check_mode(
    split: str,
    final: bool,
    threshold: float | None,
    temperature: float | None = None,
) -> None:
    """Refuse every use of the test split that is not the single final run."""
    if split not in ("validation", "test"):
        raise SystemExit("split must be validation or test")
    if split == "test" and not final:
        raise SystemExit("the test split is refused without --final")
    if final and split != "test":
        raise SystemExit("--final is only for the test split")
    if final and threshold is None:
        raise SystemExit("--final needs --threshold (fitted on validation)")
    if not final and threshold is not None:
        raise SystemExit("--threshold is only for --final")
    if not final and temperature is not None:
        raise SystemExit(
            "--temperature is only for --final (on validation it is fitted)"
        )


def check_out_path(out: Path | None) -> None:
    """Refuse a reused or unusable --out before any model runs."""
    if out is None:
        return
    if out.exists():
        raise SystemExit("--out already exists: use a new file")
    if not out.parent.exists():
        raise SystemExit("--out folder does not exist")


def check_manifest(manifest: Path, dataset_root: Path, expected_sha256: str) -> dict:
    """Refuse to continue on any manifest error or on a different sha256."""
    errors, summary = verify_manifest(manifest, dataset_root)
    if errors:
        raise SystemExit("verify_manifest failed: " + "; ".join(errors))
    if summary["sha256"] != expected_sha256.strip().lower():
        raise SystemExit("manifest sha256 differs from --manifest-sha256")
    return summary


def patient_table(
    patient_ids: list[str], probs: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean probability and label per patient, in the order of sorted patient ids."""
    ids, mean_probs = aggregate_by_patient(patient_ids, probs)
    by_patient: dict[str, float] = {}
    for patient_id, label in zip(patient_ids, labels.tolist(), strict=True):
        if by_patient.setdefault(patient_id, label) != label:
            raise ValueError("A patient has images with different labels")
    patient_labels = np.array([by_patient[i] for i in ids])
    if len(set(patient_labels.tolist())) < 2:
        raise ValueError("Both classes are needed among patients")
    return np.asarray(mean_probs), patient_labels


def fit_temperature(split: str, y: np.ndarray, p: np.ndarray) -> float:
    """Temperature that minimizes the log-loss of the per-patient mean probability.

    Validation only. The search is over log(T) in TEMPERATURE_RANGE (golden section):
    on perfectly separable data T goes to the lower bound.
    """
    if split != "validation":
        raise SystemExit("the temperature is never fitted on test")

    def loss(temperature: float) -> float:
        q = np.clip(apply_temperature(p, temperature), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    low, high = np.log(TEMPERATURE_RANGE[0]), np.log(TEMPERATURE_RANGE[1])
    ratio = (np.sqrt(5) - 1) / 2
    c = high - ratio * (high - low)
    d = low + ratio * (high - low)
    loss_c, loss_d = loss(float(np.exp(c))), loss(float(np.exp(d)))
    for _ in range(60):
        if loss_c < loss_d:
            high, d, loss_d = d, c, loss_c
            c = high - ratio * (high - low)
            loss_c = loss(float(np.exp(c)))
        else:
            low, c, loss_c = c, d, loss_d
            d = low + ratio * (high - low)
            loss_d = loss(float(np.exp(d)))
    return float(np.exp((low + high) / 2))


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximizes sensitivity + specificity (Youden's J)."""
    fpr, tpr, thresholds = roc_curve(y, p)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def sensitivity_specificity(
    y: np.ndarray, p: np.ndarray, threshold: float
) -> tuple[float, float]:
    """Sensitivity and specificity at a threshold (positive = malignant = 1)."""
    predicted = p >= threshold
    positive = y == 1
    return float(predicted[positive].mean()), float((~predicted[~positive]).mean())


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared difference between probability and label."""
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS
) -> float:
    """Binned calibration error: equal-width bins, weighted by the share of patients."""
    index = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def bootstrap_auroc_ci(
    y: np.ndarray, p: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    """95% percentile interval, resampling patients. Single-class resamples are skipped."""
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(roc_auc_score(y[idx], p[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_metric_ci(
    y: np.ndarray, p: np.ndarray, metric, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    """95% percentile interval of a point metric, resampling patients."""
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        values.append(metric(y[idx], p[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def summarize(
    split: str,
    patient_ids: list[str],
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
    temperature: float | None = None,
    fit_calibration: bool = False,
) -> dict:
    """Patient-level numbers.

    fit_calibration=True (validation only): fit T, apply it, then pick the threshold
    on the calibrated values. On test the threshold is given and nothing is fitted.
    """
    if split == "test" and threshold is None:
        raise SystemExit("the threshold is never picked on test")
    if fit_calibration and temperature is not None:
        raise SystemExit("give a temperature or fit it, not both")
    p, y = patient_table(patient_ids, probs, labels)
    if fit_calibration:
        temperature = fit_temperature(split, y, p)
        temperature_source = "fitted_on_validation"
    elif temperature is not None:
        temperature_source = "given"
    else:
        temperature_source = "none"
    if temperature is not None:
        p = apply_temperature(p, temperature)
    threshold_source = "given"
    if threshold is None:
        threshold = youden_threshold(y, p)
        threshold_source = "fitted_on_validation"
    sensitivity, specificity = sensitivity_specificity(y, p, threshold)
    low, high = bootstrap_auroc_ci(y, p)
    return {
        "split": split,
        "patients": len(y),
        "images": len(patient_ids),
        "auroc": float(roc_auc_score(y, p)),
        "auroc_ci95": [low, high],
        "n_boot": N_BOOT,
        "seed": SEED,
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "temperature": None if temperature is None else float(temperature),
        "temperature_source": temperature_source,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": brier_score(y, p),
        "brier_ci95": list(bootstrap_metric_ci(y, p, brier_score)),
        "ece_10_bins": expected_calibration_error(y, p),
        "ece_10_bins_ci95": list(bootstrap_metric_ci(y, p, expected_calibration_error)),
    }


def check_save_dir(save_dir: Path | None, split: str, final: bool) -> None:
    """Refuse an unsafe --save-predictions before any model runs."""
    if save_dir is None:
        return
    if split == "test":
        raise SystemExit("--save-predictions is refused on the test split")
    if final:
        raise SystemExit("--save-predictions is refused with --final")
    folder = save_dir.resolve()
    if folder.is_relative_to(REPO_ROOT):
        raise SystemExit("--save-predictions folder is inside the repository")
    if not folder.is_dir():
        raise SystemExit("--save-predictions folder does not exist")
    for name in PREDICTION_FILES:
        if (folder / name).exists():
            raise SystemExit(f"{name} already exists: never overwritten")


def prediction_rows(
    patient_ids: list[str],
    probs: np.ndarray,
    labels: np.ndarray,
    temperature: float | None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Patient ids, labels and calibrated mean probabilities: what the metrics use."""
    ids, _ = aggregate_by_patient(patient_ids, probs)
    p, y = patient_table(patient_ids, probs, labels)
    if temperature is not None:
        p = apply_temperature(p, temperature)
    return list(ids), y, p


def write_predictions(
    save_dir: Path,
    patient_ids: list[str],
    probs: np.ndarray,
    labels: np.ndarray,
    result: dict,
) -> None:
    """Write the 3 prediction files. The private one holds patient ids: never commit."""
    ids, y, p = prediction_rows(patient_ids, probs, labels, result["temperature"])
    rows = [
        (i, int(label), float(q))
        for i, label, q in zip(ids, y.tolist(), p.tolist(), strict=True)
    ]
    with open(save_dir / PREDICTION_FILES[0], "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["patient_id", "label", "probability"])
        writer.writerows(rows)
    order = np.random.default_rng(SEED).permutation(len(rows))
    with open(save_dir / PREDICTION_FILES[1], "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["label", "probability"])
        writer.writerows((rows[i][1], rows[i][2]) for i in order)
    keys = (
        "model",
        "checkpoint_epoch",
        "temperature",
        "threshold",
        "manifest_sha256",
        "split",
    )
    with open(save_dir / PREDICTION_FILES[2], "x", encoding="utf-8") as f:
        json.dump({k: result[k] for k in keys}, f, indent=2)
        f.write("\n")


def evaluate_checkpoint(
    model_name: str,
    checkpoint: Path,
    dataset_root: Path,
    manifest: Path,
    manifest_sha256: str,
    split: str = "validation",
    final: bool = False,
    threshold: float | None = None,
    temperature: float | None = None,
    device: str = "cpu",
    num_workers: int = 0,
    batch_size: int = 32,
    save_predictions: Path | None = None,
) -> dict:
    """Run one checkpoint over one split and return numbers only."""
    check_mode(split, final, threshold, temperature)
    check_save_dir(save_predictions, split, final)
    summary = check_manifest(manifest, dataset_root, manifest_sha256)
    labels = read_patient_labels(
        dataset_root, splits=("test",) if split == "test" else ("train",)
    )
    dataset = ThyroidDataset(manifest, dataset_root, split, labels)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
    )
    model = build_model(model_name, pretrained=False)
    state = load_checkpoint(checkpoint)
    model.load_state_dict(state["model"])
    model.to(device)
    patient_ids, probs, image_labels = predict(model, loader, device=device)
    result = summarize(
        split,
        patient_ids,
        probs,
        image_labels,
        threshold,
        temperature,
        fit_calibration=(split == "validation"),
    )
    result.update(
        {
            "model": model_name,
            "checkpoint_epoch": int(state["epoch"]),
            "manifest_sha256": summary["sha256"],
        }
    )
    if save_predictions is not None:
        write_predictions(save_predictions, patient_ids, probs, image_labels, result)
    return result

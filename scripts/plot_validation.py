"""Plots and a threshold table from the anonymous validation predictions.

Reads predictions_anon.csv (columns label,probability) and predictions_meta.json,
both written by evaluate.py --save-predictions. Validation only. A file that has a
patient_id column is refused. Writes PNG figures and a table into a NEW folder.
No patient data is read or written.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

HEADER = ["label", "probability"]
GRID = [round(0.1 * k, 1) for k in range(1, 10)]
N_BINS = 10
SEED = 42
BENIGN, MALIGNANT = "#3b82f6", "#f97316"


def read_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Labels and probabilities from the anonymous file. Refuses anything else."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != HEADER:
        raise SystemExit(
            "expected the anonymous file with the columns label,probability "
            "(a file with patient_id is refused)"
        )
    labels, probs = [], []
    for row in rows[1:]:
        if len(row) != 2:
            raise SystemExit("malformed row in the predictions file")
        label, prob = float(row[0]), float(row[1])
        if label not in (0.0, 1.0):
            raise SystemExit("label must be 0 or 1")
        if not (math.isfinite(prob) and 0.0 <= prob <= 1.0):
            raise SystemExit("probability must be a number between 0 and 1")
        labels.append(label)
        probs.append(prob)
    y, p = np.array(labels), np.array(probs)
    if len(set(y.tolist())) < 2:
        raise SystemExit("both classes are needed")
    return y, p


def threshold_rows(y: np.ndarray, p: np.ndarray, fixed: float | None) -> list[dict]:
    """Counts, sensitivity and specificity at each threshold (positive = p >= t)."""
    thresholds = [(t, "") for t in GRID]
    if fixed is not None:
        thresholds.append((fixed, "fixed value"))
    rows = []
    for t, note in sorted(thresholds):
        predicted = p >= t
        positive = y == 1
        tp = int((predicted & positive).sum())
        fn = int((~predicted & positive).sum())
        fp = int((predicted & ~positive).sum())
        tn = int((~predicted & ~positive).sum())
        rows.append(
            {
                "threshold": float(t),
                "sensitivity": tp / (tp + fn),
                "specificity": tn / (tn + fp),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "note": note,
            }
        )
    return rows


def reliability_bins(
    y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean probability, share of malignant and patient count per equal-width bin."""
    index = np.minimum((p * n_bins).astype(int), n_bins - 1)
    mean_p, frac, count = [], [], []
    for b in range(n_bins):
        mask = index == b
        if mask.any():
            mean_p.append(p[mask].mean())
            frac.append(y[mask].mean())
            count.append(int(mask.sum()))
    return np.array(mean_p), np.array(frac), np.array(count)


def plot_score_dots(y, p, threshold, title, path) -> None:
    """One dot per patient at its probability: benign row and malignant row."""
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for label, color, name in ((0, BENIGN, "benign"), (1, MALIGNANT, "malignant")):
        x = p[y == label]
        ax.scatter(
            x,
            label + rng.uniform(-0.28, 0.28, len(x)),
            s=14,
            alpha=0.5,
            color=color,
            label=f"{name} (n={len(x)})",
            linewidths=0,
        )
    if threshold is not None:
        ax.axvline(
            threshold,
            color="black",
            lw=1.5,
            ls="--",
            label=f"threshold {threshold:.3f}",
        )
    ax.set_yticks([0, 1], ["actual benign", "actual malignant"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("calibrated probability of malignant (one dot = one patient)")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roc(y, p, threshold, title, path) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color=MALIGNANT, lw=2, label=f"AUROC {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", label="chance")
    if threshold is not None:
        predicted = p >= threshold
        sens = float(predicted[y == 1].mean())
        spec = float((~predicted[y == 0]).mean())
        ax.scatter(
            [1 - spec],
            [sens],
            color="black",
            zorder=3,
            label=f"threshold {threshold:.3f}",
        )
    ax.set_xlabel("false positive rate (1 - specificity)")
    ax.set_ylabel("sensitivity")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_reliability(y, p, title, path) -> None:
    mean_p, frac, count = reliability_bins(y, p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", ls=":", label="perfect")
    ax.plot(mean_p, frac, color=MALIGNANT, lw=1.5)
    ax.scatter(mean_p, frac, s=20 + 6 * np.sqrt(count), color=MALIGNANT, zorder=3)
    for x, f, c in zip(mean_p, frac, count, strict=True):
        ax.annotate(
            str(c), (x, f), textcoords="offset points", xytext=(6, -10), fontsize=8
        )
    ax.set_xlabel("mean predicted probability (10 equal-width bins)")
    ax.set_ylabel("share of malignant patients")
    ax.set_title(title, fontsize=9)
    ax.text(
        0.98,
        0.04,
        "numbers = patients per bin",
        ha="right",
        fontsize=8,
        transform=ax.transAxes,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_table(rows: list[dict], path: Path) -> str:
    """Write the CSV and return the same table as text."""
    fields = ["threshold", "sensitivity", "specificity", "tp", "fp", "fn", "tn", "note"]
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["threshold | sensitivity | specificity |  TP |  FP |  FN |  TN | note"]
    for r in rows:
        lines.append(
            f"{r['threshold']:9.3f} | {r['sensitivity']:11.3f} | "
            f"{r['specificity']:11.3f} | {r['tp']:3d} | {r['fp']:3d} | "
            f"{r['fn']:3d} | {r['tn']:3d} | {r['note']}"
        )
    return "\n".join(lines)


def run(predictions: Path, meta_path: Path, out_dir: Path) -> str:
    """Make the figures and the table. Validation only; the folder must be new."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if meta.get("split") != "validation":
        raise SystemExit("this script is for validation predictions only")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit("--out already exists: use a new folder")
    if not out_dir.parent.exists():
        raise SystemExit("--out parent folder does not exist")
    y, p = read_predictions(predictions)
    threshold = meta.get("threshold")
    name = f"{meta.get('model', 'model')} (validation, {len(y)} patients)"
    out_dir.mkdir()
    plot_score_dots(y, p, threshold, f"Score dots: {name}", out_dir / "score_dots.png")
    plot_roc(y, p, threshold, f"ROC: {name}", out_dir / "roc.png")
    plot_reliability(y, p, f"Reliability: {name}", out_dir / "reliability.png")
    return write_table(threshold_rows(y, p, threshold), out_dir / "threshold_table.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.predictions, args.meta, args.out))


if __name__ == "__main__":
    main()

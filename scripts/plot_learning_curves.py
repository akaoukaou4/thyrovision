"""Plot per-epoch training loss and validation AUROC from checkpoints.

Reads state["history"] of a checkpoint (keys: epoch, stage, train_loss,
val_auroc). No dataset, no GPU. Writes one PNG per model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def load_history(path: Path) -> list[dict]:
    """Return state["history"] from a checkpoint (own checkpoints only)."""
    state = torch.load(path, map_location="cpu", weights_only=False)["state"]
    history = state.get("history")
    if not history:
        raise ValueError("checkpoint has no history")
    return history


def summarize(history: list[dict]) -> dict:
    """Best epoch (max val_auroc) and first fine-tune epoch."""
    best = max(history, key=lambda e: e["val_auroc"])
    finetune = [e["epoch"] for e in history if e["stage"] == "finetune"]
    return {
        "epochs": len(history),
        "best_epoch": best["epoch"],
        "best_auroc": float(best["val_auroc"]),
        "first_finetune": min(finetune) if finetune else None,
    }


def plot(history: list[dict], title: str, out: Path) -> dict:
    info = summarize(history)
    epochs = [e["epoch"] for e in history]
    fig, (ax_loss, ax_auc) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(epochs, [e["train_loss"] for e in history], marker="o")
    ax_loss.set_ylabel("training loss")
    ax_auc.plot(epochs, [e["val_auroc"] for e in history], marker="o")
    ax_auc.set_ylabel("validation AUROC (patient level)")
    ax_auc.axvline(info["best_epoch"], color="green", linestyle=":", label="best epoch")
    for ax in (ax_loss, ax_auc):
        ax.set_xlabel("epoch")
        if info["first_finetune"] is not None:
            ax.axvline(
                info["first_finetune"] - 0.5,
                color="red",
                linestyle="--",
                label="head-only to fine-tune",
            )
        ax.grid(alpha=0.3)
    ax_auc.legend(loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efficientnet", type=Path, required=True)
    parser.add_argument("--resnet", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, ckpt in (
        ("efficientnet_b0", args.efficientnet),
        ("resnet50", args.resnet),
    ):
        out = args.out_dir / f"learning_curves_{name}.png"
        info = plot(load_history(ckpt), name, out)
        print(
            f"{name}: {info['epochs']} epochs, best epoch {info['best_epoch']} "
            f"(val AUROC {info['best_auroc']:.4f}), "
            f"first fine-tune epoch {info['first_finetune']}"
        )


if __name__ == "__main__":
    main()

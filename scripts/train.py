"""Training entry point: synthetic smoke run (--smoke) or real-data run."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import math
import platform
import tempfile
import time
from pathlib import Path
from typing import ClassVar

import torch
from torch.utils.data import DataLoader, Dataset

from thyrovision.config import ExperimentConfig, load_config
from thyrovision.data.augmentation import build_train_augmentation
from thyrovision.data.dataset import ThyroidDataset
from thyrovision.data.labels import read_patient_labels
from thyrovision.data.split import verify_manifest
from thyrovision.models import build_model
from thyrovision.training import (
    apply_overrides,
    feature_extractor,
    fit,
    fit_baseline,
    set_seed,
)


class SyntheticImages(Dataset):
    """Four random 224x224 images, four patients, both classes. No real data."""

    patients: ClassVar[list[str]] = ["p0", "p1", "p2", "p3"]
    labels: ClassVar[list[int]] = [1, 0, 1, 0]

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(4, 3, 224, 224, generator=generator)

    def __len__(self) -> int:
        return 4

    def __getitem__(self, i: int):
        label = torch.tensor(float(self.labels[i]))
        return self.x[i], label, self.patients[i], f"i{i}"


def smoke_deep(cfg: ExperimentConfig, device: str = "cpu") -> None:
    cfg = apply_overrides(cfg, num_workers=0, max_epochs=2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs: dict[str, list[dict]] = {}
        for name, resume in (
            ("full", None),
            ("resumed", root / "full" / "epoch_001.pt"),
        ):
            set_seed(cfg.seed)
            model = build_model(cfg.model, pretrained=False)
            data = SyntheticImages()
            train = DataLoader(data, batch_size=2, shuffle=False)
            val = DataLoader(data, batch_size=2)
            runs[name] = fit(
                model,
                train,
                val,
                cfg,
                root / name,
                head_epochs=1,
                resume_from=resume,
                device=device,
            )
            for row in runs[name]:
                print(name, row)
        full, resumed = runs["full"], runs["resumed"]
        same_epochs = [r["epoch"] for r in full] == [r["epoch"] for r in resumed]
        same_loss = math.isclose(
            full[-1]["train_loss"], resumed[-1]["train_loss"], abs_tol=1e-4
        )
        if not (same_epochs and same_loss):
            raise SystemExit("Resume check FAILED")
        print("train_loss (last epoch):", full[-1]["train_loss"])
        print("Resume check OK")


def smoke_baseline(cfg: ExperimentConfig, device: str = "cpu") -> None:
    set_seed(cfg.seed)
    data = SyntheticImages()
    loader = DataLoader(data, batch_size=2, shuffle=False)
    extractor = feature_extractor(pretrained=False)
    _, metrics = fit_baseline(extractor, loader, loader, cfg, device=device)
    print("train_log_loss:", metrics["train_log_loss"])
    print("val_auroc:", metrics["val_auroc"])
    print("Baseline smoke OK (no checkpoint resume for logistic regression)")


LIBRARIES = ("torch", "torchvision", "numpy", "scikit-learn", "pillow", "pyyaml")


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def check_manifest(manifest: Path, dataset_root: Path, expected_sha256: str) -> dict:
    """Refuse to continue on any manifest error or on a different sha256."""
    errors, summary = verify_manifest(manifest, dataset_root)
    if errors:
        raise SystemExit("verify_manifest failed: " + "; ".join(errors))
    if summary["sha256"] != expected_sha256.strip().lower():
        raise SystemExit("manifest sha256 differs from --manifest-sha256")
    return summary


def real_run(args: argparse.Namespace, cfg: ExperimentConfig) -> None:
    """Train on the train split, validate on the validation split. Never test."""
    manifest = Path(args.manifest)
    root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    if (out_dir / "run_summary.json").exists():
        raise SystemExit("out-dir already holds a run_summary.json: use a new folder")
    summary = check_manifest(manifest, root, args.manifest_sha256)
    print("verify_manifest: OK, sha256 matches")

    cfg = apply_overrides(cfg, num_workers=args.num_workers, max_epochs=args.max_epochs)
    labels = read_patient_labels(root, splits=("train",))
    deep = cfg.model != "logistic_regression"
    augment = build_train_augmentation() if deep else None
    train_set = ThyroidDataset(manifest, root, "train", labels, augment=augment)
    val_set = ThyroidDataset(manifest, root, "validation", labels)

    use_cuda = args.device.startswith("cuda")
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=deep,
        generator=torch.Generator().manual_seed(cfg.seed),
        num_workers=cfg.num_workers,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=use_cuda,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if deep:
        model = build_model(cfg.model, pretrained=True)
        history = fit(
            model,
            train_loader,
            val_loader,
            cfg,
            out_dir,
            head_epochs=args.head_epochs,
            resume_from=args.resume_from,
            device=args.device,
        )
        bests = sorted(p.name for p in out_dir.glob("best_epoch_*.pt"))
        best_checkpoint = bests[-1] if bests else None
    else:
        extractor = feature_extractor(pretrained=True)
        _, metrics = fit_baseline(
            extractor, train_loader, val_loader, cfg, device=args.device
        )
        history = [metrics]
        best_checkpoint = None
    seconds = time.perf_counter() - start

    peak_mb = torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None
    result = {
        "config": dataclasses.asdict(cfg),
        "seed": cfg.seed,
        "dataset_revision": args.dataset_revision,
        "manifest_sha256": summary["sha256"],
        "manifest_counts": {
            "images": summary["images"],
            "patients": summary["patients"],
        },
        "head_epochs": args.head_epochs,
        "device": args.device,
        "history": history,
        "best_checkpoint": best_checkpoint,
        "train_images": len(train_set),
        "validation_images": len(val_set),
        "total_seconds": round(seconds, 1),
        "peak_gpu_memory_mb": None if peak_mb is None else round(peak_mb, 1),
        "library_versions": library_versions(),
    }
    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(result, indent=2, default=float), encoding="utf-8"
    )
    print("run_summary.json written")
    print("total_seconds:", result["total_seconds"])
    print("history:", history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    parser.add_argument("--dataset-root")
    parser.add_argument("--manifest")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--out-dir")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--head-epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resume-from")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is not available on this machine")
    cfg = load_config(args.config)
    if args.smoke:
        if cfg.model == "logistic_regression":
            smoke_baseline(cfg, args.device)
        else:
            smoke_deep(cfg, args.device)
        return
    required = (
        "dataset_root",
        "manifest",
        "manifest_sha256",
        "dataset_revision",
        "out_dir",
    )
    missing = [f"--{n.replace('_', '-')}" for n in required if getattr(args, n) is None]
    if missing:
        parser.error("real mode needs " + ", ".join(missing))
    real_run(args, cfg)


if __name__ == "__main__":
    main()

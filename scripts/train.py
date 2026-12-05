"""Training entry point. Only the synthetic smoke run is implemented for now."""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path
from typing import ClassVar

import torch
from torch.utils.data import DataLoader, Dataset

from thyrovision.config import ExperimentConfig, load_config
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("only --smoke is implemented (no real-data training yet)")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is not available on this machine")
    cfg = load_config(args.config)
    if cfg.model == "logistic_regression":
        smoke_baseline(cfg, args.device)
    else:
        smoke_deep(cfg, args.device)


if __name__ == "__main__":
    main()

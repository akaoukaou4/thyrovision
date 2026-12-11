"""Evaluate a checkpoint on validation, or once on test with --final."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from thyrovision.evaluation import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["resnet50", "efficientnet_b0"]
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()

    result = evaluate_checkpoint(
        args.model,
        Path(args.checkpoint),
        Path(args.dataset_root),
        Path(args.manifest),
        args.manifest_sha256,
        split=args.split,
        final=args.final,
        threshold=args.threshold,
        temperature=args.temperature,
        device=args.device,
        num_workers=args.num_workers,
    )
    if args.out:
        out = Path(args.out)
        if out.exists():
            raise SystemExit("--out already exists: use a new file")
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Verify a split manifest. Prints aggregate counts and the hash, never identifiers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from thyrovision.data.split import SPLITS, verify_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--image-root", type=Path, default=None)
    args = parser.parse_args(argv)

    errors, summary = verify_manifest(args.manifest, args.image_root)
    if summary:
        for split in SPLITS:
            print(
                f"{split}: {summary['images'][split]} images, "
                f"{summary['patients'][split]} patients"
            )
        print(f"sha256: {summary['sha256']}")
    for err in errors:
        print(f"FAIL: {err}")
    print("verify_split: FAILED" if errors else "verify_split: OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

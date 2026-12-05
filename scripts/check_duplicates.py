"""Compare every train image with every test image (64-bit pHash).

Prints counts only. The pair list and the removal list go to a private folder
outside the repository, never to GitHub.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from thyrovision.data.duplicates import (
    count_at,
    ensure_outside_repo,
    find_pairs,
    hash_folder,
)

REMOVE_AT = 7
REPORT_AT = 10


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    ensure_outside_repo(args.out_dir, repo_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_names, train_hashes = hash_folder(args.dataset_root / "train" / "images")
    test_names, test_hashes = hash_folder(args.dataset_root / "test" / "images")
    print(f"images hashed: train {len(train_names)} | test {len(test_names)}")

    pairs = find_pairs(train_hashes, test_hashes, REPORT_AT)
    for threshold in (0, REMOVE_AT, REPORT_AT):
        n, n_train, n_test = count_at(pairs, threshold)
        print(
            f"distance <= {threshold}: pairs {n} | "
            f"distinct train images {n_train} | distinct test images {n_test}"
        )

    with open(args.out_dir / "dup_pairs_PRIVATE.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_image", "train_image", "distance"])
        for i, j, d in sorted(pairs, key=lambda p: p[2]):
            writer.writerow([test_names[i], train_names[j], d])
    remove = sorted({train_names[j] for _, j, d in pairs if d <= REMOVE_AT})
    (args.out_dir / "train_remove_PRIVATE.txt").write_text(
        "".join(name + "\n" for name in remove), encoding="utf-8"
    )
    print("private files written outside the repository")
    return 0


if __name__ == "__main__":
    sys.exit(main())

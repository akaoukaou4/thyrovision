"""Near-duplicate check between official train and test (perceptual hash).

imagehash is a dev dependency, so it is imported lazily inside phash_int.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_NAME = re.compile(r"^(\d+)_([0-9A-Fa-f]+)_(\d+)$")


def phash_int(path: Path) -> int:
    """64-bit perceptual hash of one image, as an unsigned integer."""
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        h = imagehash.phash(im)
    return int.from_bytes(np.packbits(h.hash.flatten()).tobytes(), "big")


def hash_folder(folder: Path) -> tuple[list[str], np.ndarray]:
    """Hash every image whose name matches the dataset pattern, sorted by name."""
    names: list[str] = []
    values: list[int] = []
    for path in sorted(Path(folder).glob("*.png")):
        if _NAME.match(path.stem):
            names.append(path.stem)
            values.append(phash_int(path))
    return names, np.array(values, dtype=np.uint64)


def find_pairs(
    train: np.ndarray, test: np.ndarray, max_distance: int = 10
) -> list[tuple[int, int, int]]:
    """All (test_index, train_index, hamming_distance) with distance <= max_distance."""
    pairs: list[tuple[int, int, int]] = []
    for i, h in enumerate(test):
        dist = np.bitwise_count(train ^ h)
        for j in np.nonzero(dist <= max_distance)[0]:
            pairs.append((i, int(j), int(dist[j])))
    return pairs


def count_at(pairs: list[tuple[int, int, int]], threshold: int) -> tuple[int, int, int]:
    """(pairs, distinct train images, distinct test images) at distance <= threshold."""
    sel = [p for p in pairs if p[2] <= threshold]
    return len(sel), len({p[1] for p in sel}), len({p[0] for p in sel})


def ensure_outside_repo(path: Path, repo_root: Path) -> None:
    """Refuse to write private files inside the repository."""
    resolved = Path(path).resolve()
    root = Path(repo_root).resolve()
    if resolved == root or root in resolved.parents:
        raise ValueError("output folder must be outside the repository")

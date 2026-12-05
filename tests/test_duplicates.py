import numpy as np
import pytest
from PIL import Image

from thyrovision.data.duplicates import (
    count_at,
    ensure_outside_repo,
    find_pairs,
    hash_folder,
)


def test_find_pairs_uses_hamming_distance():
    train = np.array([0b0, (1 << 12) - 1, 0b111], dtype=np.uint64)
    test = np.array([0b0], dtype=np.uint64)
    pairs = find_pairs(train, test, max_distance=10)
    assert sorted((j, d) for _, j, d in pairs) == [(0, 0), (2, 3)]  # 12 bits is too far


def test_count_at_thresholds():
    pairs = [(0, 0, 0), (1, 1, 6), (1, 2, 9)]
    assert count_at(pairs, 7) == (2, 2, 2)
    assert count_at(pairs, 10) == (3, 3, 2)


def write_png(folder, name, array):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").save(folder / f"{name}.png")


def test_hash_folder_detects_copy_and_ignores_unrelated(tmp_path):
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    b = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    write_png(tmp_path / "train", "00000001_AAAA0001_0", a)
    write_png(tmp_path / "train", "00000002_BBBB0001_0", b)
    write_png(tmp_path / "test", "00000003_CCCC0001_0", a)  # copy of a
    write_png(tmp_path / "test", "not_an_image_name", b)  # skipped
    train_names, train_hashes = hash_folder(tmp_path / "train")
    test_names, test_hashes = hash_folder(tmp_path / "test")
    assert len(test_names) == 1
    pairs = find_pairs(train_hashes, test_hashes, max_distance=10)
    assert [(train_names[j], d) for _, j, d in pairs] == [("00000001_AAAA0001_0", 0)]


def test_output_folder_must_be_outside_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    ensure_outside_repo(tmp_path / "private", repo)  # fine
    with pytest.raises(ValueError):
        ensure_outside_repo(repo / "private", repo)

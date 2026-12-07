import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from thyrovision.data.augmentation import build_train_augmentation
from thyrovision.data.dataset import ThyroidDataset


def _make_dataset(tmp_path, augment):
    images = tmp_path / "train" / "images"
    images.mkdir(parents=True, exist_ok=True)
    gradient = np.tile(np.arange(0, 256, 4, dtype=np.uint8), (48, 1))
    Image.fromarray(gradient).save(images / "1_aa_0.png")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("split,patient_id,image_id\ntrain,1,1_aa_0\n", encoding="utf-8")
    return ThyroidDataset(manifest, tmp_path, "train", {"1": 0}, augment=augment)


def test_no_vertical_flip():
    transforms = build_train_augmentation().transforms
    assert not any(isinstance(t, v2.RandomVerticalFlip) for t in transforms)


def test_augmentation_returns_pil_image_of_same_size():
    img = Image.new("RGB", (64, 48), (120, 120, 120))
    out = build_train_augmentation()(img)
    assert isinstance(out, Image.Image)
    assert out.size == img.size


def test_dataset_default_is_unchanged_and_augment_is_applied(tmp_path):
    plain = _make_dataset(tmp_path, None)[0][0]
    same = _make_dataset(tmp_path, lambda img: img)[0][0]
    flipped = _make_dataset(tmp_path, lambda img: img.transpose(Image.FLIP_LEFT_RIGHT))[
        0
    ][0]
    assert torch.equal(plain, same)
    assert not torch.equal(plain, flipped)

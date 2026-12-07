"""Training-only augmentation (PIL image in, PIL image out).

Never used for validation, test, inference or smoke runs. No vertical flip.
"""

from __future__ import annotations

from torchvision.transforms import v2


def build_train_augmentation() -> v2.Compose:
    return v2.Compose(
        [
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomAffine(
                degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=0
            ),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    )

# ThyroVision AI

Educational deep-learning project comparing ResNet50 and EfficientNet-B0 for thyroid ultrasound classification (benign vs malignant) on ThyroidXL, against a logistic-regression baseline.
Research prototype, not a diagnostic tool. No clinical claims.

- Plan and specs: `docs/ROADMAP.md`. Decisions: `docs/DECISIONS.md`. Dataset facts: `docs/data_card.md`.
- Setup: `uv sync --locked`. Check command: `uv run python scripts/check.py`.
- The dataset is gated (Hugging Face `VNPT-AI/ThyroidXL`) and is not in this repository. No images, split manifests, checkpoints or patient data are committed.
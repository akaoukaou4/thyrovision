# ThyroVision AI

Educational deep-learning project comparing ResNet50 and EfficientNet-B0 for thyroid ultrasound classification (benign vs malignant) on ThyroidXL, against a logistic-regression baseline.
Research prototype, not a diagnostic tool. No clinical claims.

- Plan and specs: `docs/ROADMAP.md`. Decisions: `docs/DECISIONS.md`. Dataset facts: `docs/data_card.md`.
- Setup: `uv sync --locked`. Check command: `uv run python scripts/check.py`.
- The dataset is gated (Hugging Face `VNPT-AI/ThyroidXL`) and is not in this repository. No images, split manifests, checkpoints or patient data are committed.

## Run the app (Docker)

The app is an educational prototype, not a diagnostic tool. The image contains no data and no checkpoint.

Build:

    docker build -t thyrovision:dev .

Run with a checkpoint mounted read-only (PowerShell, one line; replace the path):

    docker run -d --name tv -p 127.0.0.1:7860:7860 -v "C:\path\to\model.pt:/models/model.pt:ro" -e THYROVISION_MODEL=efficientnet_b0 -e THYROVISION_CHECKPOINT=/models/model.pt thyrovision:dev

Then open http://127.0.0.1:7860. The first start can take up to a minute (check with `docker logs tv`). Stop it with `docker rm -f tv`.

- `THYROVISION_MODEL`: `resnet50` (default) or `efficientnet_b0`. It must match the checkpoint.
- `THYROVISION_CHECKPOINT`: path inside the container. Without it the model has random weights and the page says so.
- `THYROVISION_TEMPERATURE` (optional): a positive number fitted on the validation split by `evaluation.py`. Without it the page says the probability is not calibrated. It needs a checkpoint.
- `-p 127.0.0.1:7860:7860` keeps the app reachable from your own computer only.
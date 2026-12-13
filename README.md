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

    docker run -d --name tv -p 127.0.0.1:7860:7860 -v "C:\path\to\best_epoch_007.pt:/models/model.pt:ro" -e THYROVISION_MODEL=efficientnet_b0 -e THYROVISION_CHECKPOINT=/models/model.pt -e THYROVISION_TEMPERATURE=0.7217352728786025 -e THYROVISION_THRESHOLD=0.3546711395830167 thyrovision:dev

These are the final values for the app (EfficientNet-B0, `best_epoch_007.pt`), fitted on the validation split and recorded in `docs/DECISIONS.md`.

Then open http://127.0.0.1:7860. The first start can take up to a minute (check with `docker logs tv`). Stop it with `docker rm -f tv`.

- `THYROVISION_MODEL`: `resnet50` (default) or `efficientnet_b0`. It must match the checkpoint.
- `THYROVISION_CHECKPOINT`: path inside the container. Without it the model has random weights and the page says so.
- `THYROVISION_TEMPERATURE` (optional): a positive number fitted on the validation split by `evaluate.py`. Without it the page says the probability is not calibrated. It needs a checkpoint.
- `THYROVISION_THRESHOLD` (optional): a number between 0 and 1, on the calibrated scale (Youden's J on validation). The page then shows the decision "malignant" if the probability is at least this value. Without it the page shows probabilities only. It needs a checkpoint and a temperature.
- `-p 127.0.0.1:7860:7860` keeps the app reachable from your own computer only.
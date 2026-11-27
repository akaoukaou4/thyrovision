# ThyroVision AI — Engineering Guide

## 1. System Architecture

The system contains five components:

1. **Data:** dataset download, audit, preprocessing, and patient-level split manifest.
2. **Training:** baseline and deep-learning training pipelines.
3. **Postprocessing:** patient-level aggregation and application of the fitted temperature.
4. **Evaluation:** temperature fitting, metrics, bootstrap comparisons, Grad-CAM, and error analysis.
5. **Application and packaging:** Gradio interface using the selected model, packaged in Docker.

Keep module boundaries simple. Do not introduce a service or framework without a concrete requirement.

### Dependency direction

Use these dependencies:

- `app.py` → `inference.py`
- `inference.py` → `data.preprocessing`, `models.py`, `postprocess.py`
- `training.py` → `data`, `models.py`, `postprocess.py`
- `evaluation.py` → `data`, `models.py`, `postprocess.py`
- `postprocess.py` → Python standard library and lightweight numerical operations only; no imports from project modules.

There must be no reverse imports. In particular:

- `data` and `models.py` must not import training, evaluation, inference, app, or postprocessing modules.
- `postprocess.py` must not import `evaluation.py`, `training.py`, or `inference.py`.
- `inference.py` must not import `evaluation.py`.

### Shared aggregation and calibration

`postprocess.py` contains the single shared implementation for:

- Arithmetic-mean patient-level aggregation of image probabilities.
- Applying the fitted positive temperature to aggregated probabilities.

Training, evaluation, and inference all use this implementation. Temperature fitting, threshold selection, metrics, bootstrap analysis, plotting, and Grad-CAM remain in `evaluation.py`.

Do not duplicate aggregation or temperature-application logic in training, evaluation, or inference.

Required consistency test: for the same patient images and image-level model outputs, the inference patient-level output must equal the evaluation pipeline output. Both paths must call the shared `postprocess.py` implementation.

## 2. Repository Structure

```text
thyrovision/
├── src/
│   └── thyrovision/
│       ├── data/
│       │   ├── audit.py
│       │   ├── split.py
│       │   ├── dataset.py
│       │   └── preprocessing.py
│       ├── models.py
│       ├── training.py
│       ├── postprocess.py
│       ├── evaluation.py
│       ├── inference.py
│       └── app.py
├── configs/
│   ├── baseline_logistic_regression.yaml
│   ├── resnet50.yaml
│   └── efficientnet_b0.yaml
├── scripts/
│   ├── check.py
│   ├── verify_split.py
│   ├── run_audit.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── colab_train.ipynb
├── tests/
├── docs/
│   ├── decisions/
│   ├── data_card.md
│   └── model_card.md
├── .github/
│   ├── workflows/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── ISSUE_TEMPLATE/
├── data/                 # Git-ignored; no prescribed subfolders
├── outputs/              # Git-ignored
├── Dockerfile
├── .dockerignore
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

`notebooks/colab_train.ipynb` is a thin launcher only. Training logic belongs in the package and scripts, not in the notebook.

Promote a single-file module to a folder only when it gets a second file.

All contents of `data/` and `outputs/` are ignored by Git. The split manifest and checkpoints remain in restricted storage, not the public repository. `.dockerignore` must also exclude datasets, checkpoints, local outputs, secrets, and development-only files from the Docker build context.

## 3. Environment and Dependencies

Use:

- Python `3.12.13`
- PyTorch `2.11.0`
- Torchvision `0.26.0`
- `uv` for dependency and environment management
- Ruff for linting and formatting
- pytest for tests
- pre-commit for local checks
- GitHub Actions for CI
- Docker for application packaging

Python constraint: `>=3.12,<3.13`.

Keep runtime and development dependencies separate in `pyproject.toml`. Commit `uv.lock` and use:

```bash
uv sync --locked
```

Do not maintain a separate manually edited `requirements.txt`.

### CPU/GPU installation rule

- Local development: CPU-only PyTorch.
- Docker inference: CPU-only PyTorch.
- CI: CPU-only PyTorch.
- Google Colab training: preserve Colab's GPU-enabled PyTorch.

Verify the CPU wheel source and lockfile resolution during setup. Verify Colab runtime compatibility separately; do not assume its preinstalled versions match local pins.

### Colab installation

Colab supplies its own GPU-enabled PyTorch. Running the normal `uv sync --locked` environment installation may replace it with the project's CPU-only PyTorch wheels.

The Colab setup must therefore install the project without replacing Colab's existing PyTorch: use a `--no-deps` project installation and a small, explicitly defined Colab extras group while keeping Colab's torch installation.

The exact extras-group contents and installation commands are **To be verified in S0**. Verify package compatibility and confirm that Colab's GPU PyTorch remains available before starting training. Do not treat the Colab installation as verified until this test passes.

## 4. Configuration Management

Use simple YAML files, one per experiment. Validate configuration values with Python dataclasses.

Do not add Hydra or another configuration framework in V1.

Configurations define model, data, preprocessing, training, reproducibility, and evaluation settings. Do not hardcode experiment hyperparameters in training code.

Each run saves the exact configuration and its hash. Never overwrite an existing run.

## 5. Experiment and Artifact Management

Use one `run_summary.json` per experiment. Its canonical schema is defined in `ML_PROTOCOL.md` — Experiment Design and Reproducibility.

Do not add MLflow or Weights & Biases in V1. See `docs/decisions/003-no-mlflow-wandb.md`.

### Private storage

Use restricted Google Drive storage for checkpoints and experiment artifacts only:

```text
ThyroVision-Private/
├── governance/
├── experiments/
│   ├── baseline_logistic_regression/
│   ├── resnet50_seed42/
│   └── efficientnet_b0_seed42/
├── checkpoints/
│   ├── resnet50/
│   └── efficientnet_b0/
└── release-candidates/
```

Only the three authorized team members should have access. Do not store dataset images or raw dataset metadata there.

The `governance/` directory holds the original provider approval email and complete access conditions. Keep these private; do not commit them to GitHub.

### Colab data and checkpoint workflow

Each Colab session downloads ThyroidXL directly from Hugging Face to the session's local disk:

1. Store the Hugging Face access token in **Colab Secrets**, not in notebook code or output.
2. Authenticate using the secret.
3. Download the authorized dataset revision to local session storage.
4. Verify the downloaded files and dataset revision before training.
5. Train using the local copy.
6. Copy checkpoints and approved experiment artifacts to restricted Google Drive storage.
7. Verify copied checkpoints before relying on them for resume.

Do not use Google Drive as a dataset mirror. Colab sessions are temporary, so expect to download the dataset again after a fresh session.

The dataset download is approximately 7 GB based on the current project estimate. Measure actual download duration and storage use in S0, then account for repeated downloads in the training schedule.

Never commit checkpoints, model weights, full split manifests, dataset files, secrets, or restricted artifacts.

## 6. Model Bundle and Inference Interface

Expose one tested inference interface:

```python
predict_patient(images) -> prediction_result
```

### Model bundle

The selected model bundle is a folder containing:

```text
model_bundle/
├── weights.<format>
└── bundle.json
```

`weights.<format>` represents the selected weights-file format; the exact extension is **To be verified** during implementation.

`bundle.json` contains the model metadata required to load and use the bundle:

- Architecture identifier and required model configuration.
- Preprocessing version.
- Fitted temperature.
- Frozen classification threshold.
- Model version or experiment identifier.

The exact `bundle.json` field names and schema are fixed during implementation and must be documented with the implementation.

The loader validates that the weights and required metadata are present and compatible. It must fail clearly on missing or incompatible metadata. **Never silently fall back to another checkpoint or default threshold.**

Keep the previous valid model bundle available for rollback. Promote a new bundle only after its validation and integration checks pass.

### Inference flow

The interface accepts one or more images belonging to one patient. It must not combine images from different patients in one request.

The pipeline must:

1. Validate every image and enforce the request image-count limit.
2. Apply shared deterministic preprocessing.
3. Generate image-level probabilities.
4. Use the shared patient-level aggregation implementation in `postprocess.py`.
5. Use the shared temperature-application implementation in `postprocess.py`.
6. Apply the frozen threshold.
7. Return the patient-level result.

Temperature fitting and threshold-selection methodology are defined in `ML_PROTOCOL.md` — Calibration and Threshold Selection.

## 7. Gradio Application

Build a small Gradio application around the tested inference interface.

- Accept **one or more images** for one patient per request.
- Set an initial maximum of **20 images per request**; keep it configurable.
- Display a clear instruction that all uploaded images must belong to the same patient.
- Reject requests exceeding the image limit or containing invalid files.
- Show the patient-level prediction and probability.
- Grad-CAM inside the app is optional; evaluation Grad-CAM remains required.
- Demonstrate the app only with images the team is authorized to use.

Validate file type, file size, and image dimensions. Do not persist uploaded images after inference.

Ishak builds the Gradio interface against dummy predictions during S2–S4. The real inference interface is integrated when model outputs become available.

## 8. Docker and Deployment

Package the application in Docker.

- CPU-only inference.
- Pin the base image to a specific version or digest.
- Expose the application on localhost by default.
- Do not publish a public hosted application in V1.
- Remote access requires explicit authentication, HTTPS, and access controls.
- Use `.dockerignore` to prevent data, checkpoints, secrets, and unnecessary local files from entering the build context.

The Docker image must build successfully in CI without pushing to a registry.

## 9. Testing and Quality Tiers

Use four quality tiers.

| Tier | Checks |
|---|---|
| 1. Pre-commit | Ruff formatting/linting, secret checks, large-file checks |
| 2. Pre-push | Unit/integration tests, synthetic leakage tests, two-batch CPU smoke training |
| 3. GitHub CI | Synthetic-data tests, Docker build, repository-content checks |
| 4. Manual ML validation | Real-data audit, `verify_split`, GPU training, evaluation, calibration, error analysis, clean-machine reproduction |

### Required test coverage

- Data loading and validation.
- Patient-level split integrity.
- No patient appears in more than one split.
- Exact and near-duplicate split checks.
- Stable split-manifest hash.
- Shortcut-audit evidence.
- Preprocessing consistency between training and inference.
- Training and checkpoint resume.
- Patient-level aggregation.
- Shared aggregation and temperature-application consistency between evaluation and inference.
- Calibration fitting and threshold handling.
- Evaluation metrics and reliability diagram.
- Paired patient-level bootstrap comparisons.
- Inference probability range.
- Model-bundle metadata validation and rollback.
- Application input validation and image-count limit.
- Logs contain no image content or patient information.

The aggregation/calibration consistency test must confirm that inference output for a patient equals the evaluation pipeline output for the same images and model outputs. Both paths must use `postprocess.py`.

### `verify_split`

Run `verify_split` against the actual dataset and canonical manifest during manual ML validation. It must check patient separation, image assignments, and the recorded split integrity.

Save its real-data output as evidence with the data audit. CI uses synthetic data only and must not be treated as proof that the real dataset is clean.

### CI restrictions

CI must not access the real dataset, download pretrained weights, or require a GPU. Initialize models with `weights=None` in CI tests.

CI must fail if dataset files, images, checkpoints, secrets, or restricted artifacts are committed.

### One check command

Implement the project check command as `scripts/check.py`, using Python.

It must run the agreed lint, test, and CPU smoke checks and work consistently in Windows PowerShell and GitHub Actions. Do not implement the project check command as a Makefile target or bash-only script.

Use the same Python command locally and in CI:

```powershell
python scripts/check.py
```

Required CI checks must pass before merging to `main`.

## 10. CI/CD and GitHub Workflow

Use short-lived branches from protected `main`. Do not create a `develop` branch.

Branch names:

- `feat/<issue>-<name>`
- `fix/<issue>-<name>`
- `docs/<name>`

Workflow:

1. Create one issue per piece of work, with owner, reason, acceptance criteria, and due date.
2. Create a branch from the latest `main`.
3. Implement and test the change.
4. Open a small PR linked to the issue.
5. Require review from a teammate who did not author the change.
6. Require CI checks to pass.
7. Squash merge by default and delete the branch.

Nobody merges their own PR. Rotate reviewers and use pairing so knowledge is shared.

### S0 branch-protection checklist

Configure and verify protection for `main`:

- [ ] Require a pull request before merging.
- [ ] Require at least one approving review.
- [ ] Run the CI workflow at least once. The required status check can only be selected after GitHub has seen it run; open a trivial PR first if necessary.
- [ ] Require the designated CI status check to pass.
- [ ] Require branches to be up to date before merging, if supported by the selected ruleset.
- [ ] Block force pushes.
- [ ] Restrict direct pushes to `main` where supported.
- [ ] Disable administrator bypass.
- [ ] Test the rules with a sample pull request before team development begins.

If a rule is unavailable under the repository plan, document the limitation and enforce the workflow by team agreement. Do not claim an unavailable protection is enabled.

GitHub Projects columns: `Backlog`, `Ready`, `In progress`, `In review`, `Done`. Keep no more than two active issues per person.

Use release tags for important project versions. Revert problematic code through a reviewed PR. Never overwrite model checkpoints.

## 11. Logging, Privacy, and Security

Log only operational metadata such as request latency, inference duration, and model version.

Never log image content, patient identifiers, filenames that expose patient identity, or clinical metadata.

Uploaded images are temporary and must be deleted after inference. Do not persist user uploads.

The UI must state that this is an educational research prototype and not for clinical diagnosis or medical decisions.

## 12. Local Development and Colab

Use the laptop for environment setup, unit and integration tests, synthetic-data checks, CPU smoke training, application development, and Docker testing.

Use Google Colab for real GPU training. Kaggle is the backup. Each Colab session downloads the authorized dataset from Hugging Face to local session storage; checkpoints and approved experiment artifacts are copied to restricted Drive storage.

Follow the Colab installation rule in `ENGINEERING.md` — Environment and Dependencies. The installation procedure is **To be verified in S0**.

Expect sessions to disconnect and dataset downloads to repeat. Measure download and training time before committing to full experiment schedules.

A teammate must reproduce the documented setup and results on a clean machine before final delivery.
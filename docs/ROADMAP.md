# ThyroVision AI: roadmap

Snapshot: 2026-12-06 morning. S0 done; S1 merged on main (data card and shortcut inspection in #22), Ayoub closing the issue; S2 starts Dec 6. Educational project, not a diagnostic tool.
This file and DECISIONS.md are the team's source of truth.
Status: ✅ done, 🔄 in progress, ⬜ not started.

## Plan

| Stage | Target | What | Status |
|---|---|---|---|
| S0 Setup | Nov 27-28 | repo, CI, protected main, Colab test, data card | ✅ (download duration moved to S2) |
| S1 Data audit | Nov 29 - Dec 1 | label check, duplicates, split manifest, verify_split; synthetic pipeline; data card | ✅ (merged; Ayoub verifies and closes) |
| S2 Baseline and benchmark | Dec 6-7 | first real Colab download (record its duration, run verify_split on the Drive manifest), baseline, one-epoch benchmark per model, epoch caps, dummy app | ⬜ |
| S3 Models | Dec 7-9 | ResNet50 and EfficientNet-B0 trained, validation comparison | ⬜ |
| S4 Evaluation | Dec 9-10 | test evaluation, calibration, errors, Grad-CAM, report skeleton | ⬜ |
| S5 Application | Dec 6-10 | Dockerized app on a teammate's machine | ⬜ |
| S6 Final | Dec 11-12 | clean-machine reproduction, report, model card, defense | ⬜ |

Deadline: Saturday, December 12, 2026.

Stages are not worked in order. Workstreams run in parallel; only the critical path (below) sets the deadline.

## Workstreams and critical path (proposed dates, each owner confirms their own estimate)

| Workstream | Sun 6 | Mon 7 | Tue 8 | Wed 9 | Thu 10 | Fri 11 | Sat 12 |
|---|---|---|---|---|---|---|---|
| Models (critical) | PR G real-mode train.py (Mountasser); Colab data run (Ishak) | Augmentation; one-epoch benchmark, both models; Ayoub sets epoch caps | Train ResNet50 (Mountasser) and EfficientNet-B0 (Ishak) | Train; Ayoub picks on validation | Test split, once, both models (Ayoub) | | |
| Evaluation | | evaluation.py with synthetic tests (Mountasser) | Review (Ayoub) | Dry run on validation predictions | Final run (Ayoub) | | |
| Analysis (Ishak) | Size-only check (optional) | Grad-CAM and error-analysis code (optional) | Finish code | Run on validation | Run on final models | | |
| Product (Ayoub) | Dockerfile, .dockerignore, app skeleton | inference.py | App on a random-weights checkpoint | Swap in the real checkpoint | Integration | Release: tag, notes, README | |
| Report (all) | Data and methods sections | | | | | Results; clean-machine reproduction | Submit |

Critical path: PR G, benchmark, training, test, report. The app runs end to end on a random-weights checkpoint from Dec 8, so Dec 9-10 only swaps the checkpoint.
Interfaces fixed now so tracks do not wait: checkpoint format (training.py) and prediction output (patient id, probability).
Monday gate: decide on the benchmark numbers. If one training run needs more than about a day, Ayoub lowers the epoch caps, or only EfficientNet-B0 is trained in parallel.

Scope cuts, in this order, when we are late: 1) size-only check, 2) Grad-CAM, 3) calibration extras, 4) Docker CI job, 5) last resort: ResNet50 only. Already applied: optional balancing experiment, extra seeds beyond 42.
Never cut: leakage checks, shortcut inspection, baseline, model comparison, final evaluation, reproducibility, the working app, the report.

## Data flow and where things go

```text
Hugging Face (gated dataset, pinned commit SHA)
   |                              |
   v                              v
Ishak's laptop                Colab (Mountasser)
own copy: audit + split       fresh download each session
   |                              ^
   v                              |
manifest.csv  ---> private Drive -+
```

| What | Where |
|---|---|
| Code, docs, aggregate numbers | GitHub, through a PR |
| Tasks | GitHub Issues |
| Decisions | one line in docs/DECISIONS.md |
| Split manifest | Drive: ThyroVision-Private/experiments/split/ |
| Checkpoints | Drive: ThyroVision-Private/checkpoints/ |
| Approval email, access conditions | Drive: ThyroVision-Private/governance/ |
| Dataset images | your own laptop or Colab local disk only. Never GitHub, Drive or a chat |

The Drive folder ThyroVision-Private is shared with the three of us only.

## Environment

| Where | Setup |
|---|---|
| Laptop and CI | Python 3.12.13, torch 2.11.0 and torchvision 0.26.0, CPU-only. `uv sync --locked` |
| Check command | `uv run python scripts/check.py` (ruff, repository content check, pytest) |
| Colab | Python 3.13 and Colab's own GPU torch (checked 2026-12-05 on Mountasser's Colab: Python 3.13.16, torch 2.14.1+cu130, T4). Never install torch or run uv sync there. Install the project with `pip install --no-deps --ignore-requires-python -e .`. No extras group is needed: every runtime package is already in Colab. Run `pytest -q --ignore=tests/test_duplicates.py` (imagehash is dev-only). Smoke run: `python scripts/train.py --config <yaml> --smoke --device cuda` |
| Hugging Face token | read-only, in Colab Secrets or typed at a login prompt. Never in code or output |
| CI | no real data, no downloaded weights (`weights=None`), no GPU |

## Code layout

| Path | Owner | Status |
|---|---|---|
| scripts/check.py | Ayoub | ✅ |
| src/thyrovision/data/split.py | Ishak | ✅ |
| scripts/verify_split.py | Ishak | ✅ |
| src/thyrovision/data/labels.py | Ishak | ✅ |
| src/thyrovision/data/duplicates.py, scripts/check_duplicates.py | Ishak | ✅ |
| src/thyrovision/data/preprocessing.py | Mountasser | ✅ |
| src/thyrovision/data/dataset.py | Mountasser | ✅ |
| src/thyrovision/postprocess.py | Mountasser | ✅ |
| src/thyrovision/config.py | Mountasser | ✅ |
| src/thyrovision/models.py | Mountasser | ✅ |
| src/thyrovision/training.py | Mountasser | ✅ (CPU and smoke runs only; no real data yet) |
| scripts/train.py | Mountasser | ✅ (smoke run only; refuses real-data training) |
| configs/resnet50.yaml, efficientnet_b0.yaml, baseline_logistic_regression.yaml | Mountasser | ✅ |
| src/thyrovision/evaluation.py | Mountasser (reviewed by Ayoub) | ⬜ |
| inference.py, app.py, Dockerfile, .dockerignore | Ayoub | ⬜ |

Import rules: `data` and `models.py` import nothing from training, evaluation, inference, app or postprocess. `training.py` imports data, models and postprocess. `postprocess.py` imports only the standard library and numpy. `training.py` never imports `evaluation.py`. `config.py` imports only the standard library and PyYAML.

## S1 specs: data (Ishak)

Dataset: ThyroidXL, Hugging Face repo VNPT-AI/ThyroidXL. The exact commit SHA used is the `dataset_revision`. The dataset has an official train/test division only.

Published reference numbers (paper, MICCAI 2025; references, not truth):
11,635 images and 4,093 patients. Train 9,541 images and 3,354 patients (2,477 benign, 877 malignant). Test 2,094 images and 739 patients (386 benign, 353 malignant). The dataset card page shows different totals (11,545 images, 453 malignant test patients) that do not add up; treat them as typos and count the files.

Dataset layout and labels (observed on Ishak's laptop, see docs/data_card.md): images are `<root>/<train|test>/images/<image_id>.png`, labels are `<root>/<train|test>/labels_orig/<image_id>.json` with a `label` string. `lanhtinh` = benign (0), `actinh` = malignant (1); this mapping reproduces the published patient counts. The patient id is the first block of the image file name. Each patient has one label. Validation images live in the train folder.

S1 results (observed on Ishak's laptop; `verify_split` on the Drive manifest reproduced the counts and the hash on Ayoub's machine, 2026-12-05): 7 train images removed (perceptual hash distance <= 7 to a test image). Train 8,087 images and 2,850 patients; validation 1,447 images and 504 patients; test 2,094 images and 739 patients. Manifest SHA-256 `be8bb043fb35b4a825aa4c3e11251d53126f3b4b0341392d5f0cef0e19aeec52`.

Audit checklist:
1. Count image files, metadata files, patients and images per patient.
2. Verify labels and patient identifiers.
3. Compare actual counts with the published numbers.
4. Verify official train/test assignments and patient independence.
5. Check exact and near-duplicate images. Compare near-duplicates across splits explicitly. If a training image matches a test image, remove it from train, keep it in test, and document the match and action. Never remove the test image.
6. Audit class imbalance at image and patient level.
7. Inspect images for shortcuts: text overlays, annotations, calipers, borders, watermarks, scanner patterns. Review examples by class and split.
8. Document missing, malformed or suspicious records.

Split rules:
- The official test split is the test set, only if the audit confirms patient independence and valid image assignments. If it fails: stop and tell Ayoub; do not substitute another split.
- Validation: patient-level stratified 85/15 from the official train part only, seed 42. Stratify by patient label (verify its definition first). Never move test images into train or validation.

Manifest (private): columns `split` (train, validation, test), `patient_id`, `image_id`. No absolute paths.

Canonical manifest hash, SHA-256 over the exact CSV bytes:
- UTF-8, no BOM. Header `split,patient_id,image_id`, in that order.
- Comma delimiter, standard CSV escaping (QUOTE_MINIMAL), LF line endings.
- Normalize text to Unicode NFC. Keep identifiers as strings; never cast to numbers.
- Sort rows by `split`, `patient_id`, then `image_id`, using UTF-8 byte ordering.
- The header is part of the hash. No timestamps, absolute paths or generated metadata.

verify_split must check: header, no patient in more than one split, every image assigned exactly once, every listed image exists on disk (when an image root is given). It prints aggregate counts and the hash, never identifiers.

## S1 specs: pipeline (Mountasser)

Preprocessing (one shared pipeline, deterministic for validation, test and inference):
1. Decode images consistently.
2. Grayscale to three channels by channel replication; keep genuine RGB.
3. Preserve aspect ratio.
4. Fit within 224 x 224.
5. Center-pad to target size with black before normalization.
6. float32 tensor of shape [3, 224, 224].
7. ImageNet mean and standard deviation normalization.
No cropping, stretching, CLAHE, denoising or sharpening. Augmentation: training only, medically plausible, none for smoke tests; no vertical flips.

Models:
| ID | Model |
|---|---|
| M0 | Logistic regression on frozen ImageNet ResNet50 features |
| M1 | ResNet50, ImageNet backbone, binary head |
| M2 | EfficientNet-B0, ImageNet backbone, binary head |

Training (same for both deep models):
- Stage 1: head-only (backbone frozen, backbone BatchNorm kept in eval mode). Stage 2: fine-tune the backbone at a lower learning rate. `head_epochs` and `max_epochs` are config keys (null until the S2 benchmark).
- Weights: torchvision ImageNet, ResNet50 `IMAGENET1K_V2`, EfficientNet-B0 `IMAGENET1K_V1`. M0 uses the same ResNet50 weights.
- Loss BCEWithLogitsLoss, optimizer AdamW, input 224 x 224.
- Early stopping on validation patient-level AUROC. Each epoch, aggregate validation predictions by patient with `postprocess.py`, then compute AUROC with scikit-learn `roc_auc_score`.
- Checkpoints: best and per-epoch, containing model, optimizer, scheduler, RNG state and epoch. Never overwrite one.

postprocess.py (numpy only, no project imports):
- `aggregate_by_patient(patient_ids, probs)` returns patient ids sorted ascending and the arithmetic mean probability per patient.
- `apply_temperature(probs, temperature)` clips to [1e-6, 1 - 1e-6], converts to logits, divides by temperature, applies sigmoid.

Configs: one YAML per experiment, validated with a dataclass. No hardcoded hyperparameters.

Starting values (same for both deep models, changed only on validation evidence): batch size 32, seed 42, weight decay 1e-4, head-only lr 1e-3, fine-tune lr 1e-4, early-stopping patience 3, no mixed precision, DataLoader workers 0 on Windows and 2 on Colab. Epoch caps come from the S2 benchmark; smoke runs use 2 epochs. `apply_overrides` in training.py replaces `num_workers` and `max_epochs` without editing the YAML.

## Roles from Dec 6

| Who | Work |
|---|---|
| Ayoub | App, Dockerfile, CI, `inference.py`, integration and release. Epoch caps and model choice on validation evidence. Writes the command and fixed values for the single test run, and verifies its output. |
| Ishak | First real Colab run on the data side. Train EfficientNet-B0. Error analysis, Grad-CAM, clean-machine reproduction. |
| Mountasser | Real-data `train.py`, M0, benchmark. Train ResNet50. `evaluation.py`. |

Both models are trained with the same code and configs, each on its own Colab session. `training.py` and `train.py` change only through a PR reviewed by Mountasser. Hyperparameters change only on validation evidence, decided by Ayoub.

## Evaluation rules

- One `evaluation.py` for both models: patient-level metrics, bootstrap confidence intervals (resampling patients, seed 42), calibration. The temperature is fitted on validation only.
- Each person runs it on the validation split for their own model. The test split is opened once, for both final models, by Ishak under Ayoub's written command (`--final` with `--threshold` and `--temperature` fitted on validation and recorded first); Ayoub verifies the output.

## Open items

| Item | Owner |
|---|---|
| Image size differs slightly by class (727x532: 93.8% train benign vs 88.1% train malignant). Optional size-only check (width and height only, patient-level validation AUROC); else the data card limitation stands | Ishak, optional |
| First real Colab download: record the duration, run verify_split on the Drive manifest (hash above) | Mountasser |
| M0 uses default LogisticRegression settings (no feature scaling, C not tuned). Decide at S2: tune on validation, or call it "untuned defaults" in the report | Ayoub |
| TN5000 reason in DECISIONS.md | Ayoub |

## Later phases (do not start)

S2: baseline and compute benchmark. S3: main training. S4: evaluation, calibration, Grad-CAM. S5: app and Docker. S6: reproduction and report.
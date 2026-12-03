# ThyroVision AI — ML Protocol

## 1. Dataset and Governance

### Dataset

V1 uses **ThyroidXL** for training, validation, and internal testing.

The exact Hugging Face dataset commit SHA used for an experiment is its `dataset_revision`. Record this SHA in `docs/data_card.md` and in every experiment summary.

The dataset is accessed under the approved non-commercial educational/research conditions communicated by the provider. Preserve the written access confirmation and cite the required MICCAI 2025 paper in academic reports and presentations.

### Data card and private approval evidence

`docs/data_card.md` is part of the public repository. It must not contain personal email addresses, private correspondence, or confidential provider information.

The public data card records:

- Dataset source and exact Hugging Face commit SHA.
- Provider/organization that approved access.
- Approval date.
- A pointer to the restricted original correspondence, using the private storage location `ThyroVision-Private/governance/`.
- Observed counts, labels, and known limitations.
- Access-condition text only when the quoted text contains no personal or confidential information.

Keep the original approval email and complete access conditions in restricted `ThyroVision-Private/governance/`. Do not commit them to GitHub or copy them into public project files.

If the approver, approval date, commit SHA, or actual written conditions have not been verified from the original correspondence, mark the relevant data-card entry Pending. A team member's claim that publication is permitted is not sufficient evidence.

### Data handling

- Each team member downloads their own authorized dataset copy.
- Do not commit dataset images, raw metadata, or patient-level split manifests to GitHub.
- Do not store dataset images in Google Drive.
- Keep full split manifests and model checkpoints in restricted team storage.
- Public reports may contain approved aggregate statistics, metrics, plots, and methodology, but no patient identifiers or patient-linked filenames.
- Do not redistribute dataset images.
- Model-weight distribution, derived data, and public hosting remain subject to provider clarification.

Unresolved provider permissions are a release gate for model weights, images, derived data, and hosted demos. They do not block the initial dataset audit or S0 setup.

## 2. Dataset Audit

Complete the audit before training:

1. Count image files, metadata files, patients, and images per patient.
2. Verify labels and patient identifiers.
3. Compare actual counts with published dataset information.
4. Verify official train/test assignments and patient independence.
5. Check exact and near-duplicate images within the dataset.
6. Explicitly compare near-duplicates across splits. Report every train–test match. If a training image matches a test image, remove the matching image from **train**, retain it in **test**, and document the match and action. Never remove the test image to resolve a match.
7. Audit class imbalance at both image and patient level.
8. Inspect images for potential shortcuts, including text overlays, annotations, calipers, borders, watermarks, and scanner/acquisition patterns. Review examples by class and by split. Record the patterns found and their prevalence where measurable.
9. Document missing, malformed, ambiguous, or suspicious records.

Published counts are references, not ground truth. Use audited files for actual counts.

**Training must not begin until the split manifest, leakage checks, and audit findings are ready.**

## 3. Patient-Level Splitting

Use the official ThyroidXL test split as the internal test set, provided the S1 audit confirms patient independence and valid image assignments.

If the official test-split audit fails, stop. Do not substitute a different split or proceed with training until the team reviews the failure and records a new decision in `docs/DECISIONS.md`.

For validation:

- Use the official validation split if the dataset revision provides one and its patient independence is verified.
- Otherwise, create a patient-level stratified 85/15 validation split from the official training portion only, using seed `42`.
- Keep the official test split untouched.
- Never move images from the official test split into training or validation.

Stratification is performed at patient level. Verify the patient-level label definition during the data audit before implementing stratification.

### Split manifest

The private canonical manifest contains:

| Column | Meaning |
|---|---|
| `split` | `train`, `validation`, or `test` |
| `patient_id` | Stable patient identifier |
| `image_id` | Stable relative image identifier |

The manifest must not contain machine-specific absolute paths.

### Canonical manifest hash

Calculate SHA-256 over the exact canonical CSV bytes:

- UTF-8 encoding, no BOM.
- Fixed header and column order: `split,patient_id,image_id`.
- Comma delimiter and standard CSV escaping (`QUOTE_MINIMAL`).
- LF (`\n`) line endings.
- Normalize text values to Unicode NFC.
- Preserve identifiers as strings; do not cast them to numbers.
- Sort rows by `split`, `patient_id`, then `image_id`, using UTF-8 byte ordering.
- Include the header in the hash.
- Do not include timestamps, absolute paths, or generated metadata.

Record the dataset revision and split hash in every experiment. Keep the full manifest private; only the hash and safe aggregate statistics may be public.

## 4. Image Preprocessing and Augmentation

Use one shared preprocessing pipeline:

1. Decode images consistently.
2. Convert grayscale images to three-channel RGB by channel replication; preserve genuine RGB images.
3. Preserve aspect ratio.
4. Fit within `224 × 224`.
5. Center-pad to target dimensions; use black padding before normalization.
6. Convert to float32 tensors with shape `[3, 224, 224]`.
7. Apply ImageNet mean and standard deviation normalization.

Do not crop, stretch, or apply automatic contrast, CLAHE, denoising, or sharpening in V1.

Validation, test, and inference use deterministic preprocessing. Augmentation applies only to training data and must remain medically plausible. Start with no augmentation for preprocessing smoke tests; introduce controlled transformations only after the audit. Avoid vertical flips and anatomy-altering transformations.

Record a preprocessing version with each experiment. Training and inference must use the same deterministic base preprocessing.

## 5. Models and Baselines

| ID | Model | Configuration |
|---|---|---|
| M0 | Logistic Regression | Frozen ImageNet-pretrained ResNet50 features |
| M1 | ResNet50 | ImageNet-pretrained backbone with binary classification head |
| M2 | EfficientNet-B0 | ImageNet-pretrained backbone with binary classification head |

Use the same patient-level split and evaluation protocol for all models.

The logistic-regression baseline establishes a reference point. Do not claim a deep model is better unless the evidence supports it.

### Fair deep-model comparison

ResNet50 and EfficientNet-B0 must use:

- The same training and validation split.
- The same epoch cap.
- The same number of hyperparameter-tuning trials.
- The same evaluation and patient-level aggregation protocol.

Set the epoch cap and tuning-trial count before the main S3 training runs. Their exact values are **To be verified** through the S2 compute benchmark.

Document any unavoidable differences in model-specific settings, compute constraints, or implementation. Do not silently give one model more tuning opportunities or epochs.

## 6. Training Methodology and Imbalance

### Required training ladder

Both deep models follow the same required training stages:

1. **Head-only training:** freeze the pretrained backbone and train the binary classification head.
2. **Backbone fine-tuning:** unfreeze the backbone and fine-tune using a lower learning rate.

The required stages must be completed for both ResNet50 and EfficientNet-B0.

### Optional, cuttable experiments

The following are optional and may be removed to protect the deadline:

- The patient/class balancing experiment.
- Additional augmentation experiments.
- Extra unfreezing stages beyond the required head-only and backbone fine-tuning stages.

The patient/class balancing experiment is **optional, not a required training stage**. Decide whether to run it based on the dataset audit and available time. If run, compare it as a separate experiment against the unweighted baseline. Do not silently combine multiple weighting or sampling methods.

### Initial training setup

- Input size: `224 × 224`.
- Loss: `BCEWithLogitsLoss`.
- Optimizer: `AdamW`.
- Early stopping uses validation patient-level AUROC.
- Save the best checkpoint and epoch checkpoints containing model, optimizer, scheduler, RNG state, and epoch for resuming.

Because early stopping is based on **patient-level AUROC**, the training loop must aggregate validation predictions by patient at the end of every epoch before calculating validation AUROC. Use the shared implementation in `postprocess.py`; do not duplicate aggregation logic in the training loop.

### Patient and class imbalance

Audit the number of images per class and patients per class. Also inspect the number of images contributed by each patient.

A patient with many images can otherwise contribute more loss than a patient with few images.

If the optional balancing experiment is run:

1. Choose one balancing strategy based on the audit.
2. Record its exact definition and parameters.
3. Test it as a separate experiment against the unweighted training baseline.
4. Do not silently combine multiple weighting or sampling methods.

A candidate patient-balancing method is to weight each image inversely by the number of training images belonging to its patient, with weights normalized to a stable mean. If class imbalance also requires correction, choose and document a single strategy that addresses the identified issue rather than stacking methods without an experiment.

### Seed rule

Fix the seed policy before inspecting test results.

- The primary comparison uses the **seed-42 run** of each deep model.
- Additional seeds may be run if time and compute permit.
- Report additional-seed results as mean ± standard deviation.
- Never use additional seeds to choose a more favorable run for the primary comparison.
- Three-seed repetitions are optional and may be cut to protect the deadline.

## 7. Experiment Design and Reproducibility

Use one YAML configuration per experiment:

- `baseline_logistic_regression.yaml`
- `resnet50.yaml`
- `efficientnet_b0.yaml`

Configurations define model, data, preprocessing, training, reproducibility, and evaluation settings. Do not hardcode experiment hyperparameters in training code.

Each run records the following in `run_summary.json`:

| Field | Required content |
|---|---|
| `experiment_id` | Unique run identifier |
| `model` | Model name and architecture |
| `config` | Full configuration or immutable saved configuration reference |
| `config_hash` | Hash of the exact configuration |
| `seed` | Random seed |
| `git_commit` | Code revision |
| `dataset_revision` | Exact Hugging Face dataset commit SHA used |
| `split_hash` | Canonical split-manifest SHA-256 |
| `preprocessing_version` | Preprocessing implementation version |
| `prediction_level` | `patient` for reported evaluation |
| `evaluation_split` | Split for each reported metric |
| `metrics` | Metrics, including AUROC, sensitivity, specificity, Brier score, and ECE |
| `calibration` | Calibration method and fitted temperature |
| `threshold` | Frozen classification threshold |
| `threshold_selection` | Validation criterion and achieved validation sensitivity with confidence interval |
| `software` | Python, torch, torchvision, and CUDA versions |
| `hardware` | GPU model/name, or CPU identifier when applicable |
| `artifacts` | Paths/references to checkpoint, reliability diagram, and other run outputs |

Record the ECE binning method and bin count with the metrics. Use **10 equal-width probability bins** for ECE in V1.

Save the configuration and summary with every run. Never overwrite previous experiment outputs.

## 8. Patient-Level Prediction and Aggregation

Images are model inputs; patients are the evaluation units.

For each patient:

1. Generate one probability per image.
2. Calculate the arithmetic mean of the image-level probabilities.
3. Use the resulting patient-level probability for calibration, thresholding, and evaluation.

Do not treat images from the same patient as independent evaluation samples.

Patient aggregation and application of the fitted temperature are implemented once in `postprocess.py`. Training, evaluation, and inference all use this shared implementation. Its dependency rules and consistency test are defined in `ENGINEERING.md` — System Architecture.

## 9. Metrics and Model Comparison

Use patient-level metrics.

Primary model-selection metric: **validation AUROC**.

Select the application model as the deep model with the higher validation AUROC. Test results are reported only; they must never be used to choose or replace the application model.

Also report:

- Sensitivity and specificity.
- Precision, recall, and F1-score.
- Confusion matrix.
- Brier score.
- Expected Calibration Error (ECE), using 10 equal-width bins.
- Reliability diagram.
- Patient counts and class distribution for each split.
- Confidence intervals from patient-level resampling.

Report which split produced every metric. Report validation sensitivity with its patient-level confidence interval when selecting the operating threshold.

### Final paired model comparisons

Perform the paired patient-level bootstrap comparisons on the **test set**, once, after model selection, calibration, and thresholds are frozen.

Report all three pairwise comparisons:

1. ResNet50 versus EfficientNet-B0.
2. ResNet50 versus the logistic-regression baseline.
3. EfficientNet-B0 versus the logistic-regression baseline.

For each comparison:

- Resample patients, not images.
- Use **2,000 bootstrap iterations**.
- Use the same resampled patients for both models in that comparison.
- Calculate the difference in patient-level AUROC for each bootstrap sample.
- Report the paired AUROC difference and its confidence interval.

AUROC is the primary metric for all three paired comparisons.

The logistic-regression baseline must use the same patient-level aggregation, calibration, and threshold pipeline as the deep models. Do not compare baseline image-level metrics against deep-model patient-level metrics.

No multiple-comparison correction is applied to the three pairwise comparisons. State this explicitly when reporting results.

Validation is for model selection and threshold setting only. Do not use test results to change the model, temperature, threshold, or training configuration.

If the confidence interval for a paired AUROC difference includes zero, report **“no clear evidence that one model outperforms the other.”** Overlapping separate model confidence intervals are not a substitute for paired comparisons. Do not claim equivalence or significance beyond what the data supports.

## 10. Calibration and Threshold Selection

Fit temperature scaling using validation patient-level predictions only. First aggregate image-level probabilities to patient-level probabilities using the shared implementation in `postprocess.py`.

Temperature scaling fits a scalar temperature **T > 0** by minimizing negative log-likelihood (NLL) on the validation patients. Do not fit the temperature on test predictions.

Before converting probabilities to logits, clip them to:

`[1e-6, 1 - 1e-6]`

Select the classification threshold on validation data by:

**Maximizing specificity subject to patient-level sensitivity ≥ 90%.**

If multiple thresholds produce the same maximum specificity while satisfying the sensitivity constraint, choose the **highest threshold**.

Report validation sensitivity and its patient-level confidence interval at the selected threshold. The validation patient count, including the number of malignant patients, must be measured and reported; do not assume a count before the audit.

This is a pre-specified research operating point, not a clinical safety target and not a guarantee of clinical sensitivity. A threshold estimated from a small validation set can be noisy; report this limitation.

### What temperature scaling changes

Temperature scaling is monotonic for positive temperatures. It preserves prediction ranking and therefore does not change AUROC. If the classification threshold is transformed consistently to represent the same operating point, sensitivity and specificity also remain unchanged.

Temperature scaling changes the probability values, calibration metrics, and the numeric threshold corresponding to an operating point. Report calibration before and after scaling where available.

Freeze the fitted temperature and selected threshold before test evaluation. Never tune either using test results.

## 11. Grad-CAM and Error Analysis

Perform Grad-CAM analysis on selected examples to inspect where models focus.

Grad-CAM is an interpretability aid, not proof that the model reasons correctly. Interpret it alongside the shortcut audit, especially for text overlays, annotations, calipers, borders, watermarks, scanner differences, and image artifacts.

Review false positives and false negatives at patient level. Document representative errors and limitations without exposing patient identifiers.

Grad-CAM analysis is required for evaluation. Grad-CAM inside the application is optional and may be cut to protect the deadline.
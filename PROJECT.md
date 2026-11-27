# ThyroVision AI

## 1. Project Overview

ThyroVision AI is an educational deep-learning project comparing pretrained ResNet50 and EfficientNet-B0 for binary classification of thyroid ultrasound images: benign or malignant.

Deliverables: a reproducible ML pipeline, a Dockerized Gradio application, and a technical report.

**This is a research prototype, not a clinical diagnostic tool.** It must not be used for diagnosis, treatment, or patient-management decisions. We make no clinical claims.

## 2. Problem and Research Objectives

We investigate whether pretrained image-classification models can distinguish benign from malignant thyroid ultrasound images.

Objectives:

- Compare ResNet50 and EfficientNet-B0 under the same data and evaluation protocol.
- Establish a logistic-regression baseline using frozen ResNet50 features.
- Evaluate predictions at patient level, avoiding image-level leakage.
- Analyze calibration, errors, and model explanations.
- Deliver an application demonstrating the selected model.

A result where neither deep model clearly outperforms the other is valid. We report the evidence rather than force a winner.

## 3. Scope

### Included

- ThyroidXL as the sole V1 dataset.
- Dataset audit, shortcut inspection, duplicate checks, and patient-level splitting.
- Logistic-regression baseline, ResNet50, and EfficientNet-B0.
- Reproducible training and patient-level evaluation.
- Calibration, threshold selection, error analysis, and Grad-CAM analysis.
- Dockerized Gradio application.
- Technical report, data card, model card, and clean-machine reproduction.

### Excluded from V1

- External validation: results come from a single dataset.
- Kubernetes, Airflow, ZenML, distributed training, and a monitoring stack.
- Separate FastAPI service or React frontend.
- MLflow or Weights & Biases.
- Foundation-model training or unrelated model architectures.
- Additional experiments without a clear contribution to the primary comparison.

### Scope cuts, in this order

If any stage ends more than one day after its target, apply the next applicable scope cut immediately. Do not wait for the next stage review.

Cut in this order:

1. The optional patient/class balancing experiment.
2. Three-seed repetitions beyond the required seed-42 primary runs.
3. Grad-CAM inside the application. Grad-CAM analysis remains part of evaluation.
4. Additional augmentation experiments.
5. Extra unfreezing stages beyond the required head-only and backbone fine-tuning stages.

Review the schedule and remaining scope at the end of S3.

Do not cut leakage checks, shortcut inspection, the baseline, the primary model comparison, final evaluation, reproducibility, the working application, or the report.

## 4. Research Questions and Success Criteria

1. How do ResNet50 and EfficientNet-B0 compare on the same patient-level test set?
2. Does either model improve on the frozen-feature logistic-regression baseline?
3. How well calibrated are patient-level predictions?
4. What errors and visual patterns appear during model analysis?

Success means:

- Patient leakage and near-duplicate leakage are checked.
- Potential image shortcuts are audited and documented.
- Experiments are traceable to their configuration, code revision, and split.
- Models are compared using the same protocol.
- Final test evaluation is performed once, after decisions are frozen.
- The application runs on a teammate's machine.
- A teammate can reproduce the documented results.
- Every team member can explain the project.

## 5. Team and Responsibilities

| Member | Main responsibility |
|---|---|
| Ishak | Dataset access, audit, duplicate and shortcut checks, patient-level split, data card; builds the Gradio application against dummy predictions during S2–S4 |
| Mountasser | Baseline, model training, experiments, checkpoints, training records, compute benchmark |
| Ayoub | Technical lead, evaluation, calibration, error analysis, CI, integration, MLOps, application integration and release |

During S1, Mountasser builds the training and feature-extraction pipeline against synthetic data so model development can proceed while the real split manifest is being prepared. The real manifest is due **December 1**.

Mountasser's S2 work depends on the real manifest being ready. Any delay beyond the December 1 deadline triggers the scope-cut rule in Scope. Do not treat synthetic-data pipeline work as a substitute for the real-data leakage checks.

Ishak starts application work with a dummy inference interface while Mountasser develops the models. This reduces the late integration bottleneck and gives Ayoub time for evaluation and technical leadership.

Ownership means accountability, not exclusive knowledge. Every change receives cross-review, and each member must understand the complete system.

## 6. High-Level System

1. Audit the dataset, labels, patient identifiers, duplicates, and potential shortcuts.
2. Create and validate the patient-level split manifest.
3. Benchmark training cost and establish epoch caps.
4. Train the baseline and deep-learning models.
5. Select the application model using validation AUROC.
6. Calibrate and select the operating threshold using validation data.
7. Evaluate once on the untouched test split.
8. Integrate the validation-selected model into the Gradio application.
9. Package and reproduce the system.

The application uses whichever deep model has the higher validation AUROC. Test results are reported for comparison but never used to select or replace the application model.

Detailed methodology is in `ML_PROTOCOL.md` — Dataset Audit, Patient-Level Splitting, Training Methodology and Imbalance, and Metrics and Model Comparison. Implementation and deployment details are in `ENGINEERING.md` — System Architecture and Model Bundle and Inference Interface.

## 7. Timeline and Milestones

**Final deadline: Saturday, December 12, 2026.**

| Stage | Target | Exit condition |
|---|---|---|
| S0 — Setup | Nov 27–28 | Complete the S0 exit checklist in Documentation and Governance |
| S1 — Data audit | Nov 29–30; manifest due Dec 1 | Dataset audited; shortcut and duplicate checks documented; split manifest validated by Dec 1; leakage checks pass |
| S2 — Baseline and benchmark | Dec 1–2 | Baseline trained; one-epoch benchmark completed for each deep model; epoch caps set; dummy-prediction app skeleton available |
| S3 — Models | Dec 3–6 | ResNet50 and EfficientNet-B0 trained under the agreed protocol; validation comparison complete |
| S4 — Evaluation | Dec 7–8 | Final test evaluation, calibration, error analysis, and Grad-CAM analysis complete; report skeleton started |
| S5 — Application | Dec 9–10 | Dockerized application works on a teammate's machine with the validation-selected model |
| S6 — Finalization | Dec 11–12 | Clean-machine reproduction, report, model card, and defense ready |

The report starts during S4. S6 is for finalization, not initial writing.

## 8. Main Risks

| Risk | Mitigation |
|---|---|
| Patient or near-duplicate leakage | Patient-level manifest, duplicate audit, and automated split checks |
| Model learns text overlays, calipers, borders, or scanner patterns | Visual shortcut audit by class and split; document findings and inspect errors |
| Patients with many images dominate training | Audit image counts per patient; the patient/class balancing experiment is optional and must be justified by the audit |
| Colab download or training time exceeds plan | Measure download and one-epoch training time; set epoch caps |
| Colab disconnects | Save checkpoints regularly and support resume |
| Ayoub becomes an integration bottleneck | Ishak builds the app against dummy predictions during S2–S4 |
| Unauthorized data or artifact sharing | Follow dataset terms and restrict private artifacts |
| Results cannot be reproduced | Versioned configuration, seed, commit, split hash, and environment details |

## 9. Documentation and Governance

### Canonical documentation

- `PROJECT.md`: goals, scope, roles, timeline, risks, and project governance.
- `ML_PROTOCOL.md`: dataset methodology, training, evaluation, and experiment records.
- `ENGINEERING.md`: architecture, environment, implementation, testing, and deployment.
- `CLAUDE.md`: AI working context and hard stops; it points to the canonical technical documents.
- `docs/decisions/`: records for significant decisions.
- `docs/data_card.md`: dataset facts, revision, approval metadata, and audit summary.
- `docs/model_card.md`: model description, intended use, evaluation summary, and limitations.

GitHub Issues track tasks and owners; GitHub Projects tracks progress; Pull Requests review changes.

Each technical topic has one canonical location. Other documents link to it instead of duplicating it.

### Document freeze rule

Project documents are frozen after kickoff. Change a document only through a Pull Request.

If an approved decision changes, the PR must include a decision record in `docs/decisions/` explaining the change. Do not silently rewrite an accepted decision. The decision record is the canonical explanation of why the decision changed.

### Team sync

Hold a daily 15-minute team sync. Each member answers:

1. What did I complete?
2. What will I do next?
3. Am I blocked?

Anyone blocked for more than two hours must inform the technical lead.

### S0 exit conditions

S0 is complete only when the following are checked:

- [ ] Repository, environment, CI, and team workflow are ready.
- [ ] Protected `main` is configured and tested, including the required status check and administrator-bypass setting.
- [ ] ThyroidXL download and access have been tested.
- [ ] `docs/decisions/001-official-split.md` exists and records the conditional official-test-split decision.
- [ ] `docs/decisions/002-drop-tn5000.md` exists and records the TN5000 exclusion.
- [ ] `docs/decisions/003-no-mlflow-wandb.md` exists and records the no-MLflow/W&B decision.
- [ ] `docs/data_card.md` records the approval metadata, dataset commit SHA, and pointer to the private provider correspondence. The original email and complete access conditions are stored in restricted `ThyroVision-Private/governance/`.
- [ ] CPU PyTorch wheel source and lockfile resolution are verified.
- [ ] Colab environment is tested: torch version, extras installation, and preservation of Colab's GPU-enabled PyTorch are confirmed.
- [ ] Checkpoint copy to Drive and checkpoint-resume workflow are tested.
- [ ] Actual dataset download duration and storage use are measured and recorded.

The original provider email and full access conditions are not required to complete S0. They must remain in restricted team storage, not the public repository. Provider clarification remains a release gate for model weights, images, derived data, and hosted demos.

If a required S0 check cannot be completed, mark it Pending or To be verified and document the impact. Do not claim S0 is complete while required setup checks remain unverified.

## 10. Project-Level Decisions

- ThyroidXL is the sole V1 dataset. TN5000 is not used; see `docs/decisions/002-drop-tn5000.md`.
- The official ThyroidXL test split is retained only if the S1 audit verifies patient independence and valid image assignments. If the audit fails, stop and open a new decision record before proceeding with an alternative split strategy; see `docs/decisions/001-official-split.md`.
- There is no external validation. Results must be presented as single-dataset findings.
- Google Colab is the primary GPU environment; Kaggle is the backup.
- Local development, Docker, and CI use CPU-only PyTorch. GPU-enabled PyTorch is reserved for Colab training.
- Checkpoints and restricted experiment artifacts stay in private Google Drive storage. Dataset images are downloaded directly from the authorized source to each Colab session's local disk.
- The application accepts one or more images from one patient per request, with a configured maximum.
- No MLflow or Weights & Biases in V1; see `docs/decisions/003-no-mlflow-wandb.md`.
- No additional infrastructure or tracking platform is added without a concrete need.

Dataset governance and release restrictions are detailed in `ML_PROTOCOL.md` — Dataset and Governance.
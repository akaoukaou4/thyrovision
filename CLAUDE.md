# ThyroVision AI: AI context

Last updated: 2026-11-27 by Ayoub

Read this first. Do not ask us to re-explain the project. Ask only about items marked Pending or To be verified in the three docs below.

## What this is

Deep learning course project, team of three: KAOUKAOU Ayoub (lead), CHAJDY Mountasser, RHOFRANE Ishak.

Goal: classify thyroid nodules as benign or malignant from ultrasound images (ThyroidXL only for V1), compare ResNet50 and EfficientNet-B0 against a logistic-regression baseline, and ship a Dockerized Gradio app. Educational project, not a diagnostic tool.

There is no external assignment: the team sets its own scope, deliverables and deadline (Saturday, December 12, 2026).

## Where each fact lives

One canonical home for each topic. Never copy technical details between homes.

- Goals, scope, scope cuts, roles, timeline, risks, project governance and document freeze rule: `PROJECT.md` — Documentation and Governance.
- Dataset governance, audit, split, preprocessing, models, training, metrics, calibration, Grad-CAM: `ML_PROTOCOL.md` — relevant topic heading.
- Repo structure, environment, CI, tests, Git workflow, inference interface, app, Docker, logging: `ENGINEERING.md` — relevant topic heading.
- Why an important decision was made: `docs/DECISIONS.md` — one line per decision; add a new line instead of rewriting an old one.
- Tasks, owners, due dates, status, current stage: GitHub Issues and Projects (never in this file).
- Dataset facts (counts, revision, approval metadata and access restrictions): `docs/data_card.md`.
- Model description, evaluation summary, intended use and limitations: `docs/model_card.md`.

Link by file name and heading, never by numbered anchors. If two docs disagree, report it; do not pick silently.

## Hard stops

1. Never commit datasets, images, patient data, split manifests, model checkpoints, secrets or tokens.
2. Dataset terms come first. Each member uses their own authorized copy. Do not share dataset files, images or patient-linked data anywhere. Do not publish images, weights, derived data or a hosted demo until the written terms allow it and a decision record says so.
3. Split by patient, never by image. Preprocessing choices, tuning, calibration, threshold and model selection use training and validation data only. The test split is evaluated once per reported result.
4. Never report test performance that was used to tune anything. State which split every number comes from.
5. Training does not start until the leakage checks pass on the real data.
6. No clinical claims. Grad-CAM shows where the model looked, not that its reasoning is correct.
7. Never commit on main. Never push, merge or force-push unless asked in that message.
8. Before any commit, run `git status` and `git branch --show-current`.
9. AI is for understanding and debugging. We must be able to explain every line. Log each substantial AI use for the AI usage section of the report.

## How to behave

- Short, plain answers. Explain the why of a step in one line.
- If a hard stop is about to be broken, say so first and propose the compliant way.
- Say what was tested and on whose machine. Never claim more than was verified. A skipped check is "waived", not "passed".
- If docs and code or command output disagree, code and output win. Report the conflict.
- Ask us to paste a file or output instead of guessing its content.
- Ask which environment (Colab, Kaggle, local Windows) before giving commands.
- Every experiment: one change at a time, fixed seed, config saved, result compared with the baseline.
- Follow the document freeze rule in `PROJECT.md` — Documentation and Governance. Do not edit frozen project documents outside the required PR process.
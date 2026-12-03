# Decisions

One line per decision: date, who, what, why. Newest at the bottom.
To change a decision, add a new line saying what it replaces.

- 2026-11-27 | Ayoub | Keep the official ThyroidXL test split only if the S1 audit confirms no patient appears in two splits and image assignments are valid. Validation: the official one if patient-independent, otherwise patient-level stratified 85/15 from official train, seed 42. Why: patient leakage would invalidate every result. If the audit fails, stop and add a new line before using another split.
- 2026-11-27 | Ayoub | TN5000 is not used; ThyroidXL is the sole V1 dataset. Why: schedule, and extra data adds audit and licence work. Original reason not recorded (Pending: Ayoub to confirm).
- 2026-11-27 | Ayoub | No MLflow or Weights & Biases in V1; each run saves one run_summary.json. Why: no problem we have needs them.
- 2026-12-02 | Ayoub | Colab keeps Python 3.13 and its own GPU torch; local and CI stay on Python 3.12 + torch 2.11.0. Install in Colab with `pip install --no-deps --ignore-requires-python -e .`. Why: a dedicated 3.12 environment would replace Colab's GPU torch. Risk: code is tested on 3.12 only, so Mountasser runs pytest in Colab (Pending until his output).
- 2026-12-03 | Ayoub | Decisions live in this one file (before: one file per decision plus a template). Why: three people, short project.
- 2026-12-03 | Ayoub | training.py aggregates validation predictions with postprocess.py, then computes patient-level AUROC with scikit-learn directly; training.py does not import evaluation.py. Why: keeps the dependency rules in ENGINEERING.md without duplicating project logic.
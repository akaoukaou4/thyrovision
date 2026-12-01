# 003: No MLflow or Weights & Biases in V1

- Status: Accepted
- Decided: project kickoff (approved documents dated 2026-11-27)
- Recorded: 2026-12-01
- Deciders: Ayoub (lead)

## Context

Experiments must be traceable to configuration, code revision and split. No
tracking platform is justified by a named problem in V1.

## Decision

Do not use MLflow or Weights & Biases. Each run saves one immutable
`run_summary.json` and its configuration. Checkpoints and restricted artifacts
stay in private Drive storage.

## Alternatives considered

- MLflow or Weights & Biases: not chosen. They add infrastructure, accounts
  and data-handling questions without solving a problem we currently have.

## Consequences

- Traceability depends on the `run_summary.json` schema and on never
  overwriting runs.
- Comparing many runs is manual.

## Review trigger

A concrete problem that `run_summary.json` cannot solve.
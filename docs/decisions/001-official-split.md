# 001: Use the official ThyroidXL test split, conditionally

- Status: Accepted (conditional)
- Decided: project kickoff (approved documents dated 2026-11-27)
- Recorded: 2026-12-01
- Deciders: Ayoub (lead)

## Context

ThyroidXL ships with an official train/test division. Our protocol requires
patient-level separation and a test split used once. Published counts are
references, not ground truth, and the dataset card and the paper describe the
held-out part differently (the card calls it "test", the paper "validation").

## Decision

Use the official test split as our internal test set only if the S1 audit
confirms that no patient appears in more than one split and that image
assignments are valid.

For validation: use the official validation split if the dataset revision
provides one and its patient independence is verified. Otherwise create a
patient-level stratified 85/15 split from the official training portion only,
with seed 42. Never move images from the official test split into training or
validation.

## Alternatives considered

- Build our own split from scratch: not chosen as the default, because the
  provider's split is the natural reference. It becomes the fallback only
  through a new decision record.

## Consequences

- The S1 audit must verify patient independence and image assignments on the
  real data before any training starts.
- If the audit fails, we stop and write a new decision record before using any
  alternative split strategy.
- The audit must also establish what the held-out part actually contains.

## Review trigger

A failed or ambiguous S1 audit of the official split.
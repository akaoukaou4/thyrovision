# Team brief

One page for the three of us and our AI assistants. Educational project, not a
diagnostic tool. Details are in `PROJECT.md`, `ML_PROTOCOL.md` and
`ENGINEERING.md`. If this brief disagrees with them, tell Ayoub; do not pick.

## How the data flows

```text
Hugging Face (gated, pinned commit SHA)
   |                              |
   v                              v
Ishak's laptop                Colab (Mountasser)
own copy, audit + split       fresh download each session
   |                              ^
   v                              |
manifest.csv  ---> private Drive -+
(split, patient_id, image_id)
```

Nobody sends dataset files. Each person downloads their own authorized copy.
The manifest is a small text file of identifiers, kept in the private Drive.

## The rules that matter

1. Split by patient, never by image.
2. The test set is used once. Never tune anything on it.
3. Every number says which split it comes from.
4. No training on real data until `verify_split` passes.
5. Never put images, patient IDs, the manifest, checkpoints, tokens or the
   approval email in GitHub, in a chat with an AI, or anywhere public.
6. Never commit on `main`. Branch `feat/<issue>-<name>`, run
   `python scripts/check.py`, open a PR. A teammate reviews; nobody merges
   their own PR.
7. We must be able to explain every line. Write one line "AI use: ..." in
   each PR description (what it helped with, what I checked myself).

## Where things go

| What | Where |
|---|---|
| Code, docs, aggregate numbers | GitHub, through a PR |
| Tasks and their status | GitHub Issues (paste outputs there) |
| Decisions | one line in `docs/DECISIONS.md` |
| Split manifest | private Drive: `ThyroVision-Private/experiments/split/` |
| Checkpoints | private Drive: `ThyroVision-Private/checkpoints/` |
| Approval email, access conditions | private Drive: `ThyroVision-Private/governance/` |
| Dataset images | your own laptop or Colab local disk only |

## Who does what

- **Ishak:** dataset audit, patient-level split, manifest, data card.
- **Mountasser:** Colab setup, training pipeline, baseline, models.
- **Ayoub:** evaluation, CI, integration, decisions.

## Working with your AI

- Talk to it in French if you like. Everything saved or shared (code,
  comments, issues, PRs, docs) is in English.
- Ask for one step at a time: the exact command, where it runs, what to paste
  back.
- A check you skipped is "waived", not "passed". Say on whose machine each
  result was produced.

## Blocked?

Blocked for more than 2 hours, or sure you will not finish today: tell Ayoub
now, with what remains.

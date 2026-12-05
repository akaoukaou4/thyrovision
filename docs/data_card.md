# Data card: ThyroidXL (ThyroVision AI)

Educational project, not a diagnostic tool. No clinical claims.
Status of each fact: "observed" = counted by Ishak on his own laptop copy, not yet
re-run by another team member. "Pending" = not proven yet.

## Source and access

| Item | Value |
|---|---|
| Dataset | ThyroidXL, Hugging Face repo `VNPT-AI/ThyroidXL` (gated) |
| Dataset revision (commit SHA) | `b15fe293bd74f1a8a4f05bf88bcdf06a1934125f` (all 46,567 local cache metadata files agree; checked on Ishak's laptop) |
| Access granted by | the repo authors (`VNPT-AI/ThyroidXL`), through Hugging Face |
| Approval date | 2026-10-30 |
| Approval evidence | original notification email, stored privately in Drive `ThyroVision-Private/governance/` |
| Licence | Pending (not stated in the approval email) |
| Conditions of use | Pending (not stated in the approval email) |
| Copy used | each member's own authorized copy; images are never shared or committed |

## Observed counts (revision above, laptop copy)

| Split | Images | Patients | Benign patients | Malignant patients | Benign images | Malignant images |
|---|---|---|---|---|---|---|
| Official train | 9,541 | 3,354 | 2,477 | 877 | 7,052 | 2,489 |
| Official test | 2,094 | 739 | 386 | 353 | 1,120 | 974 |
| Total | 11,635 | 4,093 | 2,863 | 1,230 | 8,172 | 3,463 |

- Patient and image counts match the published reference numbers (paper, MICCAI 2025).
  The Hugging Face dataset card page shows different totals; they were not used.
- Layout: per split, folders `images`, `masks`, `labels` (boxes, txt) and `labels_orig`
  (one JSON per image with the label). Label strings are `lanhtinh` and `actinh`.
- Mapping used: `lanhtinh` = benign (0), `actinh` = malignant (1). Verified because it
  reproduces the published patient counts exactly for train and test.
- Patient identifier = first block of the image file name (4,093 distinct values).
- Each patient has a single label: 0 patients with conflicting labels in train and in test.
- 0 patients appear in both official train and test.

## Splits used

- Test: the official test split, unchanged.
- Validation: patient-level stratified 15% of official train (after the removal below),
  seed 42.
- After removal: train 8,087 images / 2,850 patients; validation 1,447 images / 504
  patients; test 2,094 images / 739 patients.
- Manifest SHA-256: `be8bb043fb35b4a825aa4c3e11251d53126f3b4b0341392d5f0cef0e19aeec52`
  (manifest stored privately in Drive `ThyroVision-Private/experiments/split/`,
  never in GitHub). `scripts/verify_split.py` reported OK on the real data
  (Ishak's laptop).

## Duplicates

- Method: 64-bit perceptual hash, every train image compared with every test image.
- Hamming distance 0: 0 pairs.
- Hamming distance <= 7: 7 pairs (7 train images, 7 test images). The 7 train images
  were removed from train before the validation split; no test image was removed.
  Judged by eye on the author's own screen: 0 of 7 are true near-duplicates.
- Hamming distance <= 10: 716 pairs (584 train, 390 test images), reported only.
- After removal, no train image is within distance 7 of a test image.
- 35 exact duplicate images inside patients were found earlier (reported by Ishak,
  not re-run in this check). They stay in the data.
- A perceptual hash flags candidates; it does not prove the absence of leakage.

## Known limitations and open points

- Class imbalance: about 74% of train patients and 52% of test patients are benign.
  Image level: 74% benign in train, 53% in test.
- Shortcut inspection (text, calipers, borders, watermarks, scanner patterns): Pending.
- 5 JSON files do not follow the image naming pattern (in `stats`, `trees`, `test`,
  `train`). They were not counted. Their content is not verified.
- Over the whole folder tree, 7 images had no JSON and 5 JSON had no image. Not
  explained yet. Within the `images` folders the counts match the published numbers.
- The label codes 1 to 4 mentioned in earlier notes were not found in the data.
  Their origin is unknown.
- No external validation set. Results do not transfer to other devices or
  populations without evidence.
- All counts above come from one laptop copy and have not been reproduced by a second
  person or on Colab. Colab download duration: not measured yet (measured at the first
  real download in Colab).
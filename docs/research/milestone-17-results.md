# SteelSight — Milestone 17 Research Results

**Experiment:** Matched-Recall Crazing Analysis

**Date:** December 18, 2026

**Status:** Completed — Hard-negative candidate not selected

**Dataset:** NEU-DET, 270 validation images, 100 crazing annotations

## 1. Research Objective

Determine whether targeted hard-negative training genuinely improves crazing/background discrimination or primarily reduces the confidence scores of crazing predictions.

Milestone 16 reduced false positives at a fixed confidence threshold but also significantly reduced recall.

Milestone 17 evaluates both models at matched recall to establish a fairer precision comparison.

## 2. Experimental Setup

Both models were trained in Milestone 16 from the same epoch-28 checkpoint.

| Setting | Control | Candidate |
|---|---|---|
| Hard-negative weight | 1.0 | 2.0 |
| Hard-negative fraction | 25% | 25% |
| Selected epoch | 32 | 33 |
| Dataset | Validation | Validation |
| Native NMS | Preserved | Preserved |
| Native score floor | 0.05 | 0.05 |

The analysis reused existing checkpoints and cached model predictions.

No additional training was performed.

## 3. Original Fixed-Threshold Comparison

At confidence 0.30 and IoU 0.50:

| Metric | Control | Candidate |
|---|---:|---:|
| True positives | 58 | 37 |
| False positives | 151 | 73 |
| False negatives | 42 | 63 |
| Precision | 0.2775 | 0.3364 |
| Recall | 0.5800 | 0.3700 |
| F1 | 0.3754 | 0.3524 |

Although the candidate reduced false positives by approximately 51.7%, recall dropped by 21 percentage points.

## 4. Matched-Recall Results

### Primary Target: 58% Recall

IoU threshold: 0.50.

| Metric | Control | Candidate |
|---|---:|---:|
| Confidence cutoff | ~0.3005 | ~0.2064 |
| True positives | 58 | 58 |
| False positives | 151 | 147 |
| Precision | 0.2775 | 0.2829 |
| Wide matches | 43/58 | 43/58 |
| Non-wide matches | 15/42 | 15/42 |

At identical recall, the candidate reduced false positives by only four.

### Secondary Target: 37% Recall

IoU threshold: 0.50.

| Metric | Control | Candidate |
|---|---:|---:|
| Confidence cutoff | ~0.4630 | ~0.3088 |
| True positives | 37 | 37 |
| False positives | 71 | 64 |
| Precision | 0.3426 | 0.3663 |
| Wide matches | 32/58 | 32/58 |
| Non-wide matches | 5/42 | 5/42 |

The candidate reduced false positives by seven at this operating point.

Both recall targets were achieved exactly.

## 5. Tight Localization Analysis

Using the same matched-recall confidence cutoffs, but increasing the matching IoU to 0.75:

| Operating Point | Control Recall | Candidate Recall |
|---|---:|---:|
| Primary 58% IoU 0.50 target | 19% | 13% |
| Secondary 37% IoU 0.50 target | 13% | 6% |

The candidate produced fewer tightly localized crazing detections at both operating points.

## 6. Interpretation

Most of the original fixed-threshold false-positive reduction disappeared once recall was matched.

The results suggest that the candidate primarily shifted crazing prediction confidence downward rather than substantially improving the separation of real defects from background textures.

A modest precision advantage remains at the two evaluated matched-recall operating points.

However, the candidate also exhibits weaker localization at IoU 0.75.

## 7. Final Decision

Do not select hard-negative weight 2.0 as the preferred model configuration.

Preserve the Milestone 16 candidate as an experimental checkpoint and Milestone 17 as a reusable validation-analysis tool.

The leading overall validation model remains the Milestone 14 control, with mAP@0.50:0.95 of 0.364383.

## 8. Saved Artifacts

Analysis directory:

`artifacts/evaluations/neudet-crazing-matched-recall/`

Generated outputs:

- `matched-recall.csv`
- `threshold-curves.csv`
- `summary.json`
- `precision-recall.png`

## 9. Verification and Limitations

- 122 unit tests passed.
- `git diff --check` passed.
- Both checkpoints were evaluated on the same frozen validation split.
- Native detector NMS and score floor were preserved.
- The held-out test split was not evaluated.
- Results are exploratory, based on one seed and validation-selected checkpoints.
- Confidence cutoffs were chosen using validation outcomes.
- The matched-recall comparison does not establish statistical significance.

## 10. Future Research Direction

Prioritize analysis of localization failures and model error patterns before conducting additional loss-weight experiments.

The next phase should focus on translating the research into a reliable end-to-end steel defect detection application, while keeping the held-out test set reserved for final evaluation.
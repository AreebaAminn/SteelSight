
# SteelSight — Milestone 16 Research Results

**Experiment:** Targeted Crazing Hard-Negative Learning  
**Date:** December 16, 2026  
**Status:** Completed — Candidate not selected  
**Dataset:** NEU-DET, 270 validation images

## Research Objective

Reduce false crazing detections by increasing the
classification loss contribution from background ROIs
that the detector considers likely to contain crazing.

## Experimental Setup

Both models resumed from the same epoch-28 checkpoint.

| Setting | Control | Candidate |
|---|---|---|
| Hard-negative weight | 1.0 | 2.0 |
| Hard-negative fraction | 25% | 25% |
| ROI box loss weight | 2.0 | 2.0 |
| Crazing classification weight | 1.0 | 1.0 |
| Focal gamma | 0.0 | 0.0 |
| Resolution | 640 px | 640 px |
| Training epochs | 29–33 | 29–33 |
| Learning rate | 0.00015 | 0.00015 |
| Seed | 42 | 42 |

## Validation Average Precision

| Metric | Control | Candidate |
|---|---:|---:|
| Best epoch | 32 | 33 |
| Overall AP50 | 0.7205 | 0.7077 |
| Overall AP75 | 0.3201 | 0.3330 |
| Overall mAP50:95 | 0.363647 | 0.362449 |
| Crazing AP50 | 0.3729 | 0.3603 |
| Crazing AP75 | 0.0701 | 0.0419 |
| Crazing mAP50:95 | 0.1281 | 0.1182 |

## Crazing Operating-Point Results

Confidence 0.30, IoU 0.50.

| Metric | Control | Candidate |
|---|---:|---:|
| True positives | 58 | 37 |
| False positives | 151 | 73 |
| False negatives | 42 | 63 |
| Precision | 0.2775 | 0.3364 |
| Recall | 0.5800 | 0.3700 |
| F1 | 0.3754 | 0.3524 |
| Wide matches | 43/58 | 32/58 |
| Non-wide matches | 15/42 | 5/42 |

At IoU 0.75, matched crazing objects decreased
from 19 to 6.

## Interpretation

Hard-negative weighting reduced false positives
by approximately 51.7% and improved precision.

However, recall declined by 21 percentage points,
non-wide recall deteriorated substantially, and F1
decreased.

The candidate therefore failed to achieve a better
overall precision-recall balance.

## Final Decision

Retain the standard ROI classification objective
with hard-negative weight 1.0 as the preferred setting.

Preserve hard-negative weighting as an experimental
option, but do not adopt weight 2.0 as the default.

The leading overall validation checkpoint remains
the Milestone 14 control (mAP 0.364383).

## Saved Artifacts

Control:
artifacts/experiments/neudet-crazing-hard-negative/weight-1/best.pt

Candidate:
artifacts/experiments/neudet-crazing-hard-negative/weight-2/best.pt

Comparison:
artifacts/experiments/neudet-crazing-hard-negative/comparison-weight-2-vs-1/

## Limitations

Results use a single seed and validation-based
checkpoint selection.

The fixed confidence threshold does not establish
performance at matched recall levels.

CUDA ROI Align backward may be nondeterministic.

The held-out 270-image test set remains untouched.

## Future Direction

Compare models at matched recall or false-positive
budgets to distinguish score suppression from genuine
improvements in discrimination.

Avoid launching further loss-weight experiments
without evidence of a better precision-recall trade-off.

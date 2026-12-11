 
# SteelSight — Milestone 14 Research Results

## Experiment: Crazing ROI Classification Weight

**Status:** Completed  
**Date:** December 11, 2026  
**Dataset:** NEU-DET  
**Evaluation:** 270 validation images, 643 annotated objects

## 1. Research Objective

Investigate whether increasing the ROI classification loss contribution for crazing improves detection of non-wide crazing defects without significantly increasing false positives or reducing overall detection accuracy.

## 2. Experimental Configuration

Both models resumed from the same Faster R-CNN checkpoint at epoch 28.

| Parameter | Control | Candidate |
|---|---|---|
| Crazing classification weight | 1.0 | 1.5 |
| ROI box regression weight | 2.0 | 2.0 |
| Image resolution | 640 px | 640 px |
| Training epochs | 29–33 | 29–33 |
| Learning rate | 0.00015 | 0.00015 |
| Batch size | 1 | 1 |
| Random seed | 42 | 42 |
| Backbone stages | 2 | 2 |

The training and validation splits were unchanged. The held-out test split was not used.

## 3. Overall Validation Results

| Metric | Control | Candidate |
|---|---:|---:|
| Best epoch | 33 | 32 |
| Overall AP@0.50 | 0.7116 | 0.7197 |
| Overall AP@0.75 | 0.3284 | 0.3211 |
| Overall mAP@0.50:0.95 | 0.364383 | 0.363160 |
| Crazing AP@0.50 | 0.3638 | 0.3887 |
| Crazing AP@0.75 | 0.0429 | 0.0630 |
| Crazing mAP@0.50:0.95 | 0.1235 | 0.1275 |

The candidate improved crazing AP but slightly reduced overall mAP and AP@0.75.

## 4. Non-Wide Crazing Analysis

Evaluation threshold: confidence 0.30, IoU 0.50.

Ground-truth box categories:
- Wide: width/height >= 1.5 (58 objects).
- Non-wide: width/height < 1.5 (42 objects).

| Metric | Control | Candidate |
|---|---:|---:|
| Wide detections | 43/58 | 50/58 |
| Non-wide detections | 14/42 | 20/42 |
| True positives | 57 | 70 |
| False positives | 153 | 215 |
| False negatives | 43 | 30 |
| Precision | 0.2714 | 0.2456 |
| Recall | 0.5700 | 0.7000 |
| F1 score | 0.3677 | 0.3636 |

The candidate increased non-wide recall from 33.3% to 47.6%.

However, it generated 62 additional false positives and slightly reduced F1.

At IoU 0.75, non-wide matches increased only from 0/42 to 1/42, showing that tight localization remains difficult.

## 5. Interpretation

Increasing crazing classification weight improves sensitivity but does not provide a better overall precision–recall balance at the evaluated confidence threshold.

This experiment suggests that classification confidence and false-positive discrimination remain important challenges.

## 6. Final Decision

**Leading overall validation model:**
Classification weight 1.0, epoch 33.

**Higher-recall research candidate:**
Classification weight 1.5, epoch 32.

The candidate is not adopted as the default model.

## 7. Limitations

- Results are based on one random seed.
- Checkpoints were selected using validation performance.
- CUDA ROI Align backward may be nondeterministic.
- The held-out test set has not been evaluated.
- These findings are exploratory and do not establish real-world deployment performance.

## 8. Saved Artifacts

Control:
`artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt`

Candidate:
`artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1.5/best.pt`

Paired comparison:
`artifacts/experiments/neudet-crazing-roi-classification-weight/comparison/comparison.csv`

## 9. Future Research

Investigate whether a controlled ROI focal-loss experiment can improve discrimination between true crazing defects and visually similar surface textures, without increasing false positives.

The original cross-entropy objective should remain available as the control.

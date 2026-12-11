# SteelSight — Milestone 15 Research Results

**Experiment:** Faster R-CNN ROI Focal Loss
**Date:** December 11, 2026
**Status:** Completed — Candidate not selected
**Dataset:** NEU-DET, 270 validation images

## Research Objective

Determine whether multiclass ROI focal loss with gamma 2.0 improves crazing detection precision and reduces false positives compared with standard cross-entropy.

## Experimental Setup

Both models resumed from the same epoch-28 Faster R-CNN checkpoint, using identical training configurations.

| Parameter | Control | Candidate |
|---|---|---|
| ROI focal gamma | 0.0 | 2.0 |
| ROI box loss weight | 2.0 | 2.0 |
| Crazing classification weight | 1.0 | 1.0 |
| Input resolution | 640 px | 640 px |
| Training epochs | 29–33 | 29–33 |
| Batch size | 1 | 1 |
| Learning rate | 0.00015 | 0.00015 |
| Seed | 42 | 42 |

The candidate training was interrupted after epoch 30 and resumed from its saved checkpoint for epochs 31–33.

## Validation Results

| Metric | Control | Candidate |
|---|---:|---:|
| Best epoch | 33 | 32 |
| Overall mAP@0.50:0.95 | 0.364011 | 0.358524 |
| Overall AP@0.75 | 0.3237 | 0.3098 |
| Crazing AP@0.50 | 0.3615 | 0.3478 |
| Crazing AP@0.75 | 0.0452 | 0.0476 |
| Crazing mAP@0.50:0.95 | 0.1228 | 0.1160 |

## Crazing Operating-Point Analysis

Confidence threshold: 0.30.
IoU threshold: 0.50.

| Metric | Control | Candidate |
|---|---:|---:|
| Wide matches | 43/58 | 52/58 |
| Non-wide matches | 13/42 | 24/42 |
| True positives | 56 | 76 |
| False positives | 152 | 355 |
| False negatives | 44 | 24 |
| Precision | 0.2692 | 0.1763 |
| Recall | 0.5600 | 0.7600 |
| F1 | 0.3636 | 0.2863 |

At IoU 0.75, non-wide matches were 0/42 for the control and 4/42 for the candidate, while false positives increased from 197 to 415.

## Interpretation

Focal loss increased crazing sensitivity but generated substantially more false positives.

The candidate's recall improvement did not translate into improved precision, F1, crazing average precision, or overall mAP.

## Final Decision

Retain standard cross-entropy as the preferred ROI classification objective.

Preserve gamma 2.0 as an experimental configuration, but do not select it as the leading detector.

The overall leading model remains the Milestone 14 control with validation mAP 0.364383.

## Saved Checkpoints

Control:
`artifacts/experiments/neudet-roi-focal-loss/gamma-0/best.pt`

Focal candidate:
`artifacts/experiments/neudet-roi-focal-loss/gamma-2-resumed-from-30/best.pt`

Comparison:
`artifacts/experiments/neudet-roi-focal-loss/comparison-gamma0-vs-gamma2/`

## Limitations

Results use a single seed and a fixed validation split. CUDA ROI Align may introduce minor nondeterminism.

Model selection and operating-point analysis use validation data, so the findings are exploratory.

The held-out test set has not been evaluated.

## Future Direction

Investigate targeted hard-negative training or another approach that improves discrimination between real crazing defects and visually similar background textures, rather than simply increasing recall.
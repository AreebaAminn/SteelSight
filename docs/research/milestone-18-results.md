# SteelSight — Milestone 18 final model analysis and selection

**Date:** December 18, 2026

**Status:** Release candidate selected for review before held-out evaluation

## Selection decision

Select the Milestone 14 Faster R-CNN control at epoch 33 (`artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt`). It has the highest observed overall validation mAP@0.50:0.95 of **0.364383**, with AP50 of **0.711570** and AP75 of **0.328419**. All three values reproduced exactly during the Milestone 18 validation check. This is a candidate for human-reviewed inspection research, subject to an independent held-out evaluation and deployment qualification. The [release-candidate specification](../release-candidate.json) records the configuration and [model card](../model-card.md) describes its intended use.

The selection criterion is the established overall COCO mAP@0.50:0.95, supported by AP75, crazing AP and recall, false-positive burden, reproducibility and practical inference requirements. The margin over other recent controls is small (0.000373 over the Milestone 15 gamma-zero control and 0.000736 over the Milestone 16 control). Single-seed validation results cannot establish statistical superiority.

## Evidence and comparability

All experiments below use the seed-42 NEU-DET split with 1,260 training, 270 validation and 270 reserved test images. The manifest hash is `27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4`. Full validation comprises 643 annotated objects, including 100 crazing boxes. The milestone read the validation images and metadata only. [Dataset provenance](../../data/README.md)

- **Verified release-candidate metrics.** Checkpoint SHA-256 `bfd835b62ef18cfd9b5ebd519f8abece28526bb71ca5804dbb1f76718fba2046` matches the saved Milestone 14 comparison. Epoch 33 is the highest strict AP in `history.csv`. One combined pass through the 270 validation images reused `CocoBoxEvaluator`, `ThresholdSweep`, `CrazingSweep` and the existing visual review tools. Every overall and per-class AP value agrees with the saved comparison. Local evidence files are `artifacts/experiments/neudet-crazing-roi-classification-weight/comparison/comparison.csv` (original paired comparison) and `artifacts/evaluations/milestone-18-release-candidate/summary.json` (verified summary).
- **Previously evaluated checkpoints.** Full-run checkpoint hashes, selected epochs, training history maxima and manifest metadata were checked locally. Other AP values come from the saved comparison reports. Dry runs and their subset metrics are excluded. The interrupted epoch-30 focal candidate has history scores and its resumed epoch-32 successor has detailed validation AP.
- **Comparison scope.** All Faster R-CNN rows with detailed AP use the shared `pycocotools` bounding-box protocol (all areas, up to 100 detections, native score floor 0.05 and NMS IoU 0.50). YOLO rows use the same annotations, split, evaluator and detection cap, with a lower confidence floor of 0.001 and framework-specific postprocessing. The YOLO results support a deployment-oriented comparison of the recorded settings. Differences cannot be attributed solely to architecture. Framework-native YOLO validation fitness is excluded from the AP ranking.

## Checkpoints and overall validation performance

Faster R-CNN rows use `fasterrcnn_mobilenet_v3_large_320_fpn`; the resize column records the configured short-side target. YOLO26n uses 320-pixel inputs. Each path is relative to the repository root. AP values are on a 0–1 scale. An em dash marks detailed evidence unavailable for that checkpoint.

| Model / experiment | Checkpoint path | Pixels | Epoch | AP50 | AP75 | mAP50:95 | Crazing AP50 | Crazing AP75 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline, one stage | `artifacts/runs/neudet-baseline-20261207T164249450645Z/best.pt` | 320 | 10 | 0.612615 | 0.181628 | 0.261956 | 0.366440 | 0.024406 |
| Two stages | `artifacts/experiments/neudet-backbone-ablation/stages-2/best.pt` | 320 | 10 | 0.692647 | 0.253470 | 0.315655 | 0.450788 | 0.015396 |
| Extended | `artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt` | 320 | 19 | 0.713106 | 0.269763 | 0.334842 | 0.431611 | 0.046322 |
| Resolution 320 | `artifacts/experiments/neudet-input-resolution/320/best.pt` | 320 | 20 | 0.709626 | 0.279397 | 0.334225 | 0.434434 | 0.046276 |
| Resolution 640 | `artifacts/experiments/neudet-input-resolution/640/best.pt` | 640 | 24 | 0.700338 | 0.274277 | 0.339142 | 0.347978 | 0.012056 |
| ROI box weight 1 | `artifacts/experiments/neudet-roi-box-loss-weight/weight-1/best.pt` | 640 | 28 | 0.697680 | 0.310689 | 0.353211 | 0.396065 | 0.050694 |
| ROI box weight 2 | `artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt` | 640 | 28 | 0.702279 | 0.325207 | 0.357939 | 0.355315 | 0.042659 |
| **Crazing weight 1 (selected)** | `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt` | 640 | 33 | 0.711570 | 0.328419 | **0.364383** | 0.363750 | 0.042936 |
| Crazing weight 1.5 | `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1.5/best.pt` | 640 | 32 | 0.719668 | 0.321122 | 0.363160 | 0.388681 | 0.063045 |
| Focal gamma 0 | `artifacts/experiments/neudet-roi-focal-loss/gamma-0/best.pt` | 640 | 33 | 0.711879 | 0.323742 | 0.364011 | 0.361459 | 0.045216 |
| Focal gamma 2, interrupted (history only) | `artifacts/experiments/neudet-roi-focal-loss/gamma-2/best.pt` | 640 | 30 | 0.700238 | — | 0.357568 | — | — |
| Focal gamma 2, resumed | `artifacts/experiments/neudet-roi-focal-loss/gamma-2-resumed-from-30/best.pt` | 640 | 32 | 0.708825 | 0.309829 | 0.358524 | 0.347775 | 0.047551 |
| Hard-negative weight 1 | `artifacts/experiments/neudet-crazing-hard-negative/weight-1/best.pt` | 640 | 32 | 0.720519 | 0.320091 | 0.363647 | 0.372916 | 0.070056 |
| Hard-negative weight 2 | `artifacts/experiments/neudet-crazing-hard-negative/weight-2/best.pt` | 640 | 33 | 0.707720 | 0.333012 | 0.362449 | 0.360332 | 0.041887 |
| YOLO26n, 10 epochs | `artifacts/yolo/yolo26n-320/ultralytics/weights/best.pt` | 320 | 8 | 0.338348 | 0.147290 | 0.169773 | 0.051311 | 0.008891 |
| YOLO26n cosine-40 | `artifacts/yolo/yolo26n-320-cosine-40/ultralytics/weights/best.pt` | 320 | 23 | 0.317119 | 0.122311 | 0.152813 | 0.000367 | 0.000000 |

Local comparison evidence paths, relative to the repository root, are listed below. These reports and checkpoints reside in Git-ignored storage.

- Backbone — `artifacts/experiments/neudet-backbone-ablation/comparison/comparison.csv`
- Extension — `artifacts/experiments/neudet-backbone-ablation/stages-2-extended/validation-comparison/comparison.csv`
- Resolution — `artifacts/experiments/neudet-input-resolution/comparison/comparison.csv`
- ROI box — `artifacts/experiments/neudet-roi-box-loss-weight/comparison/comparison.csv`
- Crazing weight — `artifacts/experiments/neudet-crazing-roi-classification-weight/comparison/comparison.csv`
- Focal — `artifacts/experiments/neudet-roi-focal-loss/comparison-gamma0-vs-gamma2/comparison.csv`
- Hard-negative — `artifacts/experiments/neudet-crazing-hard-negative/comparison-weight-2-vs-1/comparison.csv`
- YOLO baseline at 0.001 — `artifacts/yolo/yolo26n-320-confidence-diagnostic/conf-0.001/summary.json`
- YOLO cosine-40 — `artifacts/yolo/yolo26n-320-cosine-40/common-coco/summary.json`

The earlier YOLO baseline at confidence 0.05 scored 0.146323 mAP50:95. Both YOLO figures in the table use 0.001 for consistency within the YOLO comparison.

### Class-level AP50:95

| Model / experiment | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline, one stage | 0.0956 | 0.2853 | 0.4011 | 0.3531 | 0.1921 | 0.2444 |
| Two stages | 0.1114 | 0.3385 | 0.4646 | 0.3719 | 0.2810 | 0.3265 |
| Extended | 0.1256 | 0.3521 | 0.4581 | 0.4009 | 0.2908 | 0.3816 |
| Resolution 320 | 0.1289 | 0.3518 | 0.4577 | 0.3988 | 0.2779 | 0.3904 |
| Resolution 640 | 0.0946 | 0.3534 | 0.4683 | 0.3932 | 0.2238 | 0.5016 |
| ROI box weight 1 | 0.1197 | 0.3663 | 0.4916 | 0.3662 | 0.2472 | 0.5283 |
| ROI box weight 2 | 0.1130 | 0.3730 | 0.4885 | 0.3619 | 0.2557 | 0.5556 |
| **Crazing weight 1** | **0.1235** | **0.3923** | **0.4978** | **0.3434** | **0.2750** | **0.5544** |
| Crazing weight 1.5 | 0.1275 | 0.3811 | 0.4973 | 0.3485 | 0.2678 | 0.5569 |
| Focal gamma 0 | 0.1228 | 0.3861 | 0.5008 | 0.3472 | 0.2727 | 0.5545 |
| Focal gamma 2, resumed | 0.1160 | 0.3742 | 0.4969 | 0.3539 | 0.2595 | 0.5507 |
| Hard-negative weight 1 | 0.1281 | 0.3801 | 0.4970 | 0.3472 | 0.2681 | 0.5614 |
| Hard-negative weight 2 | 0.1182 | 0.3888 | 0.4996 | 0.3415 | 0.2733 | 0.5534 |
| YOLO26n, 10 epochs | 0.0163 | 0.1966 | 0.3617 | 0.0200 | 0.1200 | 0.3041 |
| YOLO26n cosine-40 | 0.000086 | 0.1877 | 0.3631 | 0.0511 | 0.1556 | 0.1593 |

For the selected checkpoint, full-precision AP50, AP75 and AP50:95 for all six classes are also saved in the verified local per-class CSV at `artifacts/evaluations/milestone-18-release-candidate/per-class-ap.csv`. Crazing remains the weakest class, and scratches leads across the strict IoU range.

### Inference practicality

The Faster R-CNN checkpoints are approximately 76.1 MB on disk including the saved training state. The selected file contains 76,145,109 bytes. The restored model has 18,955,854 parameters occupying 75,823,416 bytes in FP32. Its exact latency and inference peak memory have yet to be benchmarked. The architecture and size are shared with the earlier Faster R-CNN runs, which provide resource context.

| Previously measured checkpoint | Median ms/image | Timing scope |
| --- | ---: | --- |
| Faster R-CNN one-stage baseline | 36.88 | RGB tensor to CPU detections, batch one |
| Faster R-CNN extended 320 | 43.75 | RGB tensor to CPU detections, batch one |
| Faster R-CNN resolution 640 | 42.45 | RGB tensor to CPU detections, batch one |
| YOLO26n baseline at 0.001 | 20.43 | RGB tensor to CPU detections, batch one |
| YOLO26n cosine-40 at 0.001 | 27.87 | RGB tensor to CPU detections, batch one |
| Resolution pair 320 / 640 | 33.68 / 30.16 | Device-resident model forward only |

The common end-to-end timing scope includes preprocessing, transfers and postprocessing, with five warmups on the RTX 3050 Ti Laptop GPU. Runs occurred in different sessions. The resolution pair has a separate timing scope. The YOLO baseline and cosine-40 files contain 5,418,245 and 5,422,085 bytes, respectively. YOLO is the more compact option in the measured experiments, with a considerable validation AP trade-off. Selected-checkpoint throughput and memory remain unmeasured. The local timing reports are stored at the following paths.

- YOLO baseline timing — `artifacts/yolo/yolo26n-320/common-coco/summary.json`
- YOLO 0.001 timing — `artifacts/yolo/yolo26n-320-confidence-diagnostic/conf-0.001/summary.json`
- Cosine and Faster R-CNN timing — `artifacts/yolo/yolo26n-320-cosine-40/common-coco/summary.json`
- Resolution timing — `artifacts/experiments/neudet-input-resolution/comparison/comparison.json`

## Why alternatives were ranked lower

- The earlier 320-pixel detectors offer stronger AP50 for crazing in some runs, while the 640-pixel continuation has higher overall strict AP and AP75. ROI box weight 2 improved the paired overall strict AP from 0.353211 to 0.357939, providing the parent for the final classification experiments.
- Crazing weight 1.5 improved AP50 and AP75 for crazing and recovered six additional non-wide defects at confidence 0.30 and IoU 0.50. The run added 62 false positives, reduced crazing F1 and lowered overall strict AP. [Milestone 14](milestone-14-results.md)
- Focal gamma 2 raised recall from 56% to 76% in its pair and increased false positives from 152 to 355. Overall strict AP and crazing AP declined. Its gamma-zero control is very close to the selected model. [Milestone 15](milestone-15-results.md)
- The Milestone 16 weight-1 control is a credible alternative with higher crazing AP75 (0.070056), AP50 (0.372916), and two fewer false positives at confidence 0.30, IoU 0.50, while its overall strict AP and AP75 are lower. Weight 2 reached higher overall AP75 (0.333012) but lower strict AP and sharply lower non-wide recall at the fixed cutoff. The matched-recall analysis reduced its FP advantage from 78 at the fixed cutoff to four at 58% recall and seven at 37% recall, with fewer tight matches at both selected cutoffs. [Milestone 16](milestone-16-results.md) · [Milestone 17](milestone-17-results.md)
- Both YOLO26n variants have substantially lower shared overall and crazing AP even at the permissive 0.001 score cutoff. Their smaller checkpoints and previously measured latency are valuable for deployment research, with insufficient detection quality for this selection criterion.

## Final validation error analysis

The existing comparison saved the full validation metrics for the release candidate but its visual examples focus on the weight-1.5 arm. The earlier RPN and ROI audits describe the epoch-28 parent. A single fresh validation inference pass on epoch 33 was needed to establish the selected model's error taxonomy, shape-specific recall, and representative failures with the same native predictions as the AP calculation. The recorded configuration and metrics matched the saved comparison. The audit implementation is preserved in [scripts/milestone_18_audit.py](../../scripts/milestone_18_audit.py). To reproduce the audit on validation, run the following from the repository root using the existing CUDA environment and choose a fresh local output directory.

```powershell
$out = 'artifacts/evaluations/milestone-18-release-candidate-rerun-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff')
& .\.venv\Scripts\python.exe scripts/milestone_18_audit.py --output-dir $out
```

The script rejects an existing output directory. The original results remain in the local directory `artifacts/evaluations/milestone-18-release-candidate/`.

| Scope / IoU at confidence 0.30 | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All classes, 0.50 | 496 | 382 | 147 | 0.5649 | 0.7714 | 0.6522 |
| All classes, 0.75 | 284 | 594 | 359 | 0.3235 | 0.4417 | 0.3734 |
| Crazing, 0.50 | 57 | 153 | 43 | 0.2714 | 0.5700 | 0.3677 |
| Crazing, 0.75 | 11 | 199 | 89 | 0.0524 | 0.1100 | 0.0710 |

| Crazing group (original GT width/height) | GT | IoU 0.50 matches | IoU 0.75 matches |
| --- | ---: | ---: | ---: |
| Wide (≥ 1.5) | 58 | 43 (74.1%) | 11 (19.0%) |
| Non-wide (< 1.5) | 42 | 14 (33.3%) | 0 (0.0%) |

Of the 57 crazing matches at IoU 0.50, 46 have IoU below 0.75. The median matched IoU is 0.6760. Lowering the application cutoff to the native floor recovers 25 of the 43 misses at IoU 0.50; 18 remain unmatched among native detections. At IoU 0.75 it recovers six additional matches, with 83 remaining unmatched. This indicates substantial difficulty predicting accurate box extent as well as confidence-related losses.

| Exclusive false-positive category for predicted crazing | IoU 0.50 | IoU 0.75 |
| --- | ---: | ---: |
| Localization (same-class nearby GT) | 124 | 187 |
| Duplicate (same-class GT already claimed) | 17 | 0 |
| Background (best annotation IoU below 0.10) | 12 | 12 |
| Class confusion | 0 | 0 |
| Class and localization | 0 | 0 |
| Total | 153 | 199 |

At IoU 0.50, about 81% of the crazing false positives fall in the localization category and about 8% fall in the background category. The 124 localization false positives are counted by the overlap-based matching rules in `classify_false_positive`. After checking for duplicates (same-class IoU ≥ 0.50) and class confusion (other-class IoU ≥ 0.50), the rule assigns localization when the greatest same-class annotation IoU falls between 0.10 and 0.50, with the lower boundary inclusive. This is an observed final-detection error category. Attributing individual errors to ROI box regression or other detector stages requires separate stage-level evidence. The categories change as the matching IoU changes. Background here denotes low overlap with annotations in these defect images, so it cannot measure false alarms on genuinely defect-free surfaces. There are five pure class-confusion false positives across all classes at confidence 0.30 and IoU 0.50, including one annotated crazing object overlapped by a patches prediction. The zero pure-confusion count for predicted crazing is consistent with localization and duplicates being the main error categories at this cutoff. The local full sweep, shape-specific curve and class-confusion files are `artifacts/evaluations/milestone-18-release-candidate/sweep.csv`, `artifacts/evaluations/milestone-18-release-candidate/crazing-curve.csv` and `artifacts/evaluations/milestone-18-release-candidate/class-confusions.csv`, respectively.

### RPN and ROI evidence from the parent

Milestone 13 audited the epoch-28 ROI box-weight-2 parent. For its 42 non-wide crazing objects, RPN oracle coverage reached 38/42 at IoU 0.50 and 13/42 at IoU 0.75. At IoU 0.50, 36/42 had a qualifying refined crazing box, 21/42 survived confidence 0.30 and 12/42 matched after postprocessing. Of 26 misses with qualifying proposals, 14 were attributed to low confidence, nine to NMS/filtering, and three to localization, confusion or ambiguous causes. Relaxing crazing NMS to 0.80 at the same confidence increased overall crazing matches from 60 to 70 and false positives from 162 to 909. The local RPN audit, ROI-stage audit and postprocessing report are `artifacts/evaluations/neudet-crazing-proposal-audit/summary.json`, `artifacts/evaluations/neudet-crazing-roi-stage-audit/summary.csv` and `artifacts/evaluations/neudet-crazing-postprocessing/operating-points.csv`, respectively.

The epoch-33 observations are consistent with persistent poor localization and confidence-related losses. The precise division of failures between RPN proposals, ROI classification, refinement and filtering for epoch 33 remains unmeasured. Establishing that attribution would require the existing `steelsight.detection.roi_audit` on this checkpoint's validation images with its native parity checks. The ancestor's stage counts remain historical context, and the final model selection can proceed using directly observed final detections.

### Local failure gallery

Four side-by-side ground-truth and prediction overlays were generated on validation at confidence 0.30 with the existing visual review tool. The images were selected by the observed error category, number of non-wide misses or high prediction confidence. Each image belongs to the frozen validation list. The gallery is stored under Git-ignored `artifacts/evaluations/milestone-18-release-candidate/gallery/`. Redistribution terms remain unverified, so the gallery is for local review.

- `crazing_17.jpg` has two missed non-wide boxes and six unmatched crazing predictions. The predictions are predominantly horizontal. Local image `artifacts/evaluations/milestone-18-release-candidate/gallery/missed-non-wide-crazing_17.png`.
- `crazing_40.jpg` contains a background-category false positive at score 0.619 with maximum annotation IoU 0.059. Local image `artifacts/evaluations/milestone-18-release-candidate/gallery/background-crazing_40.png`.
- `crazing_240.jpg` contains a duplicate prediction at score 0.645 with annotation IoU 0.524. Local image `artifacts/evaluations/milestone-18-release-candidate/gallery/duplicate-crazing_240.png`.
- `crazing_283.jpg` has a match at score 0.817 and IoU 0.598 alongside three missed boxes. Local image `artifacts/evaluations/milestone-18-release-candidate/gallery/loose-match-crazing_283.png`.

## Frozen operating point and next milestone

Use a global application confidence threshold of **0.30**, inclusive, on the native final detections. This favors sensitivity and continuity with Milestones 13–17 for human review. The selected model's validation micro-F1 peaks on the existing grid at 0.55 (0.7087, overall precision 0.7598 and recall 0.6641), but crazing recall is only 0.28 there. At 0.30, overall recall is 0.7714 and crazing recall is 0.57, with the false-positive burden quantified above. Threshold choice reflects the proposed human-review workflow, with no measured production cost function. Both native COCO AP and the fixed application operating point must be retained in the final evaluation. The native score floor (0.05, strict greater-than), NMS IoU (0.50) and 100-detection cap are part of the restored detector. [Frozen configuration](../release-candidate.json)

The manifest checksum identifies split membership. It does not fingerprint every image and annotation or establish dataset redistribution rights. Validation repeatedly guided model and threshold selection, the dataset is small, and training used one seed with possible CUDA ROI Align nondeterminism. The selected model has no independently measured deployment latency or held-out performance.

### Verification

- All 122 existing unit tests passed in the local environment with the optional YOLO dependencies available. `git diff --check` passed. Repository-wide Ruff and mypy reported 27 and 37 existing findings, respectively.
- Verified the SHA-256 hashes of the 13 distinct Faster R-CNN checkpoints in detailed paired reports and both YOLO checkpoints against saved provenance. Checked the available Faster R-CNN histories, including the interrupted focal run. The selected checkpoint's actual SHA-256, epoch, native transform, score floor, NMS, detection cap, all AP values and package versions agree with the frozen specification and saved evidence.
- Checked the four gallery filenames against the validation manifest and the generated artifact paths against Git ignore rules. The selected checkpoint and split manifest remain byte-identical to the recorded provenance. The evaluation code revision at the start of this milestone is `dc1df98251f6b54b943fe621ed310b99c35403d9`, with a pre-existing local documentation edit to Milestone 16.

### Recommended Milestone 19 scope

For Milestone 19, after review and explicit authorization, verify the frozen checkpoint and manifest hashes, implement a held-out-only evaluation entry point using the existing COCO protocol, and evaluate the test split once at the frozen settings. Record overall and per-class AP, application operating-point metrics including shape-specific crazing recall, latency and memory for the selected checkpoint, and failure examples. Keep the final evaluation independent of subsequent threshold and model selection. Qualifying any industrial use would also require representative production images, defect-free cases, appropriate operating costs, and permission for dataset and weights distribution.

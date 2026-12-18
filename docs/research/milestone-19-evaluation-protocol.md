# SteelSight — Milestone 19 independent held-out evaluation protocol

## Status

This document records the protocol fixed before independent evaluation. The release specification has status `frozen_for_test` and preserves its pre-evaluation held-out status `pending_authorization`. Preparation verified the selected checkpoint and manifest hashes, package versions, and restored detector configuration on CPU without a dataset or a forward pass. Synthetic CPU tests exercised the evaluation and serialization. The authorized held-out evaluation subsequently completed, with its outcome recorded separately in the [independent test results](milestone-19-results.md).

## Why the held-out split was reserved

The seed-42 manifest fixes 1,260 training, 270 validation and 270 test images. Validation informed checkpoint selection, experiment comparisons, and choice of the application operating point. Repeated use of validation makes its scores optimistic as an estimate of performance on unseen data. The separate test split provides the independent assessment once the model and protocol have been frozen.

The existing training and validation dataset continues to accept only `train` and `validation`. A dedicated evaluation-only `NEUDETHeldOutDataset` requires explicit authorization and reads only `splits.test`. It shares the RGB decoding, Pascal VOC coordinate conversion and manifest membership checks with the original dataset. Actual held-out JPEG and XML access begins only during the authorized evaluation after provenance checks pass. The manifest checksum fixes membership, with raw image and annotation integrity still dependent on the local dataset snapshot.

## Frozen selection and configuration

The [release-candidate specification](../release-candidate.json) is the source of the frozen settings. The original model-selection commit is `ecd656bc80ac5e5f1420b983b8f36af50ba095c9`. A canonical fingerprint of that committed specification protects its original content, permitting the authorized status and freeze-provenance additions. At preparation, the configuration freeze revision was pending commit. The completed run records `d9b286a58eacbe59ba081e6c187741e71ef611ea` as both the configuration freeze revision and evaluation revision. At evaluation time the CLI resolves the most recent commit affecting the specification if its JSON equals the current file, recording that commit, evaluation HEAD, working-tree status, and the exact specification SHA-256. A null freeze revision indicates that an identical committed specification could not be identified.

| Setting | Frozen value |
| --- | --- |
| Checkpoint (local path) | `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt` |
| Checkpoint SHA-256 | `bfd835b62ef18cfd9b5ebd519f8abece28526bb71ca5804dbb1f76718fba2046` |
| Manifest (local path) | `data/processed/NEU-DET/splits/seed-42.json` |
| Manifest SHA-256 | `27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4` |
| Detector / best epoch | Faster R-CNN MobileNetV3-Large FPN / 33 |
| Model input | RGB FP32 CHW, values in [0, 1], TorchVision normalization |
| Resize | 640 px short side, 640 px long-side cap |
| Native score floor | Strictly greater than 0.05 |
| Native NMS IoU | 0.50 |
| RPN NMS IoU | 0.70 |
| Detection cap | 100 per image |
| Application confidence | At least 0.30, applied after native postprocessing |
| Operating-point IoUs | 0.50 and 0.75 |
| Class mapping | Background 0, crazing 1, inclusion 2, patches 3, pitted_surface 4, rolled-in_scale 5, scratches 6 |
| Evaluation device and precision | CUDA, batch size 1, FP32 |

The verified validation reference remains AP50 0.711570, AP75 0.328419, and mAP50:95 0.364383. These are validation results used in selection. See the [model card](../model-card.md) and [Milestone 18 analysis](milestone-18-results.md).

## Authorized evaluation procedure

Before evaluation, the protocol specified the following authorized invocation from the project root in PowerShell with the pinned CUDA environment. The committed freeze allows the report to resolve its Git revision, the timestamp selects a fresh local output directory, and the authorization flag initiates evaluation of the actual held-out images. This command is retained as the historical protocol for the completed run.

```powershell
$out = 'artifacts/evaluations/milestone-19-final-test-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff')
& .\.venv\Scripts\python.exe -m steelsight.detection.final_evaluation --run-final-test --output-dir $out
```

The evaluator checks authorization, frozen status, the original selection fingerprint, artifact SHA-256 values, pinned software versions, checkpoint metadata, class mapping, predictor size, restored preprocessing and native postprocessing. It reserves a fresh directory under Git-ignored `artifacts/` before constructing the held-out loader. The loader validates membership, disjointness and count, with JPEG/XML decoding performed lazily. An existing directory is rejected. `run-status.json` remains `incomplete` until all reports have been written, allowing a failed run to be distinguished from a completed evaluation.

Each of the 270 test images receives one batch-one inference pass in evaluation mode with gradients disabled. The same original-coordinate predictions feed the established COCO evaluator and fixed-threshold matching utilities. AP uses all native predictions. Confidence 0.30 applies only to operating-point metrics and review overlays. Matching is stable descending-score, one-to-one within each image and class, with the highest available IoU and annotation order for ties. Crazing shape groups use original ground-truth width/height, with wide at or above 1.5 and non-wide below 1.5. Error categories follow the existing overlap-based rules.

Five synthetic 200 × 200 RGB inputs warm up the detector without consuming test images. Batch-one latency measures synchronized wall-clock time from decoded CPU RGB tensors to CPU detections, including preprocessing, transfers, native filtering and postprocessing. It excludes disk I/O, warmup, metric computation and gallery rendering. The report records median, mean and 95th-percentile latency, timed image count, CUDA hardware and runtime, and peak PyTorch allocated and reserved memory after resetting peak counters following warmup. The GPU peak covers the model and measured inference allocations; it does not measure total system or process memory.

## Output files and metrics

All generated results remain in the chosen local Git-ignored directory.

| File | Contents |
| --- | --- |
| `summary.json`, `summary.csv` | Overall and six per-class AP50, AP75, AP50:95. JSON also records configuration, artifact hashes, code and environment provenance, operational metrics, resource observations and review examples. |
| `operating-points.csv` | Overall and per-class TP, FP, FN, precision, recall, F1, matched IoU and aggregate exclusive FP categories at confidence 0.30 and IoUs 0.50 and 0.75. |
| `crazing-shapes.csv` | Wide and non-wide GT support and matched counts and recall at the fixed operating point. |
| `class-confusions.csv` | Counts of the pure class-confusion category, by ground-truth and predicted class. |
| `visualizations/` | Local representative review overlays from the already collected detections at confidence 0.30 (up to two examples per review category). |
| `run-status.json` | Whether the run completed and the associated specification SHA-256. |

The evaluator produces fixed test measurements. It does not search for optimal thresholds, compare candidate checkpoints, update optimizer state, or use test performance to select a model. Interpretation and operational qualification follow the independent evaluation. Any later model or threshold change informed by these results requires a separate untouched evaluation dataset for an independent performance claim.

## Preparation verification

During preparation, the committed selection fingerprint, checkpoint and manifest hashes, pinned software, and restored FP32 transform, predictor, RPN and ROI postprocessing were verified without instantiating a real dataset. All 136 unit tests passed, including 11 new tests on synthetic fixtures or mocked objects. The CLI help and missing-authorization rejection were checked without real held-out access. The subsequently completed evaluation's latency, memory observations and results are documented in the [independent test results](milestone-19-results.md). The local raw dataset's per-image integrity and redistribution rights remain unresolved, and a single seeded checkpoint with warning-mode CUDA determinism has limited reproducibility across environments.

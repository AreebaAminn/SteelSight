# SteelSight release-candidate model card

**Candidate:** Faster R-CNN MobileNetV3-Large FPN, 640 px, Milestone 14 control (epoch 33)

**Status:** Frozen release candidate independently evaluated on the held-out test split

**Configuration:** [Machine-readable release specification](release-candidate.json)

## Intended use

SteelSight detects visible steel-surface defects in still images and presents candidate bounding boxes, categories and confidence scores for human inspection. The candidate supports a computer vision research and portfolio application on images resembling NEU-DET. The application operating point prioritizes review sensitivity with an explicitly measured false-positive burden.

Appropriate uses include interactive inspection examples, human-reviewed defect triage, and reproducible research evaluation. Industrial acceptance or rejection decisions, automated safety-critical quality control, defect severity measurement, pixel-level segmentation, and inspection of unseen materials or imaging conditions require separate qualification. A detection score represents the detector's confidence and has no established calibrated probability interpretation in this project.

## Categories and prediction format

| Detector ID | Category |
| ---: | --- |
| 0 | Background (reserved internal class) |
| 1 | `crazing` |
| 2 | `inclusion` |
| 3 | `patches` |
| 4 | `pitted_surface` |
| 5 | `rolled-in_scale` |
| 6 | `scratches` |

The model returns foreground categories, confidence scores and original-image zero-based XYXY bounding boxes. The input is a three-channel RGB image tensor in `[0, 1]` with FP32 precision. TorchVision handles normalization and resizes the short side to 640 pixels with a 640-pixel long-side limit. Original NEU-DET images are 200 × 200 pixels, so resizing increases the computational grid without adding captured image detail.

## Dataset and training

The local NEU-DET snapshot contains 1,800 steel-surface JPEGs with Pascal VOC bounding-box annotations in six categories. The seed-42 manifest fixes 1,260 training, 270 validation and 270 held-out test images. Validation comprises 643 annotated objects. Manifest SHA-256 is `27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4`. [Data guide](../data/README.md)

The model is built with TorchVision's `fasterrcnn_mobilenet_v3_large_320_fpn` architecture and a seven-class predictor, initialized in the original training lineage from COCO_V1 weights. The selected run continued epochs 29–33 from the epoch-28 ROI box-weight-2 checkpoint, restoring the optimizer and RNG streams. It used two trainable MobileNetV3 stages, batch size one, SGD at `0.00015`, and ROI box regression weight `2.0`. Crazing classification weight is `1.0` and the effective focal gamma and hard-negative weight are `0.0` and `1.0` respectively. This yields 18,955,854 parameters.

The verified checkpoint is `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt`, SHA-256 `bfd835b62ef18cfd9b5ebd519f8abece28526bb71ca5804dbb1f76718fba2046`. It was trained with PyTorch 2.11.0+cu128 and TorchVision 0.26.0+cu128 on an NVIDIA RTX 3050 Ti Laptop GPU. The release specification records the remaining environment and code provenance.

## Validation results

Results were reproduced on the 270 seed-42 validation images with the shared COCO bounding-box evaluator, all areas and up to 100 detections. The overall metrics average AP across the six foreground classes. AP50 uses IoU 0.50, AP75 uses IoU 0.75, and AP50:95 averages ten IoU thresholds between 0.50 and 0.95.

| Class | Objects | AP50 | AP75 | AP50:95 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 643 | **0.711570** | **0.328419** | **0.364383** |
| crazing | 100 | 0.363750 | 0.042936 | 0.123543 |
| inclusion | 166 | 0.769283 | 0.378523 | 0.392260 |
| patches | 134 | 0.845811 | 0.487141 | 0.497765 |
| pitted_surface | 64 | 0.708716 | 0.243249 | 0.343409 |
| rolled-in_scale | 100 | 0.689500 | 0.177851 | 0.274966 |
| scratches | 79 | 0.892363 | 0.640811 | 0.554355 |

At the proposed user-facing confidence of 0.30 and IoU 0.50, overall precision is 56.49%, recall 77.14% and F1 0.6522. Crazing precision is 27.14%, recall 57%, and F1 0.3677 (57 TP, 153 FP and 43 FN). Evaluation AP uses the detector's complete native outputs. Human review applies the inclusive 0.30 confidence threshold after the detector's native 0.05 score filter, 0.50 NMS IoU and 100-detection cap.

These results characterize validation performance. The validation split informed checkpoint and threshold selection. The completed independent evaluation uses the 270 reserved images with the frozen configuration. [Milestone 18 research report](research/milestone-18-results.md)

## Independent held-out test results

Milestone 19 completed evaluation of the same epoch-33 checkpoint on 270 held-out images with 633 annotated objects. COCO AP uses native detector outputs under the frozen settings. The completed run's specification SHA-256 matches the original frozen release record.

| Class | Objects | AP50 | AP75 | AP50:95 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 633 | **0.733572** | **0.335210** | **0.371378** |
| crazing | 112 | 0.362888 | 0.039510 | 0.114912 |
| inclusion | 158 | 0.689805 | 0.293985 | 0.345596 |
| patches | 122 | 0.867566 | 0.579600 | 0.508170 |
| pitted_surface | 66 | 0.896898 | 0.453213 | 0.519860 |
| rolled-in_scale | 86 | 0.664912 | 0.172051 | 0.251915 |
| scratches | 89 | 0.919363 | 0.472901 | 0.487813 |

At the frozen confidence threshold of 0.30, the independent test operating-point results are as follows.

| Scope / IoU | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall, 0.50 | 495 | 406 | 138 | 0.5494 | 0.7820 | 0.6454 |
| Overall, 0.75 | 276 | 625 | 357 | 0.3063 | 0.4360 | 0.3598 |
| Crazing, 0.50 | 68 | 161 | 44 | 0.2969 | 0.6071 | 0.3988 |
| Crazing, 0.75 | 15 | 214 | 97 | 0.0655 | 0.1339 | 0.0880 |

At IoU 0.50, wide crazing recall is 53/74 (71.6%) and non-wide recall is 15/38 (39.5%). At IoU 0.75, the groups match 14/74 (18.9%) and 1/38 (2.6%), respectively. Overlap-based matching assigns 135 of 161 crazing false positives to localization at IoU 0.50. The independent test confirms persistent difficulty with tight crazing localization and non-wide defects.

Overall strict AP increased from validation 0.364383 to test 0.371378, with differences across individual classes and class supports. The test result is an independent estimate on the local NEU-DET holdout for the frozen model. Generalization beyond the dataset's imaging domain and statistical uncertainty across seeds remain unmeasured.

The completed test run recorded mean latency of 45.418 ms/image, median 40.506 ms/image, and p95 70.602 ms/image on the RTX 3050 Ti Laptop GPU. Peak PyTorch GPU memory was 195.951 MiB allocated and 240.000 MiB reserved. Timing covers decoded CPU RGB tensor to CPU detections at batch size one, after five synthetic warmups. Image and annotation I/O, metrics and gallery rendering are excluded. Full application latency on the independent test split remains unmeasured.

See the [independent test report](research/milestone-19-results.md) for all reported metrics, error categories, resource observations and provenance. The recorded specification remains the original pre-evaluation snapshot. Run completion is recorded separately in the local artifact `artifacts/evaluations/milestone-19-final-test-20261218-210956473/run-status.json`.

## Important failure modes

- **Crazing localization.** At confidence 0.30, overlap-based matching assigns 124 of 153 crazing false positives to the localization category at IoU 0.50. The category uses final detection and annotation overlap. Attribution to specific detector stages, including ROI box regression, remains unverified for this checkpoint. Only 11/100 crazing annotations match at IoU 0.75. Broad predictions may cover a nearby defect while failing to match its annotated extent.
- **Shape bias and misses.** At IoU 0.50, wide crazing recall is 43/58 (74.1%) while non-wide recall is 14/42 (33.3%). At IoU 0.75, the non-wide group has zero matches. Small or tall instances require especially careful review.
- **Duplicates and low-overlap detections.** Seventeen crazing false positives are duplicates at IoU 0.50 and 12 have IoU below 0.10 with every annotation. These counts measure errors against the dataset boxes. Manual review remains important for ambiguous texture and annotations.
- **Class confusion.** Pure class-confusion counts are comparatively low at the selected cutoff. One annotated crazing object overlaps a false patches prediction at IoU 0.50. The parent-stage audit also identified classification confidence and suppression losses, with exact stage attribution for this selected checkpoint pending further research.

The local failure gallery at `artifacts/evaluations/milestone-18-release-candidate/gallery/` (relative to the repository root) accompanies the research report with missed non-wide defects, duplicate predictions, background-category false positives, and loose localization. Its outputs are treated as local artifacts because the dataset redistribution license has yet to be confirmed.

## Limitations and deployment considerations

- A single seed and small, fixed dataset support the reported results. Repeated validation selection can overstate generalization. CUDA ROI Align backward can vary despite restored RNG states.
- The dataset consists of defect images from a limited imaging domain. Performance on defect-free steel, new production lines, different cameras and lighting, and larger real-world surfaces remains unknown. The model's outputs are boxes, with no validated physical defect dimensions or severity labels.
- Selected-checkpoint inference latency and GPU memory have been measured in the specified test environment and timing scope. The serialized file is 76.15 MB including training state. Earlier same-family 640-pixel checkpoints have recorded latency under other run conditions documented in the validation research report. Milestone 21 measured synthetic CPU application latency and process memory separately in the local development environment. Independent test application latency and production-host resource requirements remain unmeasured. See the [deployment guide](deployment.md).
- Human review, domain-specific acceptance criteria, performance testing on representative production data, and confirmation of dataset and model redistribution rights are necessary for industrial release.

The release candidate remains frozen using the specification's checksum, class map, input transform, native detector settings and application operating point. The [Milestone 19 evaluation protocol](research/milestone-19-evaluation-protocol.md) defines the authorization and reporting procedure. Deployment qualification remains subject to operational review and representative production evaluation.

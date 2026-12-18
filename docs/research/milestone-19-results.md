# SteelSight — Milestone 19 independent held-out test results

**Status:** Completed. Results verified against the saved evaluation reports.

The frozen Milestone 14 Faster R-CNN control achieved **0.371378 mAP@0.50:0.95**, **0.733572 AP50** and **0.335210 AP75** on 270 held-out NEU-DET images with 633 annotations. Overall strict AP was 0.006995 higher than the validation reference. Crazing remained the weakest class, particularly at IoU 0.75. This report records the independent evaluation of the selected model at its frozen operating point.

## Evidence and model identity

The completed run is stored at the repository-relative local path `artifacts/evaluations/milestone-19-final-test-20261218-210956473/`. Its `run-status.json` records `completed`, split `test`, and specification SHA-256 `58779da46380570732d0bf7baed8400615b780b6c3a558e66b6a4c711931689c`, which matches the current frozen specification. `summary.json`, `summary.csv`, `operating-points.csv`, `crazing-shapes.csv` and `class-confusions.csv` agree. This documentation was prepared from those existing records. The completion marker establishes the outcome of the authorized run. The specification remains the pre-evaluation record with its original `pending_authorization` field.

| Frozen setting | Verified value |
| --- | --- |
| Architecture | `fasterrcnn_mobilenet_v3_large_320_fpn` |
| Checkpoint (local path) | `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt` |
| Checkpoint SHA-256 | `bfd835b62ef18cfd9b5ebd519f8abece28526bb71ca5804dbb1f76718fba2046` |
| Selected epoch | 33 |
| Manifest (local path) | `data/processed/NEU-DET/splits/seed-42.json` |
| Manifest SHA-256 | `27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4` |
| Resize / precision | 640 px short side and long-side cap, FP32 |
| Native score floor | Strictly greater than 0.05 |
| ROI NMS IoU / RPN NMS IoU | 0.50 / 0.70 |
| Detected boxes per image | Capped at 100 |
| Application confidence | Inclusive cutoff of 0.30 after native postprocessing |

The current checkpoint and manifest file hashes independently match the saved run. The saved class mapping, model transform and evaluation settings agree with the [frozen release specification](../release-candidate.json). Model selection and threshold selection occurred on validation before this evaluation.

## Independent evaluation protocol

The evaluator used the frozen seed-42 held-out split of 270 images, disjoint from the 1,260 training and 270 validation images. Each held-out image received one batch-one inference pass. The image loader produces three-channel RGB FP32 tensors with values in [0, 1] and preserves original-image, zero-based XYXY pixel-edge target coordinates. TorchVision applies its recorded normalization, resize and native postprocessing.

The COCO evaluator (`pycocotools` bounding-box AP, all areas, maximum 100 detections per image) receives all native predictions. AP50 and AP75 use IoU thresholds 0.50 and 0.75, respectively, and mAP50:95 averages ten IoU thresholds from 0.50 through 0.95. For operational counts, the fixed application threshold of 0.30 filters the native detections. Matching is per image and class, with predictions in stable descending-score order and one-to-one assignments to the highest-IoU available annotation meeting the threshold. Wide crazing targets have original width/height ≥ 1.5. Full methodology is in the [evaluation protocol](milestone-19-evaluation-protocol.md).

## Overall and per-class test AP

AP is on a 0–1 scale. Image counts within classes overlap because some images have more than one annotated class.

| Class | Images | Annotations | AP50 | AP75 | AP50:95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **270** | **633** | **0.733572** | **0.335210** | **0.371378** |
| crazing | 45 | 112 | 0.362888 | 0.039510 | 0.114912 |
| inclusion | 58 | 158 | 0.689805 | 0.293985 | 0.345596 |
| patches | 51 | 122 | 0.867566 | 0.579600 | 0.508170 |
| pitted_surface | 45 | 66 | 0.896898 | 0.453213 | 0.519860 |
| rolled-in_scale | 45 | 86 | 0.664912 | 0.172051 | 0.251915 |
| scratches | 45 | 89 | 0.919363 | 0.472901 | 0.487813 |

Pitted surface leads the strict AP metric, scratches leads AP50, and patches leads AP75. Crazing's AP75 of 0.039510 indicates pronounced difficulty with tight localization.

### Validation versus held-out test

The validation reference is the reproduced Milestone 18 result for this same checkpoint. The two splits each have 270 images, with 643 validation and 633 test annotations. Differences are computed from the full-precision saved metrics, with values rounded for display.

| Scope / metric | Validation | Held-out test | Test − validation |
| --- | ---: | ---: | ---: |
| Overall AP50 | 0.711570 | 0.733572 | +0.022002 |
| Overall AP75 | 0.328419 | 0.335210 | +0.006791 |
| Overall mAP50:95 | 0.364383 | 0.371378 | +0.006995 |
| Crazing AP50 | 0.363750 | 0.362888 | −0.000862 |
| Crazing AP75 | 0.042936 | 0.039510 | −0.003426 |
| Crazing AP50:95 | 0.123543 | 0.114912 | −0.008631 |

| Class | Validation AP50:95 | Test AP50:95 | Test − validation |
| --- | ---: | ---: | ---: |
| crazing | 0.123543 | 0.114912 | −0.008631 |
| inclusion | 0.392260 | 0.345596 | −0.046664 |
| patches | 0.497765 | 0.508170 | +0.010405 |
| pitted_surface | 0.343409 | 0.519860 | +0.176451 |
| rolled-in_scale | 0.274966 | 0.251915 | −0.023051 |
| scratches | 0.554355 | 0.487813 | −0.066542 |

The 0.70 percentage-point increase in overall mAP50:95 is consistent with similar aggregate validation and held-out accuracy. Individual class differences are larger, especially the increase for pitted surface and declines for scratches and inclusion. These are observations on distinct image sets with different class supports. The study contains one selected checkpoint and one held-out split, with no statistical significance estimate. [Validation analysis](milestone-18-results.md)

## Operating-point test performance

All rows use confidence ≥ 0.30 after native postprocessing. Precision, recall and F1 are proportions on a 0–1 scale. Overall counts are micro-aggregates over the six classes. Matching is performed independently at both IoUs.

| IoU | Class | TP | FP | FN | Precision | Recall | F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | **Overall** | **495** | **406** | **138** | **0.5494** | **0.7820** | **0.6454** |
| 0.50 | crazing | 68 | 161 | 44 | 0.2969 | 0.6071 | 0.3988 |
| 0.50 | inclusion | 113 | 67 | 45 | 0.6278 | 0.7152 | 0.6686 |
| 0.50 | patches | 110 | 56 | 12 | 0.6627 | 0.9016 | 0.7639 |
| 0.50 | pitted_surface | 57 | 19 | 9 | 0.7500 | 0.8636 | 0.8028 |
| 0.50 | rolled-in_scale | 68 | 77 | 18 | 0.4690 | 0.7907 | 0.5887 |
| 0.50 | scratches | 79 | 26 | 10 | 0.7524 | 0.8876 | 0.8144 |
| 0.75 | **Overall** | **276** | **625** | **357** | **0.3063** | **0.4360** | **0.3598** |
| 0.75 | crazing | 15 | 214 | 97 | 0.0655 | 0.1339 | 0.0880 |
| 0.75 | inclusion | 68 | 112 | 90 | 0.3778 | 0.4304 | 0.4024 |
| 0.75 | patches | 78 | 88 | 44 | 0.4699 | 0.6393 | 0.5417 |
| 0.75 | pitted_surface | 36 | 40 | 30 | 0.4737 | 0.5455 | 0.5070 |
| 0.75 | rolled-in_scale | 28 | 117 | 58 | 0.1931 | 0.3256 | 0.2424 |
| 0.75 | scratches | 51 | 54 | 38 | 0.4857 | 0.5730 | 0.5258 |

At IoU 0.50, validation overall precision was 0.5649, recall 0.7714 and F1 0.6522. Test precision is lower and recall slightly higher, yielding a similar F1 of 0.6454. For crazing, test precision, recall and F1 exceed their validation values of 0.2714, 0.5700 and 0.3677 at the fixed operating point. The test has 112 crazing objects versus 100 in validation. The candidate still produces 161 false positives and misses 44 annotated crazing instances on the held-out split.

### Crazing shape and localization

| Shape | Validation GT | Validation IoU 0.50 matches | Validation IoU 0.75 matches | Test GT | Test IoU 0.50 matches | Test IoU 0.75 matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 100 | 57 (57.0%) | 11 (11.0%) | 112 | 68 (60.7%) | 15 (13.4%) |
| Wide | 58 | 43 (74.1%) | 11 (19.0%) | 74 | 53 (71.6%) | 14 (18.9%) |
| Non-wide | 42 | 14 (33.3%) | 0 (0.0%) | 38 | 15 (39.5%) | 1 (2.6%) |

Wide targets remain easier to detect. At IoU 0.50, 54 of 68 matched test crazing objects have IoU below 0.75, with median matched IoU of 0.6414. Matching again at IoU 0.75 finds only 15/112 annotations, including 1/38 non-wide annotations. The higher overlap requirement changes which predictions are assigned to ground truths. The results reinforce that non-wide detection and accurate box extent are persistent weaknesses on independent data.

### False-positive categories

The evaluator assigns exclusive categories to unmatched predictions based on annotation overlap using the established precedence in [operating_points.py](../../src/steelsight/detection/operating_points.py). A duplicate has qualifying same-class overlap with an already claimed target. Pure class confusion follows for a qualifying different-class overlap. Localization and class-and-localization cover nearby same-class and different-class annotations, respectively, below the matching IoU but at or above 0.10. Background denotes insufficient annotation overlap. These categories describe output geometry and matching. Attribution to internal components such as the RPN or ROI box regression requires stage-level evidence.

| Category | Overall IoU 0.50 | Crazing IoU 0.50 | Overall IoU 0.75 | Crazing IoU 0.75 |
| --- | ---: | ---: | ---: | ---: |
| Duplicate | 43 | 16 | 0 | 0 |
| Class confusion | 4 | 0 | 1 | 0 |
| Localization | 287 | 135 | 549 | 204 |
| Class and localization | 0 | 0 | 3 | 0 |
| Background | 72 | 10 | 72 | 10 |
| **Total FP** | **406** | **161** | **625** | **214** |

At IoU 0.50, localization accounts for 70.7% of overall false positives and 83.9% of crazing false positives. At IoU 0.75, 204 of 214 crazing false positives are categorized as localization. Overlap-based background counts reflect the existing annotations on defect images. Performance on genuinely defect-free steel remains unmeasured.

The pure class-confusion pairs at IoU 0.50 are inclusion GT with a patches prediction (1), patches GT with an inclusion prediction (2), and pitted_surface GT with a patches prediction (1). At IoU 0.75, patches GT with an inclusion prediction accounts for the single pure-confusion error. The saved run also contains eight review overlays in its local Git-ignored `visualizations/` directory.

## Inference resources

All numbers in this section are taken directly from `summary.json` under `resources` for the selected checkpoint's test evaluation.

| Measurement | Recorded value |
| --- | ---: |
| Images timed | 270 |
| Mean latency | 45.418 ms/image |
| Median latency | 40.506 ms/image |
| p95 latency | 70.602 ms/image |
| Peak PyTorch GPU allocated memory | 195.951 MiB |
| Peak PyTorch GPU reserved memory | 240.000 MiB |
| GPU total memory | 4095.500 MiB |
| Batch size | 1 |
| Synthetic warmup passes | 5 |

Hardware was an NVIDIA GeForce RTX 3050 Ti Laptop GPU with CUDA runtime 12.8. Five synthetic zero-valued RGB 200 × 200 inputs warmed up the model before measured inference. CUDA was synchronized for timing. Synchronization and timing cover the path from decoded CPU RGB tensors to CPU detections, including model preprocessing, device transfers and native postprocessing. Image and annotation I/O, warmup, metric computation and gallery rendering are excluded. The protocol resets PyTorch peak memory tracking following warmup. Allocated and reserved memory are framework counters for GPU allocations and caching, respectively. The results establish latency and memory use for the tested checkpoint and execution scope. Full application latency, system-wide memory consumption and performance on other hardware remain open measurements.

## Software and Git provenance

| Component | Recorded version |
| --- | --- |
| Python | 3.11.0 |
| PyTorch | 2.11.0+cu128 |
| TorchVision | 0.26.0+cu128 |
| CUDA runtime | 12.8 |
| NumPy | 2.4.6 |
| Pillow | 13.0.0 |
| pycocotools | 2.0.11 |
| Matplotlib | 3.10.8 |

| Revision or state | Recorded value |
| --- | --- |
| Checkpoint training revision (frozen specification) | `c68840ac8d26d432874bd3dd0a82eea995997c8e` |
| Original model-selection revision | `ecd656bc80ac5e5f1420b983b8f36af50ba095c9` |
| Configuration freeze revision | `d9b286a58eacbe59ba081e6c187741e71ef611ea` |
| Evaluation revision | `d9b286a58eacbe59ba081e6c187741e71ef611ea` |
| Evaluation working tree dirty | `false` |

The run resolved the committed configuration freeze and recorded a clean evaluation working tree. All required reported model, manifest, specification, software and Git provenance fields are present. The saved summary provides the GPU name, total memory and CUDA runtime. Host CPU, operating-system build, NVIDIA driver version, and explicit start/end timestamps are absent. The run identifier includes the timestamped directory suffix. These omissions limit exact hardware and wall-clock reproduction.

## Limitations and outcome

- The selected model's independent result is based on one fixed holdout from the same local NEU-DET image domain. External production surfaces, lighting conditions, larger real-world images, and defect-free inputs need separate qualification. The manifest checksum verifies split membership; individual image and annotation hashes are unavailable.
- The model has relatively weak crazing localization and substantial false-positive burden at the frozen 0.30 confidence threshold. Human review remains necessary for defect triage. The overlap-based error taxonomy cannot establish component-level causes of the errors.
- The selected checkpoint is one training realization. CUDA ROI Align backward can introduce variation between training runs, and the differences between validation and test have no multi-seed uncertainty estimate.
- Latency and peak memory observations describe the specified test environment and timing scope. Operational latency, system resources, and performance across hardware require separate measurement. Dataset and model redistribution rights remain unresolved.

Milestone 19 completes the independent held-out evaluation of the frozen model. The selected checkpoint, thresholds and split remain fixed. Any data-dependent revision after this evaluation would require fresh independent evaluation data for a new generalization claim. The completed results support the research and human-review use described in the [model card](../model-card.md).

# SteelSight Faster R-CNN experiments on NEU-DET

## Summary

Unfreezing a second MobileNetV3 backbone stage increased validation mAP@0.50:0.95 from **0.261956** to **0.315655** after ten epochs. Extending the two-stage model with a reduced learning rate raised the best score to **0.334842** at epoch 19. In a subsequent paired experiment, the 640-pixel arm increased mAP@0.50:0.95 from **0.334225** to **0.339142** relative to the 320-pixel arm. Overall AP@0.75 and the AP@0.75 scores for crazing and rolled-in scale fell, while scratches improved. The resolution results support class-dependent trade-offs on this validation split.

## Dataset and evaluation protocol

The local NEU-DET snapshot comprises 1,800 original 200 × 200 steel-surface JPEGs with Pascal VOC XML annotations. The classes in canonical order are `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`. SteelSight assigns foreground IDs 1–6 and reserves 0 for Faster R-CNN background. The loader converts images to RGB and VOC boxes to original-image, zero-based XYXY pixel-edge coordinates. It subtracts one from the inclusive starting coordinates and retains the inclusive maxima as the right and bottom pixel edges.

`data/processed/NEU-DET/splits/seed-42.json` fixes the split at 1,260 training, 270 validation, and 270 held-out test images. The verified SHA-256 is `27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4`. The validation set includes 643 labeled objects. Class image counts overlap because an image can contain multiple classes. The test set remains reserved for final evaluation. The local artifacts establish the split and label schema. They contain no verified upstream release identifier or dataset redistribution terms.

All checkpoint comparisons use SteelSight’s `CocoBoxEvaluator` (`pycocotools` 2.0.11), bounding-box AP over all object sizes, and up to 100 detections per image. AP@0.75 requires tighter overlap than AP@0.50. AP@0.50:0.95 averages ten IoU thresholds at intervals of 0.05. The detector kept a 0.05 score threshold and 0.50 NMS IoU for these comparisons. Each run selected its best checkpoint by validation mAP@0.50:0.95. The recorded environment was Windows, Python 3.11.0, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, and an NVIDIA RTX 3050 Ti Laptop GPU with 4 GB VRAM.

## Hypotheses and controls

| Experiment | Hypothesis and treatment | Recorded controls |
| --- | --- | --- |
| One-stage baseline | Test whether a lightweight COCO-pretrained Faster R-CNN can learn six NEU-DET classes. Train the final MobileNetV3 backbone stage. | `fasterrcnn_mobilenet_v3_large_320_fpn`, `COCO_V1`, seven output classes including background, 320-pixel short side with a 640-pixel long-side cap, SGD at 0.001, batch size 1, seed 42, FP32, ten epochs. |
| Two-stage ablation | Allow one additional MobileNetV3 stage to adapt to steel textures and improve localization. | Same model family, initialization, detection head, input transform, split, ten-epoch budget, seed, SGD rate, batch size, and evaluator. The runs record different repository revisions. |
| Extended two-stage training | Test whether more updates with a lower learning rate improve overall AP and tight localization. | Restored model and optimizer from the epoch-10 two-stage checkpoint. Ran epochs 11–20 at a starting LR of 0.0003 with validation plateau scheduling. Effective LR was 0.00015 for epochs 18–20. The legacy parent supplied no RNG snapshot, so the extension used the recorded seed and epoch-derived shuffle initialization. |
| Paired 320 / 640 ablation | Test whether a finer resize grid improves localization, especially for crazing and rolled-in scale. | Both arms restored the same epoch-19 weights, SGD state, and RNG state. Both ran epochs 20–24 with batch size 1, two trainable stages, FP32, seed 42, fixed LR 0.00015, and matching postprocessing. Only the short-side target varied. Each arm selected its own best epoch. |

## Selected checkpoints and overall validation AP

| Configuration | Trained epochs | Best epoch | AP@0.50 | AP@0.75 | AP@0.50:0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| One stage, 320 px | 1–10 | 10 | 0.612615 | 0.181628 | 0.261956 |
| Two stages, 320 px | 1–10 | 10 | 0.692647 | 0.253470 | 0.315655 |
| Extended two stages, 320 px | 11–20 | 19 | 0.713106 | 0.269763 | 0.334842 |
| Paired reference, 320 px | 20–24 | 20 | 0.709626 | 0.279397 | 0.334225 |
| Paired candidate, 640 px | 20–24 | 24 | 0.700338 | 0.274277 | 0.339142 |

| Configuration | Checkpoint path relative to the project root | Checkpoint SHA-256 |
| --- | --- | --- |
| One stage | `artifacts/runs/neudet-baseline-20261207T164249450645Z/best.pt` | `c4fdee8930bb951594aabe99906dd4018a5f7e43adfb1e0aff47be74f3bba982` |
| Two stages | `artifacts/experiments/neudet-backbone-ablation/stages-2/best.pt` | `bbfb6f37837398ffb95fe3225b770d5682002f5ecf0ce40a7a0e6da907a99faa` |
| Extended two stages | `artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt` | `68abb4ca581122804e0fa281b05e5f51cb84869c19642dfe4291a856b935a823` |
| Paired reference | `artifacts/experiments/neudet-input-resolution/320/best.pt` | `b6dd1a830f6119ad9fa039fbaadf514668843e0116e6be0ddc6f38f060cb2803` |
| Paired candidate | `artifacts/experiments/neudet-input-resolution/640/best.pt` | `1d52946a1ef7bde152eccfc0c806238944099611206c8d9c8abcb6455686d1e5` |

The checkpoint metadata records revisions `4c6a2d8` for one stage, `522048a` for two stages, `8d8d1da` for the extension, and `2f9c487` for both resolution arms. Selection epochs above agree with the maximum AP@0.50:0.95 in each run’s `history.csv`.

## Class-level validation results

Each AP cell lists **AP@0.50 / AP@0.75 / AP@0.50:0.95** in that order.

| Class | Validation images / boxes | One stage | Two stages | Extended two stages |
| --- | ---: | --- | --- | --- |
| crazing | 45 / 100 | 0.366440 / 0.024406 / 0.095632 | 0.450788 / 0.015396 / 0.111373 | 0.431611 / 0.046322 / 0.125602 |
| inclusion | 58 / 166 | 0.629353 / 0.227828 / 0.285252 | 0.716153 / 0.259953 / 0.338468 | 0.765679 / 0.246952 / 0.352092 |
| patches | 52 / 134 | 0.755968 / 0.390691 / 0.401146 | 0.836552 / 0.496481 / 0.464637 | 0.835549 / 0.454041 / 0.458062 |
| pitted_surface | 45 / 64 | 0.714476 / 0.220264 / 0.353147 | 0.758399 / 0.308841 / 0.371897 | 0.759134 / 0.341791 / 0.400895 |
| rolled-in_scale | 45 / 100 | 0.588005 / 0.092815 / 0.192118 | 0.673831 / 0.160754 / 0.281044 | 0.682839 / 0.207150 / 0.290786 |
| scratches | 45 / 79 | 0.621450 / 0.133766 / 0.244444 | 0.720156 / 0.279398 / 0.326512 | 0.803821 / 0.322319 / 0.381611 |

| Class | Paired 320 px | Paired 640 px | Change in AP@0.75 |
| --- | --- | --- | ---: |
| crazing | 0.434434 / 0.046276 / 0.128897 | 0.347978 / 0.012056 / 0.094618 | −0.034220 |
| inclusion | 0.750468 / 0.261279 / 0.351764 | 0.750933 / 0.291904 / 0.353378 | +0.030625 |
| patches | 0.845409 / 0.477313 / 0.457659 | 0.835632 / 0.466929 / 0.468321 | −0.010384 |
| pitted_surface | 0.758660 / 0.333556 / 0.398754 | 0.771089 / 0.269214 / 0.393156 | −0.064342 |
| rolled-in_scale | 0.665543 / 0.185905 / 0.277884 | 0.645377 / 0.095777 / 0.223820 | −0.090128 |
| scratches | 0.803244 / 0.372051 / 0.390391 | 0.851017 / 0.509784 / 0.501557 | +0.137734 |

Two-stage training improved strict overall AP by 0.053699. It increased crazing AP@0.50 by 0.084348 while its AP@0.75 fell by 0.009010. The extension recovered some tight localization for crazing (+0.030926 AP@0.75 versus the 10-epoch two-stage run) and rolled-in scale (+0.046396). Crazing remained the weakest class at IoU 0.75.

In the paired resolution experiment, the 640-pixel arm gained 0.004917 in overall AP@0.50:0.95 and fell by 0.009289 in AP@0.50 and 0.005119 in AP@0.75. Scratches gained 0.111165 in AP@0.50:0.95, the largest class gain. Crazing and rolled-in scale both lost AP across the reported IoU summaries. For a localization priority centered on these two defects, the paired results favor retaining 320 pixels while investigating other improvements.

## Resource observations

| Run | Median epoch wall time (s) | Peak training allocated / reserved (MiB) | Median inference (ms/image) | Peak inference allocated / reserved (MiB) | Selected checkpoint (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One stage | 113.87 | 246.80 / 276 | — | — | 76,125,391 |
| Two stages | 174.32 | 253.50 / 284 | — | — | 76,125,519 |
| Extended two stages | 126.52 | 231.28 / 284 | — | — | 76,145,109 |
| Paired 320 px | 110.52 | 230.61 / 284 | 33.68 | 128.50 / 142 | 76,144,789 |
| Paired 640 px | 111.12 | 277.80 / 332 | 30.16 | 195.95 / 240 | 76,144,789 |

Epoch wall time includes validation. The one-stage history includes a 6,008.91-second sixth epoch with no cause established in the saved history, so the median is the more interpretable summary. Training-only median throughput in the paired runs was 12.95 images/s at 320 and 12.61 images/s at 640. Both resolution arms had 18,955,854 parameters. Inference used 270 batch-one forwards after five warmups on the same GPU. The timer included TorchVision resize and postprocessing and excluded decode, host-to-device transfer, and COCO scoring. GPU memory figures are PyTorch allocator counters. The shorter observed 640-pixel median comes from one run per arm, so repeat timing under controlled GPU load before drawing speed conclusions. The earlier reports have no equivalent saved latency measurements.

## Limitations and reproduction

- The validation split informed checkpoint and experiment selection. Each condition has one seed, and CUDA ROI Align backward limits exact reproducibility. The saved artifacts provide no uncertainty intervals or held-out generalization estimates.
- Additional training, starting learning rate and scheduling changed together in the extension. The 320 and 640 arms had equal training budgets, and their best checkpoints came from different epochs.
- Upsampling the 200-pixel source changes the detector’s internal sampling and proposals. The captured visual information remains limited by the original images. AP@0.75 also depends on class, ranking, recall, and label geometry.
- The saved [backbone comparison CSV](../../artifacts/experiments/neudet-backbone-ablation/comparison/comparison.csv) and [extension comparison CSV](../../artifacts/experiments/neudet-backbone-ablation/stages-2-extended/validation-comparison/comparison.csv) supply the first three columns of class metrics. The saved [resolution comparison CSV](../../artifacts/experiments/neudet-input-resolution/comparison/comparison.csv) is authoritative for the paired accuracy values. Its SHA-256 is `f08a167cfcedb44900351fbe43174a2f1eade8bf45ece9bfaa7982868d00f699`. The [resolution JSON](../../artifacts/experiments/neudet-input-resolution/comparison/comparison.json) supplies timing and memory settings. Run histories and `best.pt` metadata were checked directly.

From the project root in PowerShell, re-score the saved checkpoints in fresh directories. These commands perform validation inference only. Training configurations and commands are in the [project README](../../README.md).

```powershell
$python = '.\.venv\Scripts\python.exe'
$backbone = 'artifacts/experiments/neudet-backbone-ablation'
$resolution = 'artifacts/experiments/neudet-input-resolution'
$out = 'artifacts/reproductions/neudet-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python -m steelsight.detection.compare_backbones --baseline-run 'artifacts/runs/neudet-baseline-20261207T164249450645Z' --experiment-run "$backbone/stages-2" --output-dir "$out/backbone"
& $python -m steelsight.detection.evaluate --checkpoint "$backbone/stages-2-extended/best.pt" --compare-to "$backbone/stages-2/best.pt" --output-dir "$out/extension"
& $python -m steelsight.detection.compare_resolutions --reference-run "$resolution/320" --candidate-run "$resolution/640" --output-dir "$out/resolution"
```

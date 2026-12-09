# YOLO26n confidence diagnostic on NEU-DET

The 320-pixel YOLO26n checkpoint recovered some low-confidence detections when evaluated at a score cutoff of 0.001. Common COCO mAP@0.50:0.95 rose from **0.146323** to **0.169773**, and crazing AP@0.50:0.95 rose from **0** to **0.016323**. Pitted-surface AP@0.50:0.95 improved from **0.018482** to **0.020009** despite many more predictions. Both classes remain weak. The historical Faster R-CNN epoch-19 checkpoint scored **0.334842** under its recorded validation configuration. YOLO’s strict AP remains substantially lower even at the lowest score cutoff tested.

## Checkpoint and evaluation settings

`artifacts/yolo/yolo26n-320/ultralytics/weights/best.pt` was selected at epoch 8 of the 10-epoch run by Ultralytics validation fitness. Its SHA-256 is `a0442ec7a080479e418e6c0d3493dbbb695759c869892732eae580d7ac4fc008`. All four passes used the same 270 validation images in manifest order, with 643 ground-truth boxes, Ultralytics `8.4.231`, FP32 inference at 320 pixels, class-aware NMS at IoU 0.50, a 100-detection cap per image, and SteelSight’s existing `pycocotools` COCO bounding-box evaluator. Only the YOLO prediction cutoff varied. Counts are detections passed to the evaluator. The 0.05 AP CSV matched the original shared evaluation byte for byte. The original report measured **24.06 ms/image** median latency. [Original shared report](../../artifacts/yolo/yolo26n-320/common-coco/summary.json)

## Shared COCO results

| Confidence cutoff | mAP@0.50 | mAP@0.75 | mAP@0.50:0.95 | Predictions |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | 0.338348 | 0.147290 | 0.169773 | 3,402 |
| 0.01 | 0.312126 | 0.143553 | 0.161259 | 900 |
| 0.05 | 0.276886 | 0.134795 | 0.146323 | 400 |
| 0.10 | 0.247899 | 0.125171 | 0.133347 | 281 |

Each class cell lists **AP@0.50 / AP@0.75 / AP@0.50:0.95 (prediction count)**. Class prediction counts cover the entire validation set, including predictions on images with no ground truth for that class.

| Class | 0.001 | 0.01 | 0.05 | 0.10 |
| --- | --- | --- | --- | --- |
| crazing | 0.051311 / 0.008891 / 0.016323 (594) | 0.014885 / 0.004242 / 0.005227 (77) | 0.000000 / 0.000000 / 0.000000 (4) | 0.000000 / 0.000000 / 0.000000 (0) |
| inclusion | 0.403651 / 0.175594 / 0.196556 (415) | 0.368259 / 0.167372 / 0.184414 (153) | 0.313912 / 0.156055 / 0.158532 (90) | 0.260738 / 0.139985 / 0.133380 (65) |
| patches | 0.590751 / 0.366597 / 0.361661 (310) | 0.576807 / 0.363401 / 0.356250 (169) | 0.542380 / 0.346025 / 0.335772 (116) | 0.498180 / 0.325623 / 0.315648 (92) |
| pitted_surface | 0.028624 / 0.025157 / 0.020009 (721) | 0.024202 / 0.024202 / 0.018482 (110) | 0.024202 / 0.024202 / 0.018482 (16) | 0.019802 / 0.019802 / 0.015842 (4) |
| rolled-in_scale | 0.340192 / 0.049610 / 0.120027 (618) | 0.287423 / 0.045454 / 0.105986 (166) | 0.211825 / 0.033784 / 0.080154 (64) | 0.180151 / 0.026056 / 0.066958 (44) |
| scratches | 0.615561 / 0.257891 / 0.304061 (744) | 0.601182 / 0.256648 / 0.297197 (225) | 0.568998 / 0.248706 / 0.284998 (110) | 0.528520 / 0.239562 / 0.268254 (76) |

Lowering confidence from 0.05 to 0.001 increased AP@0.50 by **0.061462** and AP@0.75 by **0.012495** overall. The larger improvement at IoU 0.50 and the low AP@0.75 for crazing show why a lower confidence cutoff alone is insufficient for tight localization. Pitted surface rose from 16 to 721 predictions for a gain of only 0.001527 strict AP. Use the low cutoff to measure ranked detection performance. Deployment confidence requires a separate precision and recall analysis at the chosen operating point. [Combined metrics and counts CSV](../../artifacts/yolo/yolo26n-320-confidence-diagnostic/confidence-sensitivity.csv)

## Why native validation reports nonzero crazing AP

Two additional native validation passes used the same checkpoint and 270 images, FP32, batch size 2, image size 320, NMS IoU 0.70, and a cap of 300. The default native score floor was 0.001. Native crazing AP@0.50:0.95 was **0.002597** at 0.001 and **0** at 0.05. The shared evaluator showed the same direction. At its historical 0.05 cutoff, four predictions labeled crazing remained, and none qualified as a true positive at IoU 0.50. This reproduces the zero-versus-nonzero discrepancy by changing only confidence within each evaluation path. Exact AP values differ between paths because their prediction filtering, including NMS, detection caps and native multilabel handling, and their AP implementations differ. [Native validation results](../../artifacts/yolo/yolo26n-320-confidence-diagnostic/native-validation.json) · [Ultralytics validation parameters](https://docs.ultralytics.com/modes/val/)

## Data and preprocessing checks

- Checkpoint names and exported labels use the canonical class order `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`. The adapter maps YOLO IDs 0–5 to COCO IDs 1–6 exactly once. All 643 exported validation boxes round-tripped to the XML-derived zero-based XYXY boxes with a maximum discrepancy below `3e-14` pixels.
- All validation JPEG copies matched their sources byte for byte. The shared loader’s PIL RGB decode, conversion to `uint8`, and RGB-to-BGR conversion produced pixel-identical inputs to OpenCV color decoding for all 270 images. All were 200 × 200. Ultralytics processes the square inputs at 320 × 320 and rescales detections to original coordinates. The adapter validates original dimensions, class IDs, and coordinate bounds before COCO scoring.
- `patches_198.jpg` belongs to training. Its XML contains five objects including two identical `patches` records at VOC `(158, 68, 200, 158)`, which map to XYXY `(157, 67, 200, 158)`. The export retained both identical YOLO rows. Ultralytics deduplicated the rows while building its training cache, which contains four objects for the image. The export audit found one duplicate row in training and zero in validation. This duplicate cannot account for the validation AP discrepancy. The source XML, export, and training cache were preserved. [Data audit](../../artifacts/yolo/yolo26n-320-confidence-diagnostic/data-audit.json)

## Training assessment and proposed follow-up

The saved run used SGD at a constant 0.001, batch size 1, FP32, no LR warmup, and disabled detection augmentation. Training box and classification losses fell from **1.78043 / 3.67333** at epoch 1 to **1.26788 / 0.62763** at epoch 10. Native validation mAP@0.50:0.95 peaked at **0.12916** in epoch 8 and declined to **0.10645** in epoch 10. Validation box and classification losses increased from **2.16467 / 3.85195** at epoch 8 to **2.31205 / 4.18761** at epoch 10. Training was still improving the fit to the training set, while validation had already worsened under this recipe. A single run leaves the effects of duration, constant learning rate, and augmentation unresolved. [Saved training history](../../artifacts/yolo/yolo26n-320/ultralytics/results.csv)

Run a separate **40-epoch** experiment from the same official COCO-pretrained `yolo26n.pt`, using the same seed-42 split and 320-pixel input. Keep SGD, `lr0=0.001`, `momentum=0.937`, `weight_decay=0.0005`, batch size 1, `nbs=1`, FP32, zero workers, and deterministic mode. Set `cos_lr=True`, `lrf=0.1` for a target rate near `0.0001`, `warmup_epochs=1`, `warmup_bias_lr=0.0`, and `patience=0` to keep the budget fixed. Use conservative `fliplr=0.5`, `translate=0.03`, `scale=0.10`, and `hsv_v=0.08`. Keep the remaining augmentation values at zero, including multiscale, mosaic, mixup, copy-paste and cutmix. Keep the YOLO release, pretrained weights, and all other settings unchanged. The 10-epoch run peaked at 182 MiB of PyTorch-reserved memory. Batch size and image size are fixed for the follow-up and memory should be checked on its first epoch. [Ultralytics training configuration](https://docs.ultralytics.com/modes/train/)

Compare the new best checkpoint with the original YOLO checkpoint using shared COCO metrics at both 0.001 and the historical 0.05. Track class AP@0.75 and AP@0.50:0.95 for crazing and pitted surface, as well as overall metrics, loss curves and resource use. If the training budget permits a matched control, use a second 40-epoch arm with the same scheduler and all augmentation disabled to isolate the effect of augmentation. The 40-epoch configuration is a proposal. The diagnostic executed evaluation only.

## Reproduce the shared evaluation

Run from the repository root in PowerShell. Each cutoff gets its own `summary.json` and `summary.csv`. The JSON includes overall and per-class prediction counts. Existing report directories are protected from overwrite.

```powershell
$python = '.\.venv-yolo\Scripts\python.exe'
$run = 'artifacts/yolo/yolo26n-320'
$out = 'artifacts/yolo/confidence-diagnostic-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
foreach ($cutoff in '0.001', '0.01', '0.05', '0.10') {
    & $python -m steelsight.yolo.evaluate --run $run --confidence $cutoff --output-dir "$out/conf-$cutoff"
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for confidence $cutoff" }
}
```

## Milestone 11 cosine-40 experiment

The `cosine-40` recipe tests the combined effect of a longer fine-tuning budget, decaying learning rate, and mild grayscale augmentation on ranked detection and localization. Its augmentation values are fixed at horizontal flip `0.5`, translation `0.05`, scale `0.10`, and value jitter `0.05`. Hue, saturation, mosaic, mixup, cutmix, and multiscale are disabled. Training starts from the original `yolo26n.pt` release with SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`, using the existing 1,260/270 train and validation images. Training uses 320-pixel inputs, 40 epochs, FP32, batch size and nominal batch size 1, seed 42, and SGD with base LR `0.001`. Warmup lasts one epoch with bias LR starting at zero. Cosine decay targets `0.0001` at the schedule endpoint. The trainer records the epoch of the checkpoint selected by Ultralytics validation fitness. [Ultralytics training parameters](https://docs.ultralytics.com/modes/train/)

### Bounded CUDA verification

The RTX 3050 Ti Laptop GPU completed two epochs on six training images with six validation images and selected epoch 2. The recorded epoch-end learning rates were `0.000833333` and `0.00055` across all SGD groups. These values apply to the two-epoch smoke horizon. Peak training GPU allocation was **158.35 MiB**, with **182 MiB** reserved. The checkpoint was **5,417,285 bytes** and the run produced native curves. Shared COCO evaluation at `0.001` scored 370 detections and returned zero AP on the six-image subset. The median latency was **23.73 ms/image** after warmup. These are bounded execution checks. Accuracy of the 40-epoch recipe remains pending full training and validation. [Smoke training record](../../artifacts/yolo/yolo26n-320-cosine-40-smoke/training.json) · [Training curves](../../artifacts/yolo/yolo26n-320-cosine-40-smoke/ultralytics/results.png) · [Smoke COCO report](../../artifacts/yolo/yolo26n-320-cosine-40-smoke/common-coco/summary.json)

A second bounded run reproduced the exported membership, both epochs of logged losses and learning rates, native validation metrics, and the shared COCO AP CSV. [Repeat training history](../../artifacts/yolo/yolo26n-320-cosine-40-smoke-repeat/ultralytics/results.csv) · [Repeat COCO report](../../artifacts/yolo/yolo26n-320-cosine-40-smoke-repeat/common-coco/summary.json)

### Full-validation references

The existing checkpoints were re-evaluated on the same ordered 270 validation images. The baseline YOLO was scored at confidence `0.001`. The Faster R-CNN detectors used the original postprocessing recorded by the shared evaluator. The full cosine-40 comparison will regenerate the YOLO-to-YOLO and Faster R-CNN deltas against the newly selected checkpoint.

| Reference | mAP@0.50 | mAP@0.75 | mAP@0.50:0.95 |
| --- | ---: | ---: | ---: |
| YOLO26n 10-epoch baseline, selected epoch 8 | 0.338348 | 0.147290 | 0.169773 |
| Faster R-CNN two-stage extension, selected epoch 19 | 0.713106 | 0.269763 | 0.334842 |
| Faster R-CNN 640-pixel arm, selected epoch 24 | 0.700338 | 0.274277 | 0.339142 |

The [reference report](../../artifacts/yolo/yolo26n-320-cosine-40-reference/summary.json) includes per-class AP comparisons, prediction counts, latency, memory, and model size. The [README](../../README.md#run-the-yolo26n-cosine-40-experiment) gives the PowerShell commands for full training and shared validation. Compare crazing and pitted-surface AP@0.75 and AP@0.50:0.95 alongside overall AP. Since several training variables change together, use a matched 40-epoch control to attribute a result to any individual change.

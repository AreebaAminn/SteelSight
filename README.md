# SteelSight

SteelSight is a computer vision research and full-stack portfolio project for human-reviewed steel surface inspection. It combines validated Pascal VOC data, reproducible PyTorch object-detection experiments, a frozen Faster R-CNN MobileNetV3 detector, independent evaluation and a React/FastAPI inspection dashboard.

**Independent NEU-DET test results** (270 images, 633 annotations)

| Metric | Result |
| --- | ---: |
| COCO AP50 | 0.733572 |
| COCO AP75 | 0.335210 |
| COCO mAP50:95 | **0.371378** |
| Precision (confidence 0.30, IoU 0.50) | 54.94% |
| Recall (confidence 0.30, IoU 0.50) | 78.20% |

The research progressed from a one-stage baseline through backbone, resolution, localization and classification ablations, YOLO26n comparison and matched-recall diagnostics. The selected epoch-33 checkpoint was frozen before independent testing. Crazing localization and domain shift remain significant limitations. The benchmark describes NEU-DET images and does not establish performance on arbitrary uploads.

- [Static portfolio preview](#static-portfolio-preview) and [project overview](docs/portfolio.md) — architecture, experiments, independent results and an illustrative dashboard.
- [Model card](docs/model-card.md) and [held-out results](docs/research/milestone-19-results.md) — transparent evaluation and limitations.
- [Local inspection and startup](#milestone-20--local-inspection-application) — use the verified detector with the React dashboard.
- [Deployment guide](docs/deployment.md) — CPU measurements, container and static hosting instructions, security and release gates.

The project targets Python 3.11 or newer. NEU-DET provides bounding boxes for exploring object detection. The milestones and working assumptions are in the [project plan](docs/project-plan.md). Dataset layout and provenance requirements are in the [data guide](data/README.md).

## Local development

From the project root in PowerShell, create a virtual environment, install the explorer in editable mode with Pillow, and run the tests.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[explore]'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. To use the optional lint and type checks, install both extras and run the checks with the virtual environment’s Python.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[explore,dev]'
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy src tests
```

## Explore NEU-DET

With JPEGs in `data/raw/NEU-DET/IMAGES/` and XML files in `data/raw/NEU-DET/ANNOTATIONS/`, run the explorer from the project root after setup.

```powershell
.\.venv\Scripts\python.exe -m steelsight.data.explore
```

The explorer pairs files by stem and checks that the XML filename and dimensions match the decoded image. It reads each defect label and checks its box coordinates against the image bounds. Each image counts once for every category it contains. Each `<object>` contributes one object count, so an image with two boxes of the same class contributes one image and two objects for that class.

By default, the explorer draws the boxes and class labels for `crazing_1.jpg` and saves `outputs/visualizations/crazing_1_annotated.png`. Pascal VOC coordinates are 1-based and include both corner pixels. The explorer preserves the XML values and subtracts one from all four coordinates when drawing with Pillow. [Pascal VOC development kit](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/htmldoc/index.html)

Use `--dataset-dir`, `--image`, or `--output-dir` to change the dataset path, JPEG filename, or destination. The default output directory is ignored by Git.

## Split NEU-DET

From the project root after local setup, run the splitter with the same `explore` extra.

```powershell
.\.venv\Scripts\python.exe -m steelsight.data.split
```

The default output is `data/processed/NEU-DET/splits/seed-42.json`. The JSON contains the seed, the requested split percentages, and three sorted filename lists under `splits` (`train`, `validation`, and `test`). Resolve each filename in `IMAGES/` and look up the XML with the same stem in `ANNOTATIONS/`. The command writes to the processed-data directory, which Git ignores. Use `--dataset-dir` or `--output` to change paths.

1. Load the validated image–XML pairs. Group images with identical decoded pixels so duplicate copies go into the same split.
2. Reserve 70% of the image slots for train, 15% for validation, and 15% for test. If the percentages produce fractional counts, assign leftover slots to the largest fractional remainders.
3. Shuffle with seed `42` to make the order repeatable. Place duplicate groups and multi-class images early. For each group, choose a split with room based on how far its class proportions are below the dataset proportions.
4. Print each split's image and object counts for all six defect categories. One image can count toward multiple categories, and every box contributes one object count.

The current snapshot produces 1,260 train, 270 validation, and 270 test images. Its annotations identify the source database, and the grouping checks exact decoded-pixel matches.

## Run one Faster R-CNN training step

From the project root in PowerShell, use the existing Python 3.11 environment with PyTorch `2.11.0+cu128`, TorchVision `0.26.0+cu128`, and Pillow. If SteelSight still needs editable installation in that environment, run `.\.venv\Scripts\python.exe -m pip install --no-deps -e '.[detection]'` once.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.smoke
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- The dataset takes image names from `splits.train` in the existing manifest. It opens the selected JPEG and paired XML on demand, reuses the explorer's annotation validation, and converts grayscale to a three-channel RGB float tensor in `[0, 1]`.
- The targets use TorchVision's zero-based edge coordinates. A Pascal VOC box `(xmin, ymin, xmax, ymax)` becomes `(xmin - 1, ymin - 1, xmax, ymax)`. For example, the VOC box `(1, 1, 200, 200)` covers the whole image and becomes `(0, 0, 200, 200)`. [Pascal VOC to zero-based XYXY conversion](https://detectron2.readthedocs.io/en/latest/_modules/detectron2/data/datasets/pascal_voc.html)
- Label `0` is background. IDs `1` through `6` are `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`. The COCO-pretrained MobileNetV3-Large 320 FPN detector keeps its feature extractor and receives a new seven-class predictor. [TorchVision 0.26 Faster R-CNN source](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/faster_rcnn.py)
- The command uses train index `0`, batch size `1`, seed `42`, and one trainable MobileNet stage. TorchVision resizes and normalizes the input. The script runs one FP32 forward pass, backward pass, and SGD update at learning rate `0.001`, then prints the loss components and PyTorch's peak allocated and reserved GPU memory. A CUDA out-of-memory error exits with the original error message.

The first run caches the official COCO weights in `artifacts/torch/hub/`, which Git ignores. Use `--sample-index` to choose a different training image or `--help` for path options. The detection unit tests use synthetic images and CPU tensors. The smoke command requires CUDA and the pretrained weights.

The first verified run used `crazing_100.jpg` on an RTX 3050 Ti Laptop GPU. It recorded a total loss of `3.368481` and PyTorch CUDA peaks of `155.06 MiB` allocated and `160.00 MiB` reserved.

## Train and validate the baseline

From the project root, add the training extras to the existing CUDA environment. The extra installs the COCO evaluator and Matplotlib alongside the existing detector dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[detection,train]'
```

**Dry run.** Run one epoch with at most two training batches and two validation batches. At the default batch size of `1`, this reads up to two images from each split and exercises the optimizer, evaluator, checkpoint, log, and plot. The reported mAP describes that small validation subset.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.train --dry-run
```

**Multi-epoch run.** This example starts a separate run with 10 epochs, batch size `1`, SGD learning rate `0.001`, and seed `42`. Use `--help` for overrides such as `--device cpu`, `--manifest`, and `--output-dir`.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.train --epochs 10 --batch-size 1 --learning-rate 0.001 --seed 42
```

The data loader reads `splits.train` for optimizer updates and `splits.validation` for inference after each epoch. Detection batching keeps the boxes for each image in a separate target. The model uses the same COCO-pretrained detector and one trainable MobileNet stage as the single-image check. The training entry point reserves test images and annotations for final evaluation.

Validation uses the official `pycocotools.COCOeval` bounding-box evaluator. mAP@0.5 measures average precision at IoU `0.50`, and mAP@0.5:0.95 averages it across ten IoU thresholds. Higher validation mAP@0.5:0.95 selects the checkpoint, with the earlier epoch kept on a tie. [COCO detection evaluation](https://cocodataset.org/#detection-eval)

Each run writes to a new, Git-ignored directory under `artifacts/runs/` by default. Use a new directory under `artifacts/` for custom output paths.

| File | Contents |
| --- | --- |
| `best.pt` | Best validation epoch in this run, including model, optimizer, scheduler, random states, and provenance |
| `last.pt` | Latest completed epoch state for resuming training |
| `history.csv` | Mean batch loss, both validation mAP values, elapsed training and validation time, and PyTorch peak allocated and reserved GPU memory for each epoch |
| `train.log` | Run settings, per-epoch summaries, and best-checkpoint updates |
| `curves.png` | Training loss and both validation mAP curves, generated when the run completes |

The pipeline seeds Python, NumPy, PyTorch, and the training shuffle and requests deterministic algorithms in warning mode. CUDA ROI Align backward can still produce numerical differences. GPU memory columns are blank for CPU runs. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

Run the evaluator and pipeline tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. They use synthetic CPU images and require the `detection` and `train` extras.

## Review the trained baseline on validation

With the `detection` and `train` extras in the existing environment, run from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.evaluate --checkpoint 'artifacts/runs/neudet-baseline-20261207T164249450645Z/best.pt'
```

The command verifies the checkpoint's class map and the saved split manifest hash, restores the detector from the checkpoint, and runs inference on all 270 validation images. It uses CUDA and batch size one by default. `--device cpu`, `--output-dir`, and `--help` are available. The command opens the checkpoint and split manifest read-only. The held-out test images and annotations are reserved for final evaluation.

`summary.json` records checkpoint and manifest provenance, metrics, and the selected examples. `summary.csv` contains the overall row and six class rows, with the number of images and annotated objects. AP@0.5, AP@0.75, and AP@0.5:0.95 are on a 0–1 scale. AP@0.75 asks for tighter overlap between the predicted box and the annotation. The evaluation uses COCO's all-area setting with up to 100 detections and the detector's normal postprocessing. [COCO detection evaluation](https://cocodataset.org/#detection-eval)

Side-by-side PNGs appear in `visualizations/` within the new run directory under `artifacts/evaluations/`, which Git ignores. The left panel shows the annotated boxes and the right panel shows predicted classes and confidence scores. The default visual confidence cutoff is `0.50`. Boxes are paired in confidence order with one same-class annotation at IoU ≥ `0.50`. Unpaired annotations are marked missed and unpaired predictions are marked false positives. Loose localization examples show matches with IoU below `0.75`. `--score-threshold` changes the visual review while COCO AP uses all detections returned by the model. `--examples-per-kind` controls the maximum number of images for each type of example.

The epoch-10 checkpoint reproduced validation mAP@0.5 of `0.612615` and mAP@0.5:0.95 of `0.261956`. Its mAP@0.75 was `0.181628`. `patches` led on both requested AP measures, and `crazing` was weakest. The loose-localization panels show how a high-confidence prediction can cover the defect and still disagree with the annotation about its extent.

## Sweep confidence cutoffs and diagnose localization

Run from the project root with the same `detection` and `train` extras.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.sweep --checkpoint 'artifacts/runs/neudet-baseline-20261207T164249450645Z/best.pt'
```

The sweep runs validation inference once. It applies inclusive cutoffs from `0.05` through `0.95` in steps of `0.05` to the returned predictions. The saved detector's score floor, non-maximum suppression, and detection cap still govern which boxes it returns. The same checkpoint and manifest checks apply as in the detailed evaluation command.

Within each image, predictions are processed in descending score order. A prediction claims the highest-IoU unclaimed annotation of the same class if it reaches the evaluation IoU. The sweep matches independently at IoU `0.50` and `0.75`. A higher cutoff takes a shorter prefix of the same score order. Overall precision, recall, and F1 use micro totals across classes. False positives count toward the predicted class, and false negatives count toward the annotated class. A zero denominator is reported as zero. The precision–recall plot omits points with zero predictions.

Each false positive receives the first applicable category in this order. A duplicate overlaps a claimed same-class annotation at the evaluation IoU or higher. Class confusion overlaps a different-class annotation at the evaluation IoU or higher. Localization overlaps a same-class annotation from IoU `0.10` up to the evaluation IoU. Class and localization covers the same overlap range for a different class. Background covers boxes with no annotation overlap of at least `0.10`. The confusion table records the highest-overlap different class for pure class confusions. [TIDE error taxonomy](https://dbolya.github.io/tide/paper.pdf#page=5)

The report counts unmatched annotations at each point. It also shows how many become matched at confidence `0.05` and how many remain unmatched among the boxes the detector returns. Loose matches are IoU `0.50` through less than `0.75`. The stricter IoU results come from matching again, so a lower-scoring box may replace a loose match.

The global candidate maximizes validation micro-F1 at IoU `0.50` on the tested grid, with the higher confidence winning ties. Each class has an exploratory candidate selected the same way. The checkpoint and thresholds were selected using the same validation data, so the reported peak can overstate performance on fresh data. Fitting six separate cutoffs gives the selection more ways to fit noise. Choose the operating point before the final test evaluation. [Threshold tuning and overfitting](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html)

By default the command writes to a new Git-ignored directory under `artifacts/evaluations/`. `sweep.csv` contains all confidence, IoU, and class rows. `class-confusions.csv` lists nonzero annotation-to-prediction class pairs. `summary.json` records checkpoint and manifest hashes, inference settings, the grid, and the selected candidates. The three PNGs show precision–recall, F1 versus confidence, and localization errors at the global candidate. `--output-dir` sets a new destination and `--device cpu` runs inference on CPU.

## Compare one and two trainable backbone stages

The hypothesis is that updating one more MobileNet feature stage will improve how tightly the detector localizes steel defects. Inspect AP@0.75 and per-class AP for `crazing` and `rolled-in_scale` in particular. The stage flag selects the final MobileNet feature stages that receive gradients. The detector architecture, COCO initialization, FPN, and detection heads use the same setup as the baseline. The training CLI defaults to one stage. [TorchVision MobileNet stage selection](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/backbone_utils.py)

Use the fixed `seed-42.json` manifest with 1,260 training and 270 validation images. The two-stage run starts from the same COCO weights with 10 epochs, seed `42`, batch size `1`, and SGD at `0.001`. Both runs select the best checkpoint by validation mAP@0.50:0.95. Evaluation keeps the detector's original score floor, NMS, and detection cap. Reserve the test images and annotations for final evaluation.

Run a bounded preflight first. It uses at most two training and two validation batches in one epoch and writes to a new directory.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.train --trainable-backbone-stages 2 --dry-run
```

Start the full experiment explicitly from the project root when ready. The comparison command runs after all 10 epochs finish.

```powershell
$run = 'artifacts/experiments/neudet-backbone-ablation/stages-2'
.\.venv\Scripts\python.exe -m steelsight.detection.train --trainable-backbone-stages 2 --epochs 10 --batch-size 1 --learning-rate 0.001 --seed 42 --output-dir $run
if ($LASTEXITCODE -eq 0) {
    .\.venv\Scripts\python.exe -m steelsight.detection.compare_backbones --baseline-run 'artifacts/runs/neudet-baseline-20261207T164249450645Z' --experiment-run $run --output-dir 'artifacts/experiments/neudet-backbone-ablation/comparison'
}
```

The comparison checks training controls and epoch histories, then evaluates both selected checkpoints with the same COCO protocol. `comparison.csv` and `comparison.json` include overall and per-class AP@0.50, AP@0.75, AP@0.50:0.95, and two-stage minus one-stage deltas. `comparison.png` shows the localization-oriented AP metrics. `resources.csv` compares median and total epoch time, the longest epoch, and peak PyTorch allocated and reserved GPU memory. Epoch time includes validation. The median reduces the impact of the recorded baseline's unusually long sixth epoch, while total time still includes it.

Two matched dry runs can exercise the report with their shared validation prefix. Their report is labeled `bounded_dry_run` and records its sample size. A full validation report requires two complete training histories on the fixed split. The CUDA setup reports a nondeterministic ROI Align backward kernel, so a single seed gives one paired result for the full experiment. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Extend Experiment B from epoch 10

Experiment B's 10-epoch checkpoint achieved validation mAP@0.50 `0.692647`, mAP@0.75 `0.253470`, and mAP@0.50:0.95 `0.315655`. Crazing AP@0.75 was `0.015396`. The extension tests additional training at a lower learning rate, so interpret any change as the result of the combined duration and learning-rate policy.

`--resume` restores model and SGD state from the selected checkpoint. It checks the architecture, class map, optimizer, trainable stages, and fixed manifest, and inherits batch size, seed, device, and stages when omitted. `--epochs` is the total target. Starting from epoch 10 with `--epochs 20` runs epochs 11 through 20. Use a fresh output directory for the extension. Its history records only the new epochs, `best.pt` selects the best new validation epoch, and `last.pt` retains the latest completed epoch.

An explicit `--learning-rate` applies after optimizer restoration. Both the previous and starting rates appear in the log and checkpoint metadata. `--lr-scheduler plateau` halves the learning rate after three consecutive validation epochs without improvement in mAP@0.50:0.95, subject to a floor of `0.000001`. History records the rate used and the rate for the next epoch. Scheduler state is restored when the policy and current rate match the checkpoint. A newly configured scheduler or rate starts a fresh plateau monitor. `--early-stopping-patience 5` stops after five consecutive epochs without a new best in the current run. The default patience of zero allows the run to reach epoch 20. [PyTorch ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html)

The original checkpoint predates scheduler and RNG snapshots. On that resume, the trainer uses the recorded seed for training randomness and seed plus completed epoch for the shuffle. New checkpoints store the shuffle and Python, NumPy, and PyTorch RNG states for future resumes. The CUDA ROI Align backward kernel still limits exact numerical reproducibility. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

For a bounded check, append `--dry-run` and use a fresh preflight output directory. This executes epoch 11 with at most two train and two validation batches. Start the full extension explicitly from the project root in PowerShell.

```powershell
$original = 'artifacts/experiments/neudet-backbone-ablation/stages-2/best.pt'
$extended = 'artifacts/experiments/neudet-backbone-ablation/stages-2-extended'
.\.venv\Scripts\python.exe -m steelsight.detection.train --resume $original --epochs 20 --learning-rate 0.0003 --lr-scheduler plateau --output-dir $extended
```

After the extension, evaluate both checkpoints on the same 270 validation images and with identical detector postprocessing. The command saves `comparison.csv` and the comparison in `summary.json`, with AP@0.50, AP@0.75, and AP@0.50:0.95 deltas for the overall result and each defect class. Use the crazing row to assess tighter localization. The test images remain reserved for final evaluation.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.evaluate --checkpoint "$extended/best.pt" --compare-to $original --output-dir "$extended/validation-comparison"
```

## Compare 320- and 640-pixel detector inputs

The TorchVision MobileNetV3 320 FPN factory targets a 320-pixel short side and caps the long side at 640 pixels. A square NEU-DET image goes from 200 × 200 to 320 × 320. `--input-resolution 640` changes the short-side target, so the same image reaches 640 × 640. TorchVision scales the training boxes with the image and maps predictions back to original coordinates. The extra sampling points may help the detector place tighter boxes. The 640-pixel setting processes four times the input area using the same captured detail and model parameters. [TorchVision detector factory](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/faster_rcnn.py) · [TorchVision resize transform](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/transform.py)

A fresh run defaults to 320. A resumed run inherits the checkpoint’s resolution, with 320 as the fallback for older checkpoints. An explicit `--input-resolution` overrides the inherited value. The long-side cap stays at 640 up to that target and increases to the target for larger inputs. Evaluation automatically restores the saved resize setting.

Use the extended two-stage `best.pt`, which was saved at epoch 19. Start both arms from that exact file and restore its SGD and random-number generator states. Each arm gets five additional epochs, 20 through 24, at a fixed learning rate of `0.00015`, with batch size 1, seed 42, two trainable backbone stages, and zero early-stopping patience. The arms use the same 1,260 training and 270 validation images and the same proposal, confidence, and NMS settings. Keep the test split reserved for final evaluation. CUDA ROI Align backward can vary slightly despite the restored random streams. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

Run this bounded check from the project root in PowerShell. Each arm performs two optimizer updates and evaluates two validation images. The report calls this scope `bounded_dry_run`.

```powershell
$python = '.\.venv\Scripts\python.exe'
$parent = 'artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt'
$dry = 'artifacts/experiments/neudet-input-resolution/dry-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
foreach ($size in 320, 640) {
    & $python -m steelsight.detection.train --resume $parent --epochs 24 --learning-rate 0.00015 --lr-scheduler none --input-resolution $size --dry-run --output-dir "$dry/$size"
    if ($LASTEXITCODE -ne 0) { throw "Dry run failed at $size pixels" }
}
& $python -m steelsight.detection.compare_resolutions --reference-run "$dry/320" --candidate-run "$dry/640" --output-dir "$dry/comparison"
```

Run the full pair explicitly when ready. Each arm writes its own validation-selected `best.pt`, `last.pt`, `history.csv`, log, and plots under the Git-ignored experiment directory. For reruns, choose a fresh `$run` path.

```powershell
$python = '.\.venv\Scripts\python.exe'
$parent = 'artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt'
$run = 'artifacts/experiments/neudet-input-resolution'
foreach ($size in 320, 640) {
    & $python -m steelsight.detection.train --resume $parent --epochs 24 --learning-rate 0.00015 --lr-scheduler none --input-resolution $size --output-dir "$run/$size"
    if ($LASTEXITCODE -ne 0) { throw "Training failed at $size pixels" }
}
& $python -m steelsight.detection.compare_resolutions --reference-run "$run/320" --candidate-run "$run/640" --output-dir "$run/comparison"
```

`comparison.csv` and `comparison.json` report COCO AP@0.50, AP@0.75, and AP@0.50:0.95 with deltas for the overall result and all six classes. Compare AP@0.75 first for crazing and rolled-in scale, then check the other categories and overall AP for regressions. The parent checkpoint’s AP@0.75 was `0.046322` for crazing, `0.207150` for rolled-in scale, and `0.454041` for patches. Measure the resolution effect using the two budget-matched arms.

The JSON also records median training-only throughput, epoch wall time including validation, peak allocated and reserved GPU memory, parameter count and bytes, and serialized checkpoint bytes. Inference latency is the median of synchronized batch-one forward passes after five warmup passes. The timer covers the detector’s resize and postprocessing and excludes image decoding, device transfers, and COCO scoring. Use the full validation report for judging localization and run both arms on the same GPU under similar load when comparing speed.

## Compare ROI box regression loss weights

`--roi-box-loss-weight` scales the detector's ROI box regression loss (`loss_box_reg`) before backpropagation. A fresh run defaults to `1.0`. Resume inherits the saved value and treats a missing field in a historical checkpoint as `1.0`. Supplying the flag explicitly allows a different weight in a new run and records the previous value in the checkpoint and log. The regular `train_loss` field is the mean unweighted sum of the original loss terms. `train_weighted_loss` records the mean objective used for backpropagation.

The experiment tests whether giving ROI box regression more weight improves validation AP@0.75. Both arms start from the same epoch-24 640-pixel parent, restore its optimizer and random streams, and run five additional epochs (25 through 29). Use the fixed train and validation splits, two trainable backbone stages, batch size 1, seed 42, FP32, and a constant learning rate of `0.00015`. Select each arm's best epoch by validation mAP@0.50:0.95. The parent score documents the starting point. Use the two newly trained arms to measure the effect of changing the weight.

Run these commands from the project root in PowerShell after reviewing the experiment. For a bounded preflight, add `--dry-run` to each training command and use different output paths, such as `$run/dry-weight-1` and `$run/dry-weight-2`. A dry run performs two training updates and evaluates two validation images in epoch 25.

```powershell
$python = '.\.venv\Scripts\python.exe'
$parent = 'artifacts/experiments/neudet-input-resolution/640/best.pt'
$run = 'artifacts/experiments/neudet-roi-box-loss-weight'
$controls = @('--resume', $parent, '--epochs', '29', '--input-resolution', '640', '--trainable-backbone-stages', '2', '--batch-size', '1', '--seed', '42', '--learning-rate', '0.00015', '--lr-scheduler', 'none', '--early-stopping-patience', '0', '--device', 'cuda')

& $python -m steelsight.detection.train @controls --roi-box-loss-weight 1.0 --output-dir "$run/weight-1"
if ($LASTEXITCODE -ne 0) { throw 'ROI weight 1.0 training failed' }
& $python -m steelsight.detection.train @controls --roi-box-loss-weight 2.0 --output-dir "$run/weight-2"
if ($LASTEXITCODE -ne 0) { throw 'ROI weight 2.0 training failed' }
& $python -m steelsight.detection.evaluate --checkpoint "$run/weight-2/best.pt" --compare-to "$run/weight-1/best.pt" --output-dir "$run/comparison"
```

The comparison re-scores both selected checkpoints on the same 270 validation images with identical postprocessing. Compare overall and per-class AP@0.75 first, then inspect AP@0.50 and AP@0.50:0.95 for regressions. A larger ROI loss multiplier can affect predictions from other heads through shared features. The pair covers one seed and the CUDA ROI Align backward kernel uses the project's warning-only determinism policy. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Audit crazing RPN proposal recall

This validation-only audit reads proposals returned by the standard Faster R-CNN RPN and the final detections from the same evaluation pass. It compares each crazing ground-truth box with all proposals in resized-image coordinates. Shape comes from the original box, with width divided by height of at least `1.5` classified as wide. For final recall, the audit matches detections with confidence of at least `0.30` in descending score order, using one-to-one same-class matching across both shape groups at each IoU threshold.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.proposal_audit --checkpoint 'artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt' --manifest 'data/processed/NEU-DET/splits/seed-42.json' --device cuda --output-dir 'artifacts/evaluations/neudet-crazing-proposal-audit'
```

Use a fresh output directory for each rerun. `summary.json` records checkpoint and manifest provenance, inference settings, and per-box results. `summary.csv` records recall and separates final misses by proposal coverage. `per-ground-truth.csv` includes each box's original coordinates, zero-based annotation index, maximum proposal IoU, and final matched IoUs. Proposal recall is calculated independently per ground-truth box. A single proposal can cover multiple objects, and the ROI head can refine a proposal that starts below the evaluation IoU.

### Trace crazing through the ROI heads

The ROI audit captures predictor scores and class-specific boxes from the normal Faster R-CNN evaluation pass. It checks its filtering replay against the model output on every validation image and checks ordinary inference without hooks or targets on representative images. The audit groups boxes by original width divided by height, with tall at or below `2/3`, balanced between `2/3` and `1.5`, and wide at or above `1.5`.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.roi_audit --checkpoint 'artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt' --manifest 'data/processed/NEU-DET/splits/seed-42.json' --device cuda --output-dir 'artifacts/evaluations/neudet-crazing-roi-stage-audit'
```

`summary.json` and `summary.csv` count objects at each stage. Each row in `per-ground-truth.csv` covers one annotation at one IoU threshold. Use the `image` and `gt_index` fields to join it to `image-evidence.json`, which stores resized proposals, clipped class-specific refinements and scores, filter masks, and final original-coordinate detections. Candidate arrays are ordered by proposal and class ID. Counts prefixed with `from_qualifying_proposal_` track candidates that descend from a proposal already meeting the requested IoU for that object. The `non-wide` row combines balanced and tall measurements. Final matching considers all crazing boxes within each image before grouping by shape.

### Compare crazing postprocessing settings

The experiment reuses the ROI audit's decoded, clipped candidates before NMS. It verifies exact native inference on every validation image, varies only crazing NMS, and keeps the native minimum size, score floor, other-class NMS, and global detection cap. COCO AP uses the same native score floor for every NMS setting. The confidence grid is applied to crazing after NMS and the cap for separate operating-point measurements.

```powershell
.\.venv\Scripts\python.exe -m steelsight.detection.crazing_postprocess --checkpoint 'artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt' --manifest 'data/processed/NEU-DET/splits/seed-42.json' --device cuda --output-dir 'artifacts/evaluations/neudet-crazing-postprocessing'
```

Use a fresh output directory for reruns. The CLI accepts `--crazing-nms` and `--confidences` lists and always includes the checkpoint's native NMS setting for parity. `ap.csv` contains overall and per-class COCO AP. `operating-points.csv` contains precision, recall, F1, and counts per IoU and shape. Matching considers all crazing boxes in an image together. Shape rows group true positives and false negatives by ground-truth shape and false positives by prediction shape. `summary.json` records the settings and checkpoint and manifest provenance.

## NEU-DET research report

The [Faster R-CNN research report](docs/experiments/neudet-faster-rcnn.md) consolidates the five saved validation checkpoints, class-level AP, experiment controls, and GPU measurements. At 640 pixels, the paired run increased AP@0.50:0.95 by 0.004917 while AP@0.75 fell for crazing and rolled-in scale and improved for scratches.

## Train and compare a YOLO26n baseline

The 320-pixel starting configuration uses official COCO-pretrained `yolo26n.pt`, ten epochs, batch size one, zero data-loader workers, FP32, seed 42, and fixed SGD LR 0.001. Detection augmentation and multiscale training are disabled for this initial comparison. These choices fit the bounded 4 GB GPU check and establish a simple baseline. A future 640-pixel arm should use a fresh directory, the same starting weights, and the same budget and settings. Model family, training objective, and checkpoint selection still differ between YOLO and Faster R-CNN.

The exporter verifies the exact seed-42 manifest SHA-256 and the 1,260/270/270 membership counts. It copies the train and validation JPEGs to the run directory and encodes the existing validated XYXY boxes as normalized center-x, center-y, width, and height. YOLO uses IDs 0–5 in the same class order. The holdout check uses manifest filenames only. The Ultralytics dataset configuration contains only train and validation paths. [Dataset layout](data/README.md)

Use a separate environment so pip leaves the working PyTorch environment alone. The verified combination is Python 3.11.0, Ultralytics `8.4.231`, OpenCV `5.1.0.95`, PyTorch `2.11.0+cu128`, TorchVision `0.26.0+cu128`, CUDA 12.8, and pycocotools `2.0.11`. From the project root, set up `.venv-yolo` once after the original `.venv` detection and training extras are available. The `.pth` file lets the separate environment reuse the local CUDA packages and import SteelSight source. [Pinned Ultralytics release](https://pypi.org/project/ultralytics/8.4.231/)

```powershell
.\.venv\Scripts\python.exe -m venv .venv-yolo
if ($LASTEXITCODE -ne 0) { throw 'YOLO environment creation failed' }
@((Join-Path $PWD '.venv\Lib\site-packages'), (Join-Path $PWD 'src')) |
    Set-Content -Encoding ascii .venv-yolo\Lib\site-packages\steelsight-shared.pth
$python = '.\.venv-yolo\Scripts\python.exe'
& $python -m pip install --isolated --only-binary=:all: 'ultralytics==8.4.231' 'opencv-python==5.1.0.95' 'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
if ($LASTEXITCODE -ne 0) { throw 'Pinned GPU environment could not be resolved' }
$weightsDir = 'artifacts/yolo/pretrained'
New-Item -ItemType Directory -Path $weightsDir -Force | Out-Null
if (-not (Test-Path "$weightsDir/yolo26n.pt")) {
    Invoke-WebRequest -UseBasicParsing -ErrorAction Stop -Uri 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt' -OutFile "$weightsDir/yolo26n.pt"
}
Get-FileHash "$weightsDir/yolo26n.pt" -Algorithm SHA256
```

The verified release file has SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. Ultralytics publishes the code and YOLO26 assets under AGPL-3.0 and offers an Enterprise license. Review the AGPL source and network-use obligations before distributing the project or weights or offering a hosted service. Ultralytics offers Enterprise terms for proprietary deployment. [Official asset release](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [Ultralytics licensing](https://www.ultralytics.com/license)

For a bounded GPU check, `--smoke` trains for one epoch with one manifest image per category in each of train and validation. The common evaluation uses that same six-image validation subset. A preflight run and a full run each need a fresh output directory.

```powershell
$python = '.\.venv-yolo\Scripts\python.exe'
$run = 'artifacts/yolo/smoke-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python -m steelsight.yolo.train --smoke --imgsz 320 --output-dir $run
if ($LASTEXITCODE -ne 0) { throw 'YOLO GPU preflight failed' }
& $python -m steelsight.yolo.evaluate --smoke --run $run --output-dir "$run/common-coco" --compare-to 'artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt'
```

Start full training explicitly and then compare on the 270 validation images. `--compare-to` is repeatable and accepts any of the saved Faster R-CNN checkpoints listed in the research report.

```powershell
$python = '.\.venv-yolo\Scripts\python.exe'
$run = 'artifacts/yolo/yolo26n-320'
& $python -m steelsight.yolo.train --imgsz 320 --epochs 10 --output-dir $run
if ($LASTEXITCODE -ne 0) { throw 'YOLO training failed' }
& $python -m steelsight.yolo.evaluate --run $run --output-dir "$run/common-coco" `
    --compare-to 'artifacts/runs/neudet-baseline-20261207T164249450645Z/best.pt' `
    --compare-to 'artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt' `
    --compare-to 'artifacts/experiments/neudet-input-resolution/640/best.pt'
```

**Ultralytics validation.** `ultralytics/results.csv` and `args.yaml` record the framework’s own metrics and effective settings. Its validation fitness chooses `ultralytics/weights/best.pt`. `training.json` records that selection, package versions, actual split sizes, weights hashes, training parameter count, checkpoint size, duration, and peak allocated and reserved GPU memory.

**Common COCO validation.** `common-coco/summary.csv`, `summary.json`, and `comparison-*.csv` report overall and per-class AP@0.50, AP@0.75, and AP@0.50:0.95 using SteelSight’s existing evaluator. Predictions arrive in original-image XYXY and the evaluator uses the same XML-derived ground truth for both frameworks. Common scoring uses a 0.05 score cutoff and at most 100 detections per image. The report records the YOLO prediction head mode and NMS setting. Use these common AP values for cross-framework comparisons. The six-image smoke run verifies that the pipeline runs end to end. Use the full validation split to assess accuracy.

The common evaluation measures synchronized batch-one latency from decoded RGB tensor to CPU predictions after five warmups. The scope includes preprocessing, transfers and postprocessing. It excludes disk I/O and COCO scoring, and differs from the earlier resolution report’s model-forward timing. The common report also records inference peak PyTorch memory. All generated datasets, weights, and logs stay under Git-ignored `artifacts/`.

### Diagnose YOLO confidence sensitivity

Use `--confidence` on the common evaluation CLI to set the YOLO prediction cutoff. The default remains `0.05`. Pass a fresh output directory for each cutoff. The JSON report records the cutoff, total prediction count, and counts for all six classes. The [YOLO26n diagnostic](docs/experiments/neudet-yolo26n-diagnostic.md) includes the four-cutoff PowerShell commands, separate native and shared COCO findings, and the duplicate annotation audit.

### Run the YOLO26n cosine-40 experiment

`--recipe cosine-40` verifies the original COCO-pretrained `yolo26n.pt` checksum and selects 320-pixel inputs, 40 epochs, batch size 1, FP32, seed 42, and SGD at `0.001`. The schedule uses a one-epoch warmup with a zero starting bias rate, then cosine decay toward `0.0001` (`lrf=0.1`). Augmentation uses `fliplr=0.5`, `translate=0.05`, `scale=0.10`, and `hsv_v=0.05`. Hue, saturation, mosaic, mixup, cutmix, and multiscale stay disabled. The existing baseline remains the default recipe. [Ultralytics training settings](https://docs.ultralytics.com/modes/train/)

For a bounded check, use a fresh output and `--smoke`. The cosine smoke run uses the first manifest image per class in each split and runs two epochs, so it can exercise both warmup and decay. The shortened schedule uses a two-epoch horizon.

```powershell
$python = '.\.venv-yolo\Scripts\python.exe'
$smoke = 'artifacts/yolo/yolo26n-320-cosine-40-smoke-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python -m steelsight.yolo.train --recipe cosine-40 --smoke --output-dir $smoke
if ($LASTEXITCODE -ne 0) { throw 'Cosine-40 preflight failed' }
& $python -m steelsight.yolo.evaluate --run $smoke --smoke --confidence 0.001 --output-dir "$smoke/common-coco" --compare-yolo-run 'artifacts/yolo/yolo26n-320'
```

Start the full experiment explicitly from the project root. The second command evaluates both YOLO checkpoints at confidence `0.001` on the same 270 validation images and re-scores the two Faster R-CNN references using their saved detector settings.

```powershell
$python = '.\.venv-yolo\Scripts\python.exe'
$run = 'artifacts/yolo/yolo26n-320-cosine-40'
& $python -m steelsight.yolo.train --recipe cosine-40 --output-dir $run
if ($LASTEXITCODE -ne 0) { throw 'Cosine-40 training failed' }
& $python -m steelsight.yolo.evaluate --run $run --confidence 0.001 --output-dir "$run/common-coco" `
    --compare-yolo-run 'artifacts/yolo/yolo26n-320' `
    --compare-to 'artifacts/experiments/neudet-backbone-ablation/stages-2-extended/best.pt' `
    --compare-to 'artifacts/experiments/neudet-input-resolution/640/best.pt'
```

`training.json` records the recipe, planned and effective settings, selected epoch, checkpoint size and GPU memory. `ultralytics/results.csv` records losses, learning rates and native validation metrics, and `ultralytics/results.png` and `BoxPR_curve.png` show training curves and native precision-recall curves. `common-coco/comparison-yolo.csv` and `comparison-*.csv` report overall and per-class shared COCO AP and deltas. `common-coco/summary.json` also records latency, inference peak GPU memory, and checkpoint metadata for the comparisons. The [research report](docs/experiments/neudet-yolo26n-diagnostic.md#milestone-11-cosine-40-experiment) records the bounded verification and full-validation reference results.

## Milestone 14 · Crazing ROI classification weight

The ROI audit attributed 14 of 26 recoverable non-wide crazing misses to low confidence. This experiment tests whether weighting crazing targets during training recovers some of those misses at the same operating thresholds, and measures the cost in false positives. Both arms keep native Faster R-CNN inference and NMS at IoU `0.50`.

`--crazing-roi-classification-weight` multiplies the classification cross-entropy of sampled ROI proposals whose assigned target is crazing. The loss is still divided by the total number of sampled proposals. Background and other class contributions keep their original coefficients, and neither the RPN losses nor ROI box regression is scaled by this setting. Weight `1.0` uses TorchVision's native objective directly. Logs and history distinguish the raw sum of the four detector losses from the weighted total used for the optimizer. A resume inherits the saved weight, with `1.0` for legacy checkpoints. An explicit CLI override records the old and new values in run and checkpoint metadata.

From the project root, the following commands continue the same epoch-28 checkpoint for five additional epochs through epoch 33 on the seed-42 split. Both arms restore the saved optimizer and RNG streams and use the same fixed SGD learning rate, 640-pixel resize, two trainable MobileNet stages, batch size 1, and ROI box weight `2.0`. Each arm selects its best new epoch by validation mAP@0.50:0.95. For a bounded CUDA preflight, add `--dry-run` and use fresh output directories such as `dry-weight-1` and `dry-weight-1.5`. It runs up to two train and two validation batches per arm.

```powershell
$python = '.\.venv\Scripts\python.exe'
$parent = 'artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt'
$run = 'artifacts/experiments/neudet-crazing-roi-classification-weight'
$shared = @('--resume', $parent, '--epochs', '33', '--input-resolution', '640',
    '--trainable-backbone-stages', '2', '--batch-size', '1', '--seed', '42',
    '--learning-rate', '0.00015', '--roi-box-loss-weight', '2.0', '--lr-scheduler', 'none',
    '--early-stopping-patience', '0', '--device', 'cuda')
& $python -m steelsight.detection.train @shared --crazing-roi-classification-weight 1.0 --output-dir "$run/weight-1"
if ($LASTEXITCODE -ne 0) { throw 'Control training failed' }
& $python -m steelsight.detection.train @shared --crazing-roi-classification-weight 1.5 --output-dir "$run/weight-1.5"
if ($LASTEXITCODE -ne 0) { throw 'Candidate training failed' }
```

After both runs finish, compare best checkpoints on the same 270 validation images. The shared evaluator uses the native score floor for both checkpoints and reports overall and all six class AP values at IoU `0.50`, `0.75`, and `0.50:0.95`. Separately, the operating-point audit uses the same confidence cutoffs for both checkpoints and reports crazing precision, recall, F1, and TP/FP/FN counts at IoU `0.50` and `0.75`, including recall grouped by ground-truth shape. Wide boxes have original width/height of at least `1.5`. The test split remains held out.

```powershell
& $python -m steelsight.detection.evaluate --compare-to "$run/weight-1/best.pt" `
    --checkpoint "$run/weight-1.5/best.pt" --output-dir "$run/comparison"
if ($LASTEXITCODE -ne 0) { throw 'Paired COCO evaluation failed' }
foreach ($arm in 'weight-1', 'weight-1.5') {
    & $python -m steelsight.detection.crazing_postprocess --checkpoint "$run/$arm/best.pt" `
        --crazing-nms 0.50 --confidences 0.10 0.20 0.30 --output-dir "$run/$arm/operating-points"
    if ($LASTEXITCODE -ne 0) { throw "Operating-point evaluation failed for $arm" }
}
```

Use confidence `0.30` and IoU `0.50` as the primary non-wide recall comparison, with IoU `0.75` as a localization check. Compare the absolute change in non-wide true positives and overall crazing false positives at each common cutoff. Use crazing AP and precision/F1 to assess the trade-off, and review overall and other class AP for regressions. A recall increase alone is insufficient evidence of better recognition. CUDA ROI Align backward can be nondeterministic even when both arms restore the same RNG streams.

## Milestone 15 · ROI focal loss

The [Milestone 14 results](docs/research/milestone-14-results.md) showed that crazing class weighting increased non-wide recall but also added 62 false positives at confidence `0.30` and IoU `0.50`. Milestone 15 tests whether focusing ROI classification on harder sampled examples improves that trade-off.

`--roi-focal-gamma 0.0` retains native cross-entropy when the crazing weight is `1.0`. Positive gamma multiplies each sampled ROI's cross-entropy by `(1 - p_t)^gamma`, where `p_t` is the predicted probability of its sampled target class. Gradients flow through this factor. The objective averages over all sampled ROIs, including background. An optional crazing weight scales the focal terms for crazing targets only. Both arms below use a crazing weight of `1.0` and ROI box weight `2.0`. The RPN, box regression objective, inference, NMS, and score filtering keep their existing behavior.

The parent checkpoint supplies the weights, optimizer, and RNG state for both arms. Checkpoints save gamma, and a resume inherits the saved value. Legacy checkpoints imply gamma `0.0`. An explicit change is recorded in the new checkpoint metadata and training log. History keeps the sum of the native detector losses separate from the objective used for backward.

These PowerShell commands run epochs 29–33 from the same epoch-28 parent. For a bounded CUDA check, add `--dry-run` to each command and choose fresh output directories. A dry run processes up to two train batches and two validation images per arm.

```powershell
$python = '.\.venv\Scripts\python.exe'
$parent = 'artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt'
$run = 'artifacts/experiments/neudet-roi-focal-loss'
$shared = @('--resume', $parent, '--epochs', '33', '--input-resolution', '640',
    '--trainable-backbone-stages', '2', '--batch-size', '1', '--seed', '42',
    '--learning-rate', '0.00015', '--roi-box-loss-weight', '2.0',
    '--crazing-roi-classification-weight', '1.0', '--lr-scheduler', 'none',
    '--early-stopping-patience', '0', '--device', 'cuda')
& $python -m steelsight.detection.train @shared --roi-focal-gamma 0.0 --output-dir "$run/gamma-0"
if ($LASTEXITCODE -ne 0) { throw 'Gamma-0 control training failed' }
& $python -m steelsight.detection.train @shared --roi-focal-gamma 2.0 --output-dir "$run/gamma-2"
if ($LASTEXITCODE -ne 0) { throw 'Gamma-2 candidate training failed' }
```

After training, use the same validation commands and settings as Milestone 14 with `gamma-0` and `gamma-2` in place of the two weight directories. Compare overall and class AP at IoU `0.50`, `0.75`, and `0.50:0.95`. At confidence `0.30` and IoU `0.50`, compare absolute crazing false positives, precision, F1, and non-wide recall. The saved Milestone 14 control offers a historical cross-entropy reference. The proposed paired run records both arms on the same code revision. CUDA ROI Align backward can still introduce run-to-run differences.

## Milestone 16 · Crazing hard-negative weighting

[Milestone 15](docs/research/milestone-15-results.md) increased crazing recall but also increased false positives at confidence `0.30` and IoU `0.50`. This experiment tests whether giving more weight to background proposals that the model scores highly for crazing improves that trade-off.

`--crazing-hard-negative-weight` defaults to `1.0`, which skips mining. At `2.0`, each training image ranks its sampled background ROIs by detached softmax probability for crazing and doubles the loss terms for the first `ceil(0.25 × background count)` ROIs. Ties use the original sampled ROI order. An image with no sampled background contributes zero selected ROIs. The denominator is the total number of sampled ROIs across the batch. The TorchVision sampler and labels stay unchanged, and positive ROIs still follow the existing cross-entropy, focal, and crazing weight settings. Both arms here use ordinary cross-entropy with a crazing weight of `1.0`.

Checkpoints record the weight and fixed fraction in `configuration`. A resume inherits the saved weight, with `1.0` for legacy checkpoints. Explicit changes appear in `train.log` and checkpoint metadata. History records raw detector loss separately from the optimization objective. The bounded verification records per-batch sampled and selected counts, raw losses, and gradient norms in `diagnostics.json` in the `smoke-weight-1` and `smoke-weight-2` artifact directories.

After review, run the paired continuations from the project root. Each arm trains epochs 29–33 from the same epoch-28 checkpoint and selects its best checkpoint by validation mAP@0.50:0.95. To repeat a bounded training check, add `--dry-run` and choose fresh output directories. This limits each arm to two training batches and two validation images at epoch 29.

```powershell
$python = '.\.venv\Scripts\python.exe'
$parent = 'artifacts/experiments/neudet-roi-box-loss-weight/weight-2/best.pt'
$run = 'artifacts/experiments/neudet-crazing-hard-negative'
$shared = @('--resume', $parent, '--epochs', '33', '--input-resolution', '640',
    '--trainable-backbone-stages', '2', '--batch-size', '1', '--seed', '42',
    '--learning-rate', '0.00015', '--roi-box-loss-weight', '2.0',
    '--crazing-roi-classification-weight', '1.0', '--roi-focal-gamma', '0.0',
    '--lr-scheduler', 'none', '--early-stopping-patience', '0', '--device', 'cuda')
& $python -m steelsight.detection.train @shared --crazing-hard-negative-weight 1.0 --output-dir "$run/weight-1"
if ($LASTEXITCODE -ne 0) { throw 'Hard-negative control training failed' }
& $python -m steelsight.detection.train @shared --crazing-hard-negative-weight 2.0 --output-dir "$run/weight-2"
if ($LASTEXITCODE -ne 0) { throw 'Hard-negative candidate training failed' }
```

Use the fixed 270-image validation split and native NMS and score filtering for both arms. Compare overall and per-class AP@0.50, AP@0.75, and AP@0.50:0.95. At confidence `0.30`, compare crazing TP, FP, FN, precision, recall, F1, and wide and non-wide recall at IoU `0.50` and `0.75`. Review `sweep.csv` for changes in background errors, class confusion, localization, and duplicates at that same operating point. This distinguishes fewer false positives from a general score reduction that also costs recall.

```powershell
& $python -m steelsight.detection.evaluate --compare-to "$run/weight-1/best.pt" `
    --checkpoint "$run/weight-2/best.pt" --output-dir "$run/comparison"
foreach ($arm in 'weight-1', 'weight-2') {
    & $python -m steelsight.detection.crazing_postprocess --checkpoint "$run/$arm/best.pt" `
        --crazing-nms 0.50 --confidences 0.30 --output-dir "$run/$arm/operating-points"
    & $python -m steelsight.detection.sweep --checkpoint "$run/$arm/best.pt" --output-dir "$run/$arm/error-sweep"
}
```

## Milestone 17 · Matched-recall crazing analysis

Compare the two trained Milestone 16 checkpoints on the 270 seed-42 validation images. Each checkpoint runs inference once with its native NMS, score floor, and detection cap. The analysis matches crazing boxes in descending score order once per image and IoU, then caches the scored match outcomes. It evaluates every distinct native score with an inclusive cutoff. Equal scores enter at the same cutoff and retain detector order within an image for matching.

```powershell
$run = 'artifacts/experiments/neudet-crazing-hard-negative'
& .\.venv\Scripts\python.exe -m steelsight.detection.matched_recall `
    --control "$run/weight-1/best.pt" --candidate "$run/weight-2/best.pt" `
    --output-dir 'artifacts/evaluations/neudet-crazing-matched-recall-rerun'
```

`threshold-curves.csv` reports TP, FP, FN, precision, recall, F1, and shape-specific recall at IoU `0.50` and `0.75`. `matched-recall.csv` gives the highest cutoff per model reaching each target set by the two models' recall at confidence `0.30` and IoU `0.50`. An unreachable target reports the best attainable recall and its shortfall. IoU `0.75` results reuse the selected cutoffs. `summary.json` records provenance and fixed-threshold counts. `precision-recall.png` shows the curves and marks confidence `0.30`. Reruns require a fresh output directory.

On this validation split, both targets matched exactly. At 58% recall the candidate had 147 false positives versus the control's 151, compared with 73 versus 151 at the fixed cutoff. At 37% matched recall it had 64 versus 71. The candidate's cutoff had to be lower at both targets, and its IoU `0.75` recall was lower at both matched operating points. The large fixed-cutoff reduction was therefore mostly associated with lower scores and fewer retained detections. The modest precision gains at the two IoU `0.50` targets did not carry over to tighter matches.

## Milestone 18 · Release-candidate selection

The selected release candidate is the Milestone 14 Faster R-CNN control at epoch 33, with verified validation AP50 `0.711570`, AP75 `0.328419`, and mAP50:95 `0.364383`. Its frozen configuration records the checkpoint and manifest SHA-256, class mapping, 640-pixel resize, native postprocessing and software provenance. Human review uses confidence `0.30` after native filtering. COCO AP uses the complete native output. See the [model card](docs/model-card.md), [release specification](docs/release-candidate.json), and [selection and failure analysis](docs/research/milestone-18-results.md).

## Milestone 19 · Independent held-out evaluation completed

The frozen Milestone 14 control completed independent evaluation on 270 held-out NEU-DET images with 633 annotations. Test AP50 is `0.733572`, AP75 is `0.335210`, and mAP50:95 is `0.371378`, compared with validation mAP50:95 of `0.364383`. At confidence 0.30 and IoU 0.50, it achieved 78.20% overall recall and 54.94% precision. Tight crazing localization remains a limitation, with 15/112 matches at IoU 0.75. The recorded median inference latency is 40.506 ms/image and peak GPU allocated memory is 195.951 MiB in the defined batch-one timing scope.

The [independent test report](docs/research/milestone-19-results.md) records the verified metrics, resource measurements, error analysis and provenance. The [evaluation protocol](docs/research/milestone-19-evaluation-protocol.md) documents the frozen methodology. The model and pre-evaluation specification remain fixed, with completion recorded by the saved run status. Local generated reports reside at `artifacts/evaluations/milestone-19-final-test-20261218-210956473/`.

## Milestone 20 · Local inspection application

SteelSight includes a React/TypeScript interface built with Vite and Tailwind CSS, backed by a FastAPI inspection service. The browser sends a single image to the API, which validates and decodes it in memory, restores the frozen detector at process startup, and returns class labels, confidence scores, original displayed-image XYXY coordinates, per-class counts and request inference time. The interface supports an interactive overlay, original-resolution annotated PNG and structured JSON downloads, and a research page with the independent NEU-DET test results and known limitations.

The service verifies [the release specification](docs/release-candidate.json), the selected checkpoint and the original manifest hashes, and the restored detector's preprocessing and postprocessing. The local checkpoint is `artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt` (epoch 33). It is required alongside `data/processed/NEU-DET/splits/seed-42.json` for provenance verification. No dataset images or annotations are loaded by the application. The detector resizes to its frozen 640-pixel configuration, keeps the native score floor (>0.05), NMS IoU 0.50 and 100-detection cap, then applies the application cutoff (≥0.30) to the native predictions. Independent AP metrics retain their original all-native-predictions definition.

### Local setup and startup (PowerShell)

Use the existing Python 3.11 detection environment with PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, Pillow and the previously installed training/evaluation extras. The web extras add FastAPI, Pydantic and Uvicorn, with HTTPX for testing. Use Node.js 24 (verified with 24.15.0) and npm; `frontend/package-lock.json` pins the frontend dependency tree.

From the repository root, install the web extras without replacing the existing CUDA environment:

```powershell
Set-Location D:\Projects\SteelSight
& .\.venv\Scripts\python.exe -m pip install -e '.[web,web-test]'
Set-Location frontend
npm.cmd ci
```

Start the backend in one PowerShell window:

```powershell
Set-Location D:\Projects\SteelSight
& .\.venv\Scripts\python.exe -m uvicorn steelsight.web.app:app --host 127.0.0.1 --port 8000
```

Start the frontend in a second window:

```powershell
Set-Location D:\Projects\SteelSight\frontend
npm.cmd run dev
```

Open http://127.0.0.1:5173. Vite proxies requests under `/api` to the backend. The model is loaded once in each backend process. By default the server uses CUDA when available and CPU otherwise. Set `$env:STEELSIGHT_DEVICE = 'cpu'` before starting Uvicorn to force CPU operation, or use `'cuda'` to require CUDA. Milestone 21 measured CPU application latency on synthetic images in the local environment. Run from the project root or set `STEELSIGHT_ROOT` to the local repository directory.

### API and input contract

| Method and route | Response |
| --- | --- |
| `GET /api/health` | Model readiness, active device and safe initialization message if unavailable. |
| `GET /api/live` | Liveness after application startup. |
| `GET /api/ready` | HTTP 200 for a verified loaded model, otherwise HTTP 503. |
| `GET /api/model` | Verified model identity, class mapping, frozen settings, recorded independent test metrics, upload limits and limitations. |
| `POST /api/predict` | Raw JPEG or PNG request body. Returns the displayed image dimensions, model identity, confidence cutoff, scored detections, counts, inference milliseconds and a base64 PNG preview. |

The maximum request body is 10 MiB. Decoded images must be single-frame JPEG or PNG, at most 4096 pixels per side and 8 million pixels in total. The service validates actual image bytes, applies EXIF orientation, converts to RGB and supplies float32 CHW tensors in [0, 1]. TorchVision performs normalization and resizing. The response preview contains the original orientation-corrected pixels without source metadata, so overlays and PNG exports use the same coordinates. A JSON download excludes the embedded preview and retains the original floating-point scores and coordinates. Inference time includes transfer to the model device, the detector forward pass and transfer of results back to CPU, with CUDA synchronization when applicable. It excludes decoding, encoding, waiting for the inference lock and network latency.

### Diagnose an uploaded image

To inspect scores before the application cutoff, run a separate local command from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m steelsight.web.diagnose "C:\path\to\surface.jpg"
```

The diagnostic uses the verified frozen checkpoint and the same upload preprocessing. It prints the displayed input dimensions, model resize settings, total native detections after the 0.05 score floor and native NMS, the ten highest-confidence predictions, and the number retained at confidence 0.30. It accepts local uploads outside the project dataset directory and performs one forward pass. A zero application count can mean that native predictions have scores below 0.30, or that no predictions survived the native postprocessing.

### Verification

```powershell
Set-Location D:\Projects\SteelSight
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
Set-Location frontend
npm.cmd test
npm.cmd run typecheck
npm.cmd run build
```

Web tests generate synthetic images and mock detector outputs. The optional real-model smoke test is a single inspection of a generated image without dataset access. See the [model card](docs/model-card.md) and [independent evaluation report](docs/research/milestone-19-results.md) for benchmark context. Scores are uncalibrated and crazing localization remains weak. A result with no retained detections is not evidence that the steel is defect-free. Human review is required.

To include the YOLO-specific research tests, run the Python test command with the previously configured `.venv-yolo\Scripts\python.exe` environment and the web-test extras available.

The application binds to loopback in local development and restricts development CORS to the local frontend origins. Uploads are processed in memory and discarded, with user-requested downloads produced in the browser. Milestone 21 adds a one-request admission limit, rate and timeout controls, production host/CORS configuration and static security headers. The PNG preview adds response memory and transport overhead, especially for large inputs. The application has no user authentication or industrial quality-control certification.

## Milestone 21 · Deployment readiness and portfolio

The [deployment guide](docs/deployment.md) describes the digest-pinned CPU container, private artifact provisioning and the independently deployable Cloudflare-compatible frontend. The production build uses same-origin API routing or a configured HTTPS API origin. The synthetic CPU benchmark measured approximately 174 ms median application latency on 200 × 200 inputs, 1199 ms on the maximum 8-MP image size, and a process peak working set of 1210 MiB in the Windows development environment. Local Linux/amd64 Docker testing subsequently passed with 2 CPUs and 2 GiB memory. The large-image request reported 202.18 ms inference time and the post-request container memory snapshot was 506.9 MiB. Qualification and peak-memory measurement on the intended deployment host, dependency/security review and artifact redistribution rights remain release gates. See the [Docker test results](docs/research/milestone-21-results.md) and [portfolio showcase](docs/portfolio.md).

## Static portfolio preview

From the repository root, serve only the [portfolio directory](portfolio/) on loopback. No package installation, Docker image, API, model or dataset is needed.

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory portfolio
```

Open [the local portfolio](http://127.0.0.1:8765/) and stop the server with Ctrl+C. The chart uses the [independent evaluation report](docs/research/milestone-19-results.md). The coil and six textures are original procedural illustrations. The demonstration boxes and scores are illustrative. The SVGs are original, and the social card is a rendering of the hero. Manrope Latin is self-hosted under the [SIL Open Font License](portfolio/assets/OFL.txt).

The site is independent of the React inspection dashboard. Keep the [artifact restrictions](data/README.md) in force. Before any separately approved publication, set an absolute social image URL and canonical URL for the confirmed host. Check that the host applies [the static response headers](portfolio/_headers). Python's preview server serves the HTML policy but does not interpret this host configuration.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/steelsight/`](src/steelsight/) | Importable Python package |
| [`src/steelsight/web/`](src/steelsight/web/) | Frozen-model inspection API |
| [`frontend/`](frontend/) | React dashboard and frontend tests |
| [`portfolio/`](portfolio/) | Independent static case study and synthetic inspection preview |
| [`Dockerfile`](Dockerfile) | CPU inference container build |
| [`deployment/`](deployment/) | Runtime dependency pins and environment example |
| [`tests/`](tests/) | Automated tests |
| [`docs/project-plan.md`](docs/project-plan.md) | Milestones and architecture assumptions |
| [`data/README.md`](data/README.md) | Dataset storage and provenance |
| [`AGENTS.md`](AGENTS.md) | Development guidelines for Codex |
| [`pyproject.toml`](pyproject.toml) | Packaging and development tool configuration |

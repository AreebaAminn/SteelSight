# SteelSight

SteelSight is a computer vision portfolio project for inspecting steel surfaces. Its goal is to detect visible defects and turn model predictions into inspection outputs that someone can review. The project validates NEU-DET annotations, renders labeled examples, creates reproducible splits, and provides a Faster R-CNN training and validation pipeline.

## Planned features

- Use OpenCV for image decoding and preprocessing, with shared input handling for training and inference.
- Run the first full PyTorch baseline and review its validation results.
- Run inference on individual images and folders. Add visual overlays when the selected dataset supports localization.
- Report baseline results and recurring failure cases using the evaluation protocol defined after dataset review.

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
| `best.pt` | Model and optimizer state for the best validation epoch, its metrics, and metadata including manifest hash, label mapping, seed, configuration, software versions, device, and Git revision |
| `history.csv` | Mean batch loss, both validation mAP values, elapsed training and validation time, and PyTorch peak allocated and reserved GPU memory for each epoch |
| `train.log` | Run settings, per-epoch summaries, and best-checkpoint updates |
| `curves.png` | Training loss and both validation mAP curves, generated when the run completes |

The pipeline seeds Python, NumPy, PyTorch, and the training shuffle and requests deterministic algorithms in warning mode. CUDA ROI Align backward can still produce numerical differences. GPU memory columns are blank for CPU runs. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

Run the evaluator and pipeline tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. They use synthetic CPU images and require the `detection` and `train` extras.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/steelsight/`](src/steelsight/) | Importable Python package |
| [`tests/`](tests/) | Automated tests |
| [`docs/project-plan.md`](docs/project-plan.md) | Milestones and architecture assumptions |
| [`data/README.md`](data/README.md) | Dataset storage and provenance |
| [`AGENTS.md`](AGENTS.md) | Development guidelines for Codex |
| [`pyproject.toml`](pyproject.toml) | Packaging and development tool configuration |

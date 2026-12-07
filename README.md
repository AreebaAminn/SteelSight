# SteelSight

SteelSight is a computer vision portfolio project for inspecting steel surfaces. Its goal is to detect visible defects and turn model predictions into inspection outputs that someone can review. The project validates NEU-DET annotations, renders labeled examples, and creates reproducible dataset splits.

## Planned features

- Use OpenCV for image decoding and preprocessing, with shared input handling for training and inference.
- Train a PyTorch baseline and record the settings needed to reproduce it.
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

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/steelsight/`](src/steelsight/) | Importable Python package |
| [`tests/`](tests/) | Automated tests |
| [`docs/project-plan.md`](docs/project-plan.md) | Milestones and architecture assumptions |
| [`data/README.md`](data/README.md) | Dataset storage and provenance |
| [`AGENTS.md`](AGENTS.md) | Development guidelines for Codex |
| [`pyproject.toml`](pyproject.toml) | Packaging and development tool configuration |

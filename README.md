# SteelSight

SteelSight is a computer vision portfolio project for inspecting steel surfaces. Its goal is to detect visible defects and turn model predictions into inspection outputs that someone can review. The repository currently contains the Python project scaffold and the engineering plan.

## Planned features

- Validate image and annotation files and generate reproducible dataset splits.
- Use OpenCV for image decoding and preprocessing, with shared input handling for training and inference.
- Train a PyTorch baseline and record the settings needed to reproduce it.
- Run inference on individual images and folders. Add visual overlays when the selected dataset supports localization.
- Report baseline results and recurring failure cases using the evaluation protocol defined after dataset review.

The scaffold targets Python 3.11 or newer. Dataset labels will determine the prediction format. Image-level labels support classification, bounding boxes support detection, and masks support segmentation. The milestones and working assumptions are in the [project plan](docs/project-plan.md). Dataset layout and provenance requirements are in the [data guide](data/README.md).

## Local development

From the project root in PowerShell, create a virtual environment, install the scaffold in editable mode, and run the smoke test.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. The scaffold has zero runtime dependencies. To use the optional lint and type checks, install the `dev` extra and run them with the virtual environment’s Python.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy src tests
```

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/steelsight/`](src/steelsight/) | Importable Python package |
| [`tests/`](tests/) | Automated tests |
| [`docs/project-plan.md`](docs/project-plan.md) | Milestones and architecture assumptions |
| [`data/README.md`](data/README.md) | Dataset storage and provenance |
| [`AGENTS.md`](AGENTS.md) | Development guidelines for Codex |
| [`pyproject.toml`](pyproject.toml) | Packaging and development tool configuration |

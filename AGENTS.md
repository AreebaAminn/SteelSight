# SteelSight development guidelines

## Scope and workflow

- SteelSight has a permanent hard budget of $0 across all milestones. Do not recommend, provision or use paid hosting, VPSs, paid subscriptions, paid APIs, services that require a payment card, or resources that could incur charges, including automatic upgrades and billable overages.
- Prefer free and open-source tools, local Docker inference, and genuinely free CI/CD and static portfolio hosting with no billing risk.
- Check current free limits against measured workload needs and preserve security, privacy and licensing restrictions. If continuous hosting cannot meet these conditions, explain the limits and provide a $0 alternative.
- Review relevant files and existing changes before editing. Preserve user work and keep changes focused on the current task.
- Keep `README.md`, `docs/project-plan.md`, and `data/README.md` aligned with changes to setup, architecture, and data handling.
- Download datasets, install large dependencies, and start training only when the active task authorizes that work.

## Python and architecture

- Put importable code in `src/steelsight/` and automated tests in `tests/`. Type public functions and make image and annotation contracts explicit.
- Keep dataset ingestion and validation, preprocessing, modeling, training, and inference independently testable. Share preprocessing between training and inference where their behavior must match.
- Resolve dataset and artifact paths through configuration. Keep imports free of filesystem writes, downloads, and device initialization.
- Document assumptions about label format, prediction output, image preprocessing, and compute before implementing a model. Use OpenCV for image I/O and preprocessing and PyTorch for modeling when those stages begin.

## Data and reproducibility

- Keep raw dataset versions immutable. Record provenance, license, annotation schema, and the code and configuration used to produce derived data.
- Make split membership reproducible and keep related images together when source identifiers are available. Select evaluation metrics after the task and labels are defined and before comparing models.
- For each training run, record the code revision, dataset version, split, configuration, seeds, dependency versions, and device. Store generated artifacts and credentials outside version control.

## Verification

- Run `python -m unittest discover -s tests -v` from the project root after installing the package. When the development tools are available, run `python -m ruff check .` and `python -m mypy src tests`.
- Add focused regression tests for behavior changes. Keep unit tests runnable on CPU with small fixtures, and document any integration tests that require external data or hardware.
- Report the checks you ran and any verification gaps.

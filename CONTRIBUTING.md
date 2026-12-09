# Contributing to SteelSight

Thank you for your interest in contributing to SteelSight, a computer vision project for steel surface defect detection.

## Getting Started

1. Fork the repository or create a feature branch from `main`.
2. Set up the Python development environment following the README.
3. Keep changes focused and include tests where appropriate.
4. Run the automated tests before submitting a pull request.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Research and Dataset Guidelines

- Preserve the existing seed-42 dataset split when comparing models.
- Do not use the held-out test set for training, hyperparameter selection, or development experiments.
- Do not commit raw datasets, pretrained model weights, generated checkpoints, experiment artifacts, or credentials.
- Record model configurations, random seeds, evaluation metrics, and hardware information when contributing experiments.
- Respect dataset and third-party software licenses.

## Pull Requests

Describe the purpose of the change, summarize relevant tests, and link any related issues. For experiments, explain how the results were reproduced.

## Reporting Issues

Use GitHub Issues to report bugs, documentation problems, or proposed improvements. Include reproduction steps and relevant error messages when possible.

"""Compare completed one-stage and two-stage SteelSight runs on the same validation split."""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from pickle import UnpicklingError
from statistics import median
from typing import cast

import torch
from torch.utils.data import DataLoader

from steelsight.data.detection import NEUDETDetectionDataset
from steelsight.detection.engine import collate_detection
from steelsight.detection.evaluate import load_checkpoint
from steelsight.detection.evaluation import ClassAP, CocoBoxEvaluator, DetailedMetrics, infer_detections
from steelsight.detection.model import checkpoint_input_resolution
from steelsight.detection.reporting import EpochResult

SETTINGS = ("dataset_dir", "epochs", "batch_size", "learning_rate", "seed", "device", "dry_run")
CONTROLS = (
    "architecture", "initial_weights", "optimizer", "precision", "class_to_id",
    "train_split", "evaluation_split", "manifest_sha256", "determinism", "cublas_workspace_config",
    "device", "cuda_runtime", "python", "torch", "torchvision", "pillow", "numpy", "pycocotools",
)
AP_NAMES = ("ap_50", "ap_75", "ap_50_95")


@dataclass(frozen=True)
class TrainingRun:
    directory: Path
    metadata: dict[str, object]
    settings: dict[str, object]
    best_epoch: int
    batch_size: int
    batch_limit: int | None
    history: tuple[EpochResult, ...]


@dataclass(frozen=True)
class RunEvaluation:
    metrics: DetailedMetrics
    checkpoint: dict[str, object]
    postprocessing: dict[str, int | float]


def read_training_run(directory: Path, expected_stages: int) -> TrainingRun:
    """Read a complete history and its selected checkpoint without changing either file."""
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError(f"{directory}: expected a SteelSight checkpoint with format_version 1")
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("trainable_backbone_layers") != expected_stages:
        raise ValueError(f"{directory}: expected {expected_stages} trainable MobileNet stages")
    settings = metadata.get("configuration")
    if not isinstance(settings, dict) or any(name not in settings for name in SETTINGS):
        raise ValueError(f"{directory}: missing checkpoint training settings")
    if settings.get("trainable_backbone_stages", expected_stages) != expected_stages:
        raise ValueError(f"{directory}: checkpoint stage settings disagree")
    epochs, batch_size, dry_run = (settings[key] for key in ("epochs", "batch_size", "dry_run"))
    if (
        type(epochs) is not int or epochs < 1
        or type(batch_size) is not int or batch_size < 1
        or type(dry_run) is not bool
    ):
        raise ValueError(f"{directory}: invalid epoch, batch size, or dry-run setting")
    batch_limit = metadata.get("max_batches_per_split_per_epoch")
    if (dry_run and (type(batch_limit) is not int or batch_limit < 1)) or (not dry_run and batch_limit is not None):
        raise ValueError(f"{directory}: invalid validation batch limit for this run mode")

    def optional_float(value: str) -> float | None:
        return float(value) if value else None

    try:
        with (directory / "history.csv").open(encoding="utf-8", newline="") as file:
            history = tuple(EpochResult(
                epoch=int(row["epoch"]),
                train_batches=int(row["train_batches"]),
                validation_images=int(row["validation_images"]),
                train_loss=float(row["train_loss"]),
                val_map_50=float(row["val_map_50"]),
                val_map_50_95=float(row["val_map_50_95"]),
                duration_seconds=float(row["duration_seconds"]),
                peak_gpu_allocated_mib=optional_float(row["peak_gpu_allocated_mib"]),
                peak_gpu_reserved_mib=optional_float(row["peak_gpu_reserved_mib"]),
                learning_rate=optional_float(row.get("learning_rate", "")),
                next_learning_rate=optional_float(row.get("next_learning_rate", "")),
                training_duration_seconds=optional_float(row.get("training_duration_seconds", "")),
            ) for row in csv.DictReader(file))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{directory}: invalid history.csv: {error}") from error

    start_epoch = metadata.get("start_epoch", 1)
    if type(start_epoch) is not int or not 1 <= start_epoch <= epochs:
        raise ValueError(f"{directory}: invalid starting epoch")
    end_epoch = start_epoch if dry_run else epochs
    effective_epochs = end_epoch - start_epoch + 1
    recorded_epochs = [row.epoch for row in history]
    if metadata.get("effective_epochs") != effective_epochs or recorded_epochs != list(range(start_epoch, end_epoch + 1)):
        raise ValueError(f"{directory}: expected a complete history of {effective_epochs} epochs")
    if any(not isfinite(row.duration_seconds) or row.duration_seconds <= 0 for row in history):
        raise ValueError(f"{directory}: epoch durations must be positive and finite")
    if any(not (0 <= row.val_map_50 <= 1 and 0 <= row.val_map_50_95 <= 1) for row in history):
        raise ValueError(f"{directory}: history contains invalid validation AP")
    best = max(history, key=lambda row: row.val_map_50_95)
    if (checkpoint.get("selection_metric"), checkpoint.get("epoch"), checkpoint.get("best_score")) != (
        "val_map_50_95", best.epoch, best.val_map_50_95
    ):
        raise ValueError(f"{directory}: best checkpoint does not match the highest validation AP in history.csv")
    return TrainingRun(directory, metadata, settings, best.epoch, batch_size, batch_limit, history)


def validate_controls(baseline: TrainingRun, experiment: TrainingRun, *, vary_resolution: bool = False) -> None:
    """Require like-for-like training, software, hardware, and evaluation controls."""
    changed = [key for key in SETTINGS if baseline.settings[key] != experiment.settings[key]]
    changed.extend(
        key for key in CONTROLS
        if key not in baseline.metadata or key not in experiment.metadata or baseline.metadata[key] != experiment.metadata[key]
    )
    if baseline.batch_limit != experiment.batch_limit:
        changed.append("max_batches_per_split_per_epoch")
    if not vary_resolution and checkpoint_input_resolution(baseline.metadata) != checkpoint_input_resolution(experiment.metadata):
        changed.append("input_resolution")
    if changed:
        raise ValueError(f"Runs differ in controlled settings: {', '.join(changed)}")


def validate_workload(run: TrainingRun, train_images: int, validation_images: int) -> None:
    """Check that each recorded epoch used the expected split or dry-run prefix."""
    batches = ceil(train_images / run.batch_size)
    if run.batch_limit is not None:
        batches = min(batches, run.batch_limit)
        validation_images = min(validation_images, run.batch_limit * run.batch_size)
    if any((row.train_batches, row.validation_images) != (batches, validation_images) for row in run.history):
        raise ValueError(f"{run.directory}: history workload disagrees with the requested manifest")


def evaluate_run(
    run: TrainingRun, validation: NEUDETDetectionDataset, manifest_hash: str, device: torch.device
) -> RunEvaluation:
    """Score the selected checkpoint with its recorded validation budget and batch size."""
    model, checkpoint = load_checkpoint(run.directory / "best.pt", manifest_hash, device)
    postprocessing = {
        "score_threshold": model.roi_heads.score_thresh,
        "nms_threshold": model.roi_heads.nms_thresh,
        "detections_per_image": model.roi_heads.detections_per_img,
    }
    loader = DataLoader(
        validation, batch_size=run.batch_size, shuffle=False, num_workers=0, collate_fn=collate_detection,
    )
    evaluator = CocoBoxEvaluator()
    for image, target, prediction in infer_detections(model, islice(loader, run.batch_limit), device):
        evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
    metrics = evaluator.compute_details()
    if metrics.overall.images != run.history[0].validation_images:
        raise RuntimeError(f"{run.directory}: comparison image count disagrees with training history")
    return RunEvaluation(metrics, checkpoint, postprocessing)


def _rows(baseline: DetailedMetrics, experiment: DetailedMetrics) -> list[dict[str, object]]:
    def with_overall(metrics: DetailedMetrics) -> tuple[ClassAP, ...]:
        return (ClassAP(
            0, "overall", metrics.overall.images, metrics.objects,
            metrics.overall.map_50, metrics.map_75, metrics.overall.map_50_95,
        ), *metrics.per_class)

    rows = []
    for left, right in zip(with_overall(baseline), with_overall(experiment), strict=True):
        if (left.class_id, left.images, left.objects) != (right.class_id, right.images, right.objects):
            raise ValueError("The two evaluations have different validation support")
        row: dict[str, object] = {"class": left.class_name, "images": left.images, "objects": left.objects}
        for name in AP_NAMES:
            a, b = getattr(left, name), getattr(right, name)
            row.update({f"one_stage_{name}": a, f"two_stages_{name}": b,
                        f"delta_{name}": b - a if a is not None and b is not None else None})
        rows.append(row)
    return rows


def resource_summary(run: TrainingRun) -> dict[str, float | int | None]:
    """Summarize full recorded epoch wall times and peak PyTorch memory."""
    durations = [row.duration_seconds for row in run.history]
    allocated = [row.peak_gpu_allocated_mib for row in run.history if row.peak_gpu_allocated_mib is not None]
    reserved = [row.peak_gpu_reserved_mib for row in run.history if row.peak_gpu_reserved_mib is not None]
    return {
        "epochs": len(run.history),
        "median_epoch_seconds": median(durations),
        "total_epoch_seconds": sum(durations),
        "longest_epoch_seconds": max(durations),
        "peak_gpu_allocated_mib": max(allocated, default=None),
        "peak_gpu_reserved_mib": max(reserved, default=None),
    }


def _plot_ap(output: Path, ap_rows: list[dict[str, object]], dry_run: bool) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    supported = [row for row in ap_rows if row["objects"]]
    figure = Figure(figsize=(10.8, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    title = "Bounded validation check" if dry_run else "Validation AP by trainable MobileNet stages"
    figure.suptitle(f"{title} ({ap_rows[0]['images']} images)", fontweight="bold")
    axes = figure.subplots(1, 2, sharey=True)
    for axis, key, label in zip(axes, ("ap_75", "ap_50_95"), ("AP@0.75", "AP@0.50:0.95"), strict=True):
        for prefix, offset, color, title in (
            ("one_stage", -0.18, "#3775be", "One stage"), ("two_stages", 0.18, "#c46b14", "Two stages"),
        ):
            values = [cast(float, row[f"{prefix}_{key}"]) for row in supported]
            bars = axis.barh(
                [index + offset for index in range(len(values))], values, height=0.32, color=color, label=title,
            )
            axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        axis.set(xlim=(0, 1.12), xticks=(0, 0.25, 0.5, 0.75, 1), xlabel=label, yticks=range(len(supported)),
                 yticklabels=[str(row["class"]) for row in supported])
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.24)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    figure.savefig(output, dpi=150)


def run_comparison(
    baseline_dir: Path, experiment_dir: Path, dataset_dir: Path, manifest: Path, output: Path, device: torch.device
) -> list[dict[str, object]]:
    """Compare the two selected checkpoints and summarize their recorded training costs."""
    if output.resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError("Comparison output must be outside the raw dataset directory")
    if output.exists():
        raise ValueError(f"Comparison output already exists: {output}")
    baseline = read_training_run(baseline_dir, expected_stages=1)
    experiment = read_training_run(experiment_dir, expected_stages=2)
    validate_controls(baseline, experiment)
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    if manifest_hash != baseline.metadata["manifest_sha256"]:
        raise ValueError("The current manifest differs from the one used for both runs")
    training = NEUDETDetectionDataset(dataset_dir, manifest, split="train")
    validation = NEUDETDetectionDataset(dataset_dir, manifest, split="validation")
    for run in (baseline, experiment):
        validate_workload(run, len(training), len(validation))

    left = evaluate_run(baseline, validation, manifest_hash, device)
    right = evaluate_run(experiment, validation, manifest_hash, device)
    if left.postprocessing != right.postprocessing:
        raise ValueError("Checkpoint postprocessing settings differ")
    rows = _rows(left.metrics, right.metrics)
    baseline_resources = resource_summary(baseline)
    experiment_resources = resource_summary(experiment)
    dry_run = baseline.batch_limit is not None
    summary = {
        "scope": "bounded_dry_run" if dry_run else "full_validation",
        "manifest_sha256": manifest_hash,
        "train_images_in_manifest": len(training),
        "validation_images_evaluated": left.metrics.overall.images,
        "comparison_device": str(device),
        "settings": {key: baseline.settings[key] for key in SETTINGS},
        "controls": {key: baseline.metadata[key] for key in CONTROLS},
        "postprocessing": left.postprocessing,
        "one_stage": {"checkpoint": left.checkpoint, "resources": baseline_resources},
        "two_stages": {"checkpoint": right.checkpoint, "resources": experiment_resources},
        "ap": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "resources.csv").open("w", encoding="utf-8", newline="") as file:
        writer_rows = csv.writer(file)
        writer_rows.writerow(("metric", "one_stage", "two_stages", "delta"))
        for metric, a in baseline_resources.items():
            b = experiment_resources[metric]
            writer_rows.writerow((metric, a, b, b - a if a is not None and b is not None else None))
    _plot_ap(output / "comparison.png", rows, dry_run)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--baseline-run", required=True, type=Path, help="Completed one-stage run directory")
    parser.add_argument("--experiment-run", required=True, type=Path, help="Completed two-stage run directory")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="Dataset root")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"), help="Split manifest")
    parser.add_argument("--output-dir", type=Path, help="New comparison directory under artifacts/experiments by default")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Comparison inference device")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = Path("artifacts/experiments") / f"backbone-comparison-{timestamp}"
    try:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        rows = run_comparison(args.baseline_run, args.experiment_run, args.dataset_dir,
                              args.manifest, args.output_dir, torch.device(args.device))
    except (OSError, RuntimeError, ValueError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight comparison failed: {error}", file=sys.stderr)
        return 1
    overall = rows[0]
    for name, label in zip(AP_NAMES, ("mAP@0.50", "mAP@0.75", "mAP@0.50:0.95"), strict=True):
        a, b, delta = (overall[f"{prefix}_{name}"] for prefix in ("one_stage", "two_stages", "delta"))
        print(f"{label} | one stage {a:.6f} | two stages {b:.6f} | delta {delta:+.6f}")
    print(f"Saved comparison reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

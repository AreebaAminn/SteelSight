"""Compare two-stage detector runs that differ only in input resolution."""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from hashlib import sha256
from itertools import islice
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
from statistics import median
from time import perf_counter

import torch

from steelsight.data.detection import NEUDETDetectionDataset
from steelsight.detection.compare_backbones import (
    TrainingRun,
    read_training_run,
    resource_summary,
    validate_controls,
    validate_workload,
)
from steelsight.detection.evaluate import comparison_rows, detector_postprocessing, load_checkpoint
from steelsight.detection.evaluation import CocoBoxEvaluator, DetailedMetrics
from steelsight.detection.model import DEFAULT_INPUT_RESOLUTION, checkpoint_input_resolution

WARMUP_PASSES = 5
BYTES_PER_MIB = 1024**2


def validate_resolution_pair(reference: TrainingRun, candidate: TrainingRun) -> dict[str, object]:
    """Require the same starting checkpoint and matched training budgets and settings."""
    validate_controls(reference, candidate, vary_resolution=True)
    reference_resolution = checkpoint_input_resolution(reference.metadata)
    candidate_resolution = checkpoint_input_resolution(candidate.metadata)
    if reference_resolution != DEFAULT_INPUT_RESOLUTION or candidate_resolution <= reference_resolution:
        raise ValueError("Expected a 320-pixel reference and a higher-resolution candidate")

    parent = None
    for run in (reference, candidate):
        resume = run.metadata.get("resume")
        if (
            not isinstance(resume, dict) or not resume.get("sha256")
            or resume.get("completed_epoch") != run.history[0].epoch - 1
        ):
            raise ValueError(f"{run.directory}: runs must resume from a recorded parent checkpoint")
        if parent is None:
            parent = resume
        elif any(parent.get(key) != resume.get(key) for key in ("sha256", "completed_epoch")):
            raise ValueError("Both arms must start from the same parent checkpoint")
        if (
            run.batch_size != 1 or run.settings.get("lr_scheduler") != "none"
            or run.settings.get("early_stopping_patience") != 0
        ):
            raise ValueError("Use batch size 1, a fixed learning rate, and disabled early stopping in both arms")
        if run.metadata.get("rng_restored") is not True:
            raise ValueError(f"{run.directory}: expected restored parent RNG state")
        for epoch in run.history:
            duration = epoch.training_duration_seconds
            if duration is None or not isfinite(duration) or not 0 < duration <= epoch.duration_seconds:
                raise ValueError(f"{run.directory}: expected a valid training duration for epoch {epoch.epoch}")
            if epoch.learning_rate != run.settings["learning_rate"] or epoch.next_learning_rate != epoch.learning_rate:
                raise ValueError(f"{run.directory}: learning rate changed during the run")
    for key in reference.settings.keys() | candidate.settings.keys():
        if key not in ("input_resolution", "output_dir") and reference.settings.get(key) != candidate.settings.get(key):
            raise ValueError(f"Runs differ in controlled settings: {key}")
    reference_git, candidate_git = reference.metadata.get("git"), candidate.metadata.get("git")
    if isinstance(reference_git, dict) and isinstance(candidate_git, dict):
        if reference_git.get("revision") != candidate_git.get("revision"):
            raise ValueError("Runs record different code revisions")
    assert parent is not None
    return parent


@torch.inference_mode()
def measure_resolution(
    run: TrainingRun, validation: NEUDETDetectionDataset, manifest_hash: str, device: torch.device,
) -> tuple[DetailedMetrics, dict[str, object]]:
    """Warm up, then measure batch-one latency and score the same validation predictions."""
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
    model, checkpoint = load_checkpoint(run.directory / "best.pt", manifest_hash, device)
    postprocessing = detector_postprocessing(model)
    warmup = validation[0][0].to(device)
    for _ in range(WARMUP_PASSES):
        model([warmup])
    del warmup
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    evaluator = CocoBoxEvaluator()
    latencies_ms = []
    for index in islice(range(len(validation)), run.batch_limit):
        image, target = validation[index]
        image_on_device = image.to(device)
        if cuda:
            torch.cuda.synchronize(device)
        started = perf_counter()
        prediction = model([image_on_device])[0]
        if cuda:
            torch.cuda.synchronize(device)
        latencies_ms.append(1000 * (perf_counter() - started))
        evaluator.add((image.shape[-1], image.shape[-2]), target, {key: value.cpu() for key, value in prediction.items()})
        del image_on_device, prediction
    allocated = torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB if cuda else None
    reserved = torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB if cuda else None
    metrics = evaluator.compute_details()
    if metrics.overall.images != run.history[0].validation_images:
        raise RuntimeError(f"{run.directory}: evaluation image count differs from training history")
    parameters = list(model.parameters())
    training_times = [row.training_duration_seconds for row in run.history if row.training_duration_seconds is not None]
    training_rates = [row.train_batches / row.training_duration_seconds for row in run.history
                      if row.training_duration_seconds is not None]
    resources = {
        **resource_summary(run),
        "median_training_seconds_per_epoch": median(training_times),
        "median_training_images_per_second": median(training_rates),
        "inference_images_timed": len(latencies_ms),
        "median_inference_ms": median(latencies_ms),
        "peak_inference_gpu_allocated_mib": allocated,
        "peak_inference_gpu_reserved_mib": reserved,
        "parameter_count": sum(parameter.numel() for parameter in parameters),
        "parameter_bytes": sum(parameter.numel() * parameter.element_size() for parameter in parameters),
        "checkpoint_bytes": (run.directory / "best.pt").stat().st_size,
    }
    return metrics, {"checkpoint": checkpoint, "postprocessing": postprocessing, "resources": resources}


def compare_resolutions(
    reference_dir: Path, candidate_dir: Path, dataset_dir: Path, manifest: Path, output: Path, device: torch.device,
) -> None:
    """Write overall and per-class AP and resource measurements for the paired experiment."""
    if output.exists() or output.resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError("Choose a new output directory outside the raw dataset")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    reference = read_training_run(reference_dir, expected_stages=2)
    candidate = read_training_run(candidate_dir, expected_stages=2)
    parent = validate_resolution_pair(reference, candidate)
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    if manifest_hash != reference.metadata["manifest_sha256"] or str(dataset_dir.resolve()) != reference.settings["dataset_dir"]:
        raise ValueError("Use the same dataset and manifest as the paired training runs")
    training = NEUDETDetectionDataset(dataset_dir, manifest, split="train")
    validation = NEUDETDetectionDataset(dataset_dir, manifest, split="validation")
    for run in (reference, candidate):
        validate_workload(run, len(training), len(validation))

    left, reference_report = measure_resolution(reference, validation, manifest_hash, device)
    right, candidate_report = measure_resolution(candidate, validation, manifest_hash, device)
    if reference_report["postprocessing"] != candidate_report["postprocessing"]:
        raise ValueError("Checkpoint postprocessing settings differ")
    rows = comparison_rows(left, right, prefixes=("reference", "candidate"))
    summary = {
        "scope": "bounded_dry_run" if reference.batch_limit is not None else "full_validation",
        "split": "validation",
        "manifest_sha256": manifest_hash,
        "train_images_in_manifest": len(training),
        "validation_images_evaluated": left.overall.images,
        "parent": parent,
        "epochs": [row.epoch for row in reference.history],
        "settings": {key: value for key, value in reference.settings.items() if key not in ("input_resolution", "output_dir")},
        "training_device": reference.metadata["device"],
        "inference_device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "inference_warmup_passes": WARMUP_PASSES,
        "reference": reference_report,
        "candidate": candidate_report,
        "ap": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Compared {left.overall.images} validation images ({summary['scope']}); reports saved to {output}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--candidate-run", required=True, type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    try:
        compare_resolutions(args.reference_run, args.candidate_run, args.dataset_dir, args.manifest,
                            args.output_dir, torch.device(args.device))
    except (OSError, RuntimeError, ValueError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight resolution comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

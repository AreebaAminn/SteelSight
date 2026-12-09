"""Evaluate an existing SteelSight checkpoint on the complete validation split."""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN

from steelsight.data.detection import CLASS_TO_ID, NEUDETDetectionDataset
from steelsight.detection.engine import collate_detection
from steelsight.detection.evaluation import ClassAP, CocoBoxEvaluator, DetailedMetrics, infer_detections
from steelsight.detection.model import (
    ARCHITECTURE,
    DEFAULT_INPUT_RESOLUTION,
    DEFAULT_MAX_INPUT_SIZE,
    build_detector,
    checkpoint_input_resolution,
    configure_input_resolution,
)
from steelsight.detection.review import (
    ID_TO_CLASS,
    MATCH_IOU,
    TIGHT_IOU,
    ImageReview,
    compare_image,
    save_comparison,
    select_examples,
)


@dataclass(frozen=True)
class EvaluationConfig:
    checkpoint: Path
    dataset_dir: Path
    manifest: Path
    output_dir: Path
    device: str = "cuda"
    batch_size: int = 1
    score_threshold: float = 0.5
    examples_per_kind: int = 3
    compare_to: Path | None = None


def load_checkpoint(
    checkpoint_path: Path, manifest_hash: str, device: torch.device
) -> tuple[FasterRCNN, dict[str, object]]:
    """Validate checkpoint provenance and restore its complete detector state."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a SteelSight checkpoint with format_version 1")
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected a checkpoint for {ARCHITECTURE}")
    if metadata.get("class_to_id") != {"background": 0, **CLASS_TO_ID}:
        raise ValueError("Checkpoint class IDs do not match the NEU-DET label mapping")
    if metadata.get("manifest_sha256") != manifest_hash:
        raise ValueError("The split manifest SHA-256 differs from the one recorded in the checkpoint")
    if metadata.get("evaluation_split") != "validation":
        raise ValueError("Expected a checkpoint selected on the validation split")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint is missing the model state")
    # Use the same inference kernel policy as the validation that selected this checkpoint.
    if metadata.get("determinism") == "warn_only":
        workspace_config = metadata.get("cublas_workspace_config")
        if isinstance(workspace_config, str):
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", workspace_config)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    input_resolution = checkpoint_input_resolution(metadata)
    model = build_detector(pretrained=False)
    if input_resolution != DEFAULT_INPUT_RESOLUTION:
        configure_input_resolution(model, input_resolution)
    model.load_state_dict(state)
    model.to(device).eval()
    settings = metadata.get("configuration")
    return model, {
        "path": str(checkpoint_path),
        "sha256": sha256(checkpoint_path.read_bytes()).hexdigest(),
        "epoch": checkpoint.get("epoch"),
        "architecture": metadata["architecture"],
        "input_resolution": input_resolution,
        "max_input_size": max(DEFAULT_MAX_INPUT_SIZE, input_resolution),
        "recorded_epoch_metrics": checkpoint.get("epoch_metrics"),
        "dry_run": settings.get("dry_run", False) if isinstance(settings, dict) else False,
    }


def _write_summary(
    output: Path, metrics: DetailedMetrics, metadata: dict[str, object]
) -> None:
    overall = {
        **asdict(metrics.overall), "map_75": metrics.map_75, "objects": metrics.objects,
    }
    per_class = [asdict(row) for row in metrics.per_class]
    summary = {**metadata, "overall": overall, "per_class": per_class}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["class_id", "class_name", "images", "objects", "ap_50", "ap_75", "ap_50_95"]
        )
        writer.writeheader()
        writer.writerow({
            "class_name": "overall", "images": metrics.overall.images, "objects": metrics.objects,
            "ap_50": metrics.overall.map_50, "ap_75": metrics.map_75, "ap_50_95": metrics.overall.map_50_95,
        })
        writer.writerows(per_class)


def comparison_rows(
    original: DetailedMetrics, extended: DetailedMetrics, *, prefixes: tuple[str, str] = ("original", "extended"),
) -> list[dict[str, object]]:
    """Build paired AP rows and require identical class and image support."""
    def classes(result: DetailedMetrics) -> tuple[ClassAP, ...]:
        return (ClassAP(
            0, "overall", result.overall.images, result.objects,
            result.overall.map_50, result.map_75, result.overall.map_50_95,
        ), *result.per_class)

    rows = []
    for before, after in zip(classes(original), classes(extended), strict=True):
        if (before.class_id, before.images, before.objects) != (after.class_id, after.images, after.objects):
            raise ValueError("The two evaluations have different validation support")
        row: dict[str, object] = {"class_name": before.class_name, "images": before.images, "objects": before.objects}
        for metric in ("ap_50", "ap_75", "ap_50_95"):
            previous, current = getattr(before, metric), getattr(after, metric)
            row[f"{prefixes[0]}_{metric}"] = previous
            row[f"{prefixes[1]}_{metric}"] = current
            row[f"delta_{metric}"] = current - previous if previous is not None and current is not None else None
        rows.append(row)
    return rows


def detector_postprocessing(model: FasterRCNN) -> dict[str, float | int]:
    """Read the detector's evaluation-time filtering settings."""
    return {
        "score_threshold": model.roi_heads.score_thresh,
        "nms_threshold": model.roi_heads.nms_thresh,
        "detections_per_image": model.roi_heads.detections_per_img,
    }


def run_evaluation(config: EvaluationConfig) -> DetailedMetrics:
    """Read every validation image, score predictions, and save the visual review."""
    if config.batch_size < 1 or config.examples_per_kind < 1 or not 0 <= config.score_threshold <= 1:
        raise ValueError("Batch size and examples per kind must be positive, and score threshold must be in [0, 1]")
    if config.output_dir.resolve().is_relative_to(config.dataset_dir.resolve()):
        raise ValueError("Evaluation outputs must be outside the raw dataset directory")
    if config.output_dir.exists():
        raise ValueError(f"Evaluation output already exists: {config.output_dir}. Choose a new --output-dir.")
    if config.device not in ("cuda", "cpu"):
        raise ValueError("Device must be cuda or cpu")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    manifest_hash = sha256(config.manifest.read_bytes()).hexdigest()
    dataset = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="validation")
    model, checkpoint = load_checkpoint(config.checkpoint, manifest_hash, device)
    if config.compare_to and checkpoint.get("dry_run"):
        raise ValueError("Full-training comparison requires checkpoints from complete epochs")
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_detection)

    print(f"Evaluating {len(dataset)} validation images on {device} (checkpoint epoch {checkpoint['epoch']})", flush=True)
    evaluator = CocoBoxEvaluator()
    reviews: list[ImageReview] = []
    images_and_names = zip(dataset.filenames, infer_detections(model, loader, device), strict=True)
    for filename, (image, target, prediction) in images_and_names:
        evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
        reviews.append(compare_image(filename, target, prediction, config.score_threshold))
    metrics = evaluator.compute_details()
    comparison: dict[str, object] = {}
    paired_rows: list[dict[str, object]] = []
    if config.compare_to:
        postprocessing = detector_postprocessing(model)
        del model
        original_model, original = load_checkpoint(config.compare_to, manifest_hash, device)
        if original.get("dry_run"):
            raise ValueError("Full-training comparison requires checkpoints from complete epochs")
        if detector_postprocessing(original_model) != postprocessing:
            raise ValueError("Checkpoint postprocessing settings differ")
        original_evaluator = CocoBoxEvaluator()
        for image, target, prediction in infer_detections(original_model, loader, device):
            original_evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
        paired_rows = comparison_rows(original_evaluator.compute_details(), metrics)
        comparison = {
            "original_checkpoint": original, "postprocessing": postprocessing,
            "batch_size": config.batch_size, "metrics": paired_rows,
        }

    output = config.output_dir
    plots = output / "visualizations"
    output.mkdir(parents=True, exist_ok=False)
    plots.mkdir()
    examples = []
    counts: Counter[str] = Counter()
    for example in select_examples(reviews, config.examples_per_kind):
        review = example.review
        counts[example.kind] += 1
        filename = f"{example.kind}-{counts[example.kind]:02d}-{Path(review.filename).stem}.png"
        save_comparison(config.dataset_dir / "IMAGES" / review.filename, plots / filename, example, config.score_threshold)
        examples.append({
            "kind": example.kind,
            "image": review.filename,
            "plot": f"visualizations/{filename}",
            "focus_class": ID_TO_CLASS[example.focus_class],
            "matches": [asdict(match) for match in review.matches],
            "missed_boxes": len(review.missed),
            "false_positives": len(review.false_positives),
        })

    metadata = {
        "checkpoint": checkpoint,
        "dataset_dir": str(config.dataset_dir),
        "manifest": str(config.manifest),
        "manifest_sha256": manifest_hash,
        "split": "validation",
        "coco": {"max_detections": 100, "area": "all"},
        "visual_review": {
            "score_threshold": config.score_threshold,
            "match_iou": MATCH_IOU,
            "tight_iou": TIGHT_IOU,
            "matches": sum(len(review.matches) for review in reviews),
            "missed_boxes": sum(len(review.missed) for review in reviews),
            "false_positives": sum(len(review.false_positives) for review in reviews),
            "examples": examples,
        },
    }
    if paired_rows:
        metadata["comparison"] = comparison
        with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(paired_rows[0]))
            writer.writeheader()
            writer.writerows(paired_rows)
    _write_summary(output, metrics, metadata)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate a checkpoint and print the overall and per-class metrics."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Existing best.pt file")
    parser.add_argument("--compare-to", type=Path, help="Original checkpoint to score on the same validation images")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="Dataset root")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"),
        help="Existing split manifest",
    )
    parser.add_argument("--output-dir", type=Path, help="New output directory under artifacts/evaluations by default")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Inference device")
    parser.add_argument("--batch-size", type=int, default=1, help="Images per inference batch")
    parser.add_argument("--score-threshold", type=float, default=0.5, help="Minimum confidence for the visual review")
    parser.add_argument("--examples-per-kind", type=int, default=3, help="Maximum images per visual example kind")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = Path("artifacts/evaluations") / f"neudet-validation-{timestamp}"
    try:
        metrics = run_evaluation(EvaluationConfig(**vars(args)))
    except (OSError, RuntimeError, ValueError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight evaluation failed: {error}", file=sys.stderr)
        return 1

    print(f"{'Class':<18} {'Images':>6} {'Objects':>7} {'AP@.50':>9} {'AP@.75':>9} {'AP@.50:.95':>11}")
    for row in metrics.per_class:
        columns = [f"{value:.6f}" if value is not None else "n/a" for value in (row.ap_50, row.ap_75, row.ap_50_95)]
        print(f"{row.class_name:<18} {row.images:>6} {row.objects:>7} {columns[0]:>9} {columns[1]:>9} {columns[2]:>11}")
    overall = metrics.overall
    print(f"{'Overall':<18} {overall.images:>6} {metrics.objects:>7} {overall.map_50:>9.6f}"
          f" {metrics.map_75:>9.6f} {overall.map_50_95:>11.6f}")
    print(f"Saved summary.json, summary.csv, and visualizations to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

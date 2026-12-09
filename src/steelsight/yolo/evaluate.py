"""Evaluate YOLO26n and optional Faster R-CNN checkpoints with the same COCO scorer."""

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from pickle import UnpicklingError
from statistics import median
from time import perf_counter
from typing import Any

import torch
from torch import Tensor

from steelsight.data.detection import DetectionTarget, NEUDETDetectionDataset
from steelsight.detection.evaluate import _write_summary, comparison_rows, detector_postprocessing, load_checkpoint
from steelsight.detection.evaluation import CocoBoxEvaluator, DetailedMetrics
from steelsight.yolo.data import CLASS_NAMES, DATASET, MANIFEST, MANIFEST_SHA256, fixed_membership, smoke_filenames
from steelsight.yolo.runtime import device_info, load_yolo

CONFIDENCE = 0.05
MAX_DETECTIONS = 100
NMS_IOU = 0.5
WARMUP_PASSES = 5


def prediction_to_coco(
    boxes: Tensor, classes: Tensor, confidence: Tensor, *, width: int, height: int,
) -> DetectionTarget:
    """Keep original-pixel XYXY boxes and map YOLO IDs 0–5 back to the shared IDs 1–6."""
    boxes, classes, confidence = (value.detach().cpu() for value in (boxes, classes, confidence))
    if classes.ndim != 1 or boxes.shape != (len(classes), 4) or confidence.shape != classes.shape:
        raise ValueError("Unexpected YOLO box, class, or confidence shape")
    if not all(torch.isfinite(value).all().item() for value in (boxes, classes, confidence)):
        raise ValueError("YOLO predictions contain nonfinite values")
    ids = classes.to(torch.int64)
    if not ((classes == ids) & (0 <= ids) & (ids < len(CLASS_NAMES))).all().item():
        raise ValueError("YOLO predictions must have integral class IDs from 0 to 5")
    limits = boxes.new_tensor([width, height, width, height])
    if not ((0 <= boxes) & (boxes <= limits)).all().item() or not (boxes[:, :2] <= boxes[:, 2:]).all().item():
        raise ValueError("YOLO predictions must use original-image XYXY coordinates within image bounds")
    if not ((0 <= confidence) & (confidence <= 1)).all().item():
        raise ValueError("YOLO confidence must be between 0 and 1")
    return {"boxes": boxes, "labels": ids + 1, "scores": confidence}


@torch.inference_mode()
def score_validation(
    predict: Callable[[Tensor], DetectionTarget], dataset: NEUDETDetectionDataset,
    indices: Sequence[int], device: torch.device,
) -> tuple[DetailedMetrics, dict[str, object]]:
    """Score both frameworks on the same records and time decoded-image-to-CPU-detections latency."""
    cuda = device.type == "cuda"
    first_image = dataset[indices[0]][0]
    for _ in range(WARMUP_PASSES):
        predict(first_image)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    evaluator = CocoBoxEvaluator()
    counts: Counter[int] = Counter()
    latencies = []
    for index in indices:
        image, target = dataset[index]
        started = perf_counter()
        prediction = predict(image)
        if cuda:
            torch.cuda.synchronize(device)
        latencies.append((perf_counter() - started) * 1000)
        evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
        counts.update(prediction["labels"].tolist())
    return evaluator.compute_details(), {
        "median_latency_ms": median(latencies), "timed_images": len(latencies), "warmup_passes": WARMUP_PASSES,
        "detections_scored": len(evaluator.predictions),
        "detections_by_class": {name: counts[class_id] for class_id, name in enumerate(CLASS_NAMES, 1)},
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if cuda else None,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2 if cuda else None,
    }


def evaluate_yolo(
    checkpoint: Path, size: int, dataset: NEUDETDetectionDataset, indices: Sequence[int], device: torch.device,
    *, confidence: float = CONFIDENCE,
) -> tuple[DetailedMetrics, dict[str, object]]:
    """Use Ultralytics' original-size prediction boxes with the common COCO evaluator."""
    if not 0 <= confidence <= 1:
        raise ValueError("YOLO confidence must be between 0 and 1")
    import cv2

    model = load_yolo(checkpoint)
    if model.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("YOLO checkpoint class IDs do not match the NEU-DET order")

    def predict(image: Tensor) -> DetectionTarget:
        rgb = image.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = image.shape[-2:]
        result, = model.predict(
            bgr, device=0 if device.type == "cuda" else "cpu", imgsz=size, batch=1, rect=False, quantize=32,
            conf=confidence, iou=NMS_IOU, max_det=MAX_DETECTIONS, save=False, verbose=False,
        )
        if result.orig_shape != (height, width) or result.boxes is None:
            raise ValueError("YOLO result has no boxes or its source image dimensions differ")
        return prediction_to_coco(result.boxes.xyxy, result.boxes.cls, result.boxes.conf, width=width, height=height)

    metrics, resources = score_validation(predict, dataset, indices, device)
    return metrics, {
        "resources": resources, "input_resolution": size, "score_threshold": confidence,
        "max_detections": MAX_DETECTIONS, "nms_iou_if_used": NMS_IOU,
        "end_to_end": bool(model.predictor.model.end2end),
    }


def evaluate_faster_rcnn(
    checkpoint: Path, dataset: NEUDETDetectionDataset, indices: Sequence[int], device: torch.device,
) -> tuple[DetailedMetrics, dict[str, object]]:
    """Re-evaluate a fixed Faster R-CNN checkpoint using the exact same image indices and timing scope."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model, provenance = load_checkpoint(checkpoint, MANIFEST_SHA256, device)
    if provenance["dry_run"]:
        raise ValueError("Select a Faster R-CNN checkpoint from a completed training run")

    def predict(image: Tensor) -> DetectionTarget:
        result, = model([image.to(device)])
        return {name: value.cpu() for name, value in result.items()}

    metrics, resources = score_validation(predict, dataset, indices, device)
    return metrics, {
        "checkpoint": provenance, "postprocessing": detector_postprocessing(model), "resources": resources,
        "checkpoint_bytes": checkpoint.stat().st_size, "parameters": sum(p.numel() for p in model.parameters()),
        "overall": {**asdict(metrics.overall), "map_75": metrics.map_75, "objects": metrics.objects},
    }


def _read_yolo_run(run: Path, dataset_dir: Path, expected_scope: str) -> tuple[Path, dict[str, Any]]:
    training = json.loads((run / "training.json").read_text(encoding="utf-8"))
    if training.get("manifest_sha256") != MANIFEST_SHA256 or training.get("class_names") != list(CLASS_NAMES):
        raise ValueError("YOLO training metadata differs from the fixed NEU-DET split or class order")
    if training.get("scope") != expected_scope:
        raise ValueError(f"Expected YOLO training scope {expected_scope} for {run}")
    if training.get("dataset_dir") != str(dataset_dir.resolve()):
        raise ValueError("Use the same raw dataset path recorded by this YOLO training run")
    checkpoint = run / "ultralytics" / "weights" / "best.pt"
    with checkpoint.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != training["checkpoint"]["sha256"]:
        raise ValueError("YOLO best.pt SHA-256 differs from the saved training metadata")
    return checkpoint, training


def run_evaluation(
    run: Path, dataset_dir: Path, manifest: Path, output: Path, device: torch.device,
    comparisons: Sequence[Path], *, smoke: bool, confidence: float = CONFIDENCE, compare_yolo_run: Path | None = None,
) -> DetailedMetrics:
    """Score on validation and optionally compare checkpoints using the same image indices."""
    if output.exists() or output.resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError("Choose a new report directory outside the raw dataset")
    environment = device_info(device)
    membership = fixed_membership(manifest)
    checkpoint, training = _read_yolo_run(run, dataset_dir, "bounded_smoke" if smoke else "full_training")
    yolo_reference = _read_yolo_run(compare_yolo_run, dataset_dir, "full_training") if compare_yolo_run else None

    validation = NEUDETDetectionDataset(dataset_dir, manifest, split="validation")
    names = smoke_filenames(membership["validation"]) if smoke else membership["validation"]
    by_name = {name: index for index, name in enumerate(validation.filenames)}
    indices = [by_name[name] for name in names]
    metrics, yolo = evaluate_yolo(
        checkpoint, training["training_settings"]["imgsz"], validation, indices, device, confidence=confidence,
    )
    tables = {}
    yolo_comparison = {}
    if yolo_reference is not None:
        reference_checkpoint, reference_training = yolo_reference
        if device.type == "cuda":
            torch.cuda.empty_cache()
        reference_metrics, reference_model = evaluate_yolo(
            reference_checkpoint, reference_training["training_settings"]["imgsz"], validation, indices, device,
            confidence=confidence,
        )
        rows = comparison_rows(reference_metrics, metrics, prefixes=("reference_yolo26n", "yolo26n"))
        filename = "comparison-yolo.csv"
        tables[filename] = rows
        yolo_comparison["yolo26n_comparison"] = {
            "checkpoint_path": str(reference_checkpoint.resolve()),
            "training": reference_training, "model": reference_model, "csv": filename, "rows": rows,
        }

    reports = []
    for index, reference in enumerate(comparisons, start=1):
        compared_metrics, report = evaluate_faster_rcnn(reference, validation, indices, device)
        rows = comparison_rows(compared_metrics, metrics, prefixes=("faster_rcnn", "yolo26n"))
        filename = f"comparison-{index:02}.csv"
        reports.append({**report, "rows": rows, "csv": filename})
        tables[filename] = rows

    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in tables.items():
        with (output / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _write_summary(output, metrics, {
        "scope": "bounded_smoke" if smoke else "full_validation", "split": "validation", "evaluator": "pycocotools COCO bbox",
        "manifest_sha256": MANIFEST_SHA256, "validation_filenames": names, "training": training,
        "latency_scope": "decoded RGB tensor to CPU detections, including preprocessing, transfers and postprocessing",
        "environment": environment, "yolo26n": yolo, "faster_rcnn_comparisons": reports, **yolo_comparison,
    })
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path, action="append", default=[], help="Existing Faster R-CNN checkpoint (repeatable)")
    parser.add_argument("--compare-yolo-run", type=Path, help="Re-score a full YOLO run with the same confidence cutoff and images")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE, help=f"YOLO prediction score cutoff (default: {CONFIDENCE})")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    try:
        metrics = run_evaluation(
            args.run, args.dataset_dir, args.manifest, args.output_dir, torch.device(args.device), args.compare_to,
            smoke=args.smoke, confidence=args.confidence, compare_yolo_run=args.compare_yolo_run,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight YOLO evaluation failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved common COCO report for {metrics.overall.images} validation images to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the frozen release candidate on the held-out split only when authorized."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from pickle import UnpicklingError
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]

from steelsight.data.heldout import NEUDETHeldOutDataset
from steelsight.detection.crazing_postprocess import match_counts, operating_rows
from steelsight.detection.evaluate import _write_summary, load_checkpoint
from steelsight.detection.evaluation import (
    CocoBoxEvaluator,
    DetailedMetrics,
    infer_detections,
)
from steelsight.detection.frozen_release import (
    SPEC_PATH,
    git_provenance,
    load_frozen_specification,
    verify_artifacts,
    verify_detector,
    verify_environment,
)
from steelsight.detection.operating_points import ThresholdSweep
from steelsight.detection.review import (
    ID_TO_CLASS,
    ImageReview,
    compare_image,
    save_comparison,
    select_examples,
)

WARMUP_PASSES = 5
BYTES_PER_MIB = 1024**2


@dataclass(frozen=True)
class FinalResults:
    metrics: DetailedMetrics
    confidence: float
    operating_points: list[dict[str, object]]
    crazing_shapes: list[dict[str, object]]
    class_confusions: list[dict[str, object]]
    resources: dict[str, object]
    reviews: list[ImageReview]


def score_dataset(
    model: FasterRCNN, dataset: NEUDETHeldOutDataset, device: torch.device, *,
    confidence: float, native_score_floor: float, native_nms: float, detection_cap: int,
) -> FinalResults:
    """Evaluate one ordered pass, using only the frozen operating threshold."""
    cuda = device.type == "cuda"
    model.eval()
    # Warm up using synthetic pixels instead of reusing held-out images.
    warmup_image = torch.zeros((3, 200, 200), dtype=torch.float32)
    warmup_target = {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.long)}
    for _ in range(WARMUP_PASSES):
        list(infer_detections(model, [([warmup_image], [warmup_target])], device))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    evaluator = CocoBoxEvaluator()
    sweep = ThresholdSweep((confidence,))
    shapes: dict[tuple[float, float, float, str], Counter[str]] = defaultdict(Counter)
    reviews: list[ImageReview] = []
    latencies = []
    for index, filename in enumerate(dataset.filenames):
        image, target = dataset[index]
        if image.dtype != torch.float32 or image.ndim != 3 or image.shape[0] != 3 or not ((image >= 0) & (image <= 1)).all().item():
            raise ValueError("Expected RGB float32 CHW input in [0, 1]")
        if cuda:
            torch.cuda.synchronize(device)
        started = perf_counter()
        (_, _, prediction), = infer_detections(model, [([image], [target])], device)
        if cuda:
            torch.cuda.synchronize(device)
        latencies.append(1000 * (perf_counter() - started))

        scores = prediction["scores"]
        if len(scores) > detection_cap or not ((scores > native_score_floor) & (scores <= 1)).all().item():
            raise ValueError("Detector returned predictions outside its frozen score floor or cap")
        if not set(prediction["labels"].tolist()) <= ID_TO_CLASS.keys():
            raise ValueError("Detector returned an invalid foreground class ID")
        # COCO receives every native prediction, including scores below 0.30.
        evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
        sweep.add(target, prediction)
        review = compare_image(filename, target, prediction, confidence)
        reviews.append(review)
        for (iou, shape), counts in match_counts(target, review.predictions).items():
            shapes[native_nms, confidence, iou, shape].update(counts)

    if not len(reviews) == len(dataset) == sweep.images:
        raise RuntimeError("Final evaluation did not cover the entire held-out split")
    resources: dict[str, object] = {
        "device": torch.cuda.get_device_name(device) if cuda else "cpu",
        "cuda_runtime": torch.version.cuda if cuda else None,
        "device_total_memory_mib": torch.cuda.get_device_properties(device).total_memory / BYTES_PER_MIB if cuda else None,
        "scope": "decoded RGB CPU tensor to CPU detections; includes preprocessing, transfers and native postprocessing",
        "excluded_from_timing": "image and annotation I/O, warmup, metric computation and gallery rendering",
        "batch_size": 1, "warmup_passes": WARMUP_PASSES, "warmup_input": "synthetic zero RGB 200 x 200 pixels",
        "cuda_synchronized": cuda, "timed_images": len(latencies),
        "median_latency_ms": median(latencies), "mean_latency_ms": mean(latencies),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB if cuda else None,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB if cuda else None,
    }
    metrics = evaluator.compute_details()
    if metrics.overall.images != len(dataset):
        raise RuntimeError("COCO evaluator did not receive every held-out image")
    points = [asdict(row) for row in sweep.rows()]
    # Retain only the frozen-cutoff diagnostics in the final report.
    for point in points:
        del point["fn_recoverable_at_floor"], point["fn_unmatched_at_floor"]
    confusions = [
        {"confidence": cutoff, "iou": iou, "ground_truth_class": ID_TO_CLASS[actual],
         "predicted_class": ID_TO_CLASS[predicted], "count": count}
        for (cutoff, iou, actual, predicted), count in sorted(sweep.confusions.items())
    ]
    return FinalResults(metrics, confidence, points, operating_rows(shapes), confusions, resources, reviews)


def save_report(output: Path, results: FinalResults, metadata: dict[str, object], dataset_dir: Path) -> None:
    """Serialize AP, fixed-cutoff metrics, provenance, and local review images."""
    if any((output / filename).exists() for filename in ("summary.json", "summary.csv")):
        raise FileExistsError("Final report already exists")
    for filename, rows, fields in (
        ("operating-points.csv", results.operating_points, list(results.operating_points[0])),
        ("crazing-shapes.csv", results.crazing_shapes, list(results.crazing_shapes[0])),
        ("class-confusions.csv", results.class_confusions,
         ["confidence", "iou", "ground_truth_class", "predicted_class", "count"]),
    ):
        with (output / filename).open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    visualizations = output / "visualizations"
    visualizations.mkdir()
    confidence = results.confidence
    examples = []
    for index, example in enumerate(select_examples(results.reviews, per_kind=2), 1):
        filename = f"{example.kind}-{index:02d}-{Path(example.review.filename).stem}.png"
        save_comparison(dataset_dir / "IMAGES" / example.review.filename, visualizations / filename, example, confidence)
        examples.append({"kind": example.kind, "image": example.review.filename, "plot": f"visualizations/{filename}"})
    _write_summary(output, results.metrics, {
        **metadata, "operating_points": results.operating_points, "crazing_shapes": results.crazing_shapes,
        "class_confusions": results.class_confusions, "resources": results.resources,
        "visual_review": {"score_threshold": confidence, "examples": examples},
    })


def run_final_evaluation(output: Path, *, run_final_test: bool = False, root: Path = Path(".")) -> None:
    """Gate held-out data access on explicit authorization and frozen provenance."""
    if run_final_test is not True:
        raise ValueError("Final test evaluation requires --run-final-test")
    root = root.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output}. Choose a fresh --output-dir.")
    output = output.resolve()
    if not output.is_relative_to(root / "artifacts"):
        raise ValueError("Final test reports must be stored under the local artifacts directory")
    spec, spec_hash = load_frozen_specification(root / SPEC_PATH)
    checkpoint, manifest = verify_artifacts(spec, root)
    environment = verify_environment(spec)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen evaluation and GPU resource measurements")
    device = torch.device("cuda:0")
    model, provenance = load_checkpoint(checkpoint, spec["dataset"]["manifest_sha256"], device)
    verify_detector(model, provenance, spec)
    revision = git_provenance(root, spec)

    # Reserve the report directory before opening held-out data. A failed run
    # leaves an incomplete marker in that directory rather than overwriting it.
    output.mkdir(parents=True, exist_ok=False)
    status = output / "run-status.json"
    status.write_text(json.dumps({"status": "incomplete", "split": "test", "specification_sha256": spec_hash}) + "\n", encoding="utf-8")
    dataset_dir = root / spec["dataset"]["root"]
    dataset = NEUDETHeldOutDataset(dataset_dir, manifest, run_final_test=run_final_test)
    if len(dataset) != spec["dataset"]["split_counts"]["test"]:
        raise ValueError("Held-out image count differs from the frozen manifest specification")
    inference = spec["inference"]
    results = score_dataset(
        model, dataset, device, confidence=inference["application_confidence"], native_score_floor=inference["native_score_floor"],
        native_nms=inference["native_nms_iou"], detection_cap=inference["detections_per_image"],
    )
    metadata: dict[str, object] = {
        "split": "test", "specification": str(SPEC_PATH), "specification_sha256": spec_hash,
        "checkpoint": provenance, "dataset": spec["dataset"], "class_to_id": spec["class_to_id"],
        "inference": inference, "evaluation": spec["evaluation"], "environment": environment, "git": revision,
    }
    save_report(output, results, metadata, dataset_dir)
    status.write_text(json.dumps({"status": "completed", "split": "test", "specification_sha256": spec_hash}) + "\n", encoding="utf-8")
    print(f"Saved final held-out evaluation to {output}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-final-test", action="store_true", help="Explicitly authorize the independent test evaluation")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh local report directory under artifacts/")
    args = parser.parse_args(argv)
    try:
        run_final_evaluation(args.output_dir, run_final_test=args.run_final_test)
    except (OSError, ValueError, RuntimeError, ImportError, UnpicklingError, EOFError) as error:
        print(f"Final evaluation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

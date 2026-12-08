"""Sweep confidence cutoffs on the existing SteelSight validation split."""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from pickle import UnpicklingError

import torch
import torchvision
from torch.utils.data import DataLoader

from steelsight.data.detection import NEUDETDetectionDataset
from steelsight.detection.engine import collate_detection
from steelsight.detection.evaluate import load_checkpoint
from steelsight.detection.evaluation import infer_detections
from steelsight.detection.operating_points import (
    BACKGROUND_IOU,
    CONFIDENCES,
    IOUS,
    OperatingPoint,
    ThresholdSweep,
    best_operating_point,
)
from steelsight.detection.review import ID_TO_CLASS, MATCH_IOU

REFERENCE_CONFIDENCE = 0.50


@dataclass(frozen=True)
class SweepConfig:
    checkpoint: Path
    dataset_dir: Path
    manifest: Path
    output_dir: Path
    device: str = "cuda"
    batch_size: int = 1


def _save_report(output: Path, sweep: ThresholdSweep, metadata: dict[str, object]) -> OperatingPoint:
    from steelsight.detection.threshold_plots import plot_sweep

    rows = sweep.rows()
    best = best_operating_point([row for row in rows if row.iou == MATCH_IOU and row.class_name == "overall"])
    class_best = {
        name: best_operating_point([row for row in rows if row.iou == MATCH_IOU and row.class_name == name])
        for name in ID_TO_CLASS.values()
    }
    with (output / "sweep.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(OperatingPoint)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    with (output / "class-confusions.csv").open("w", encoding="utf-8", newline="") as file:
        confusions = csv.writer(file)
        confusions.writerow(("confidence", "iou", "ground_truth_class", "predicted_class", "count"))
        for (confidence, iou, actual, predicted), count in sorted(sweep.confusions.items()):
            confusions.writerow((confidence, iou, ID_TO_CLASS[actual], ID_TO_CLASS[predicted], count))

    report = {
        **metadata,
        "confidence_cutoffs": CONFIDENCES,
        "iou_cutoffs": IOUS,
        "nearby_ground_truth_iou": BACKGROUND_IOU,
        "selection_rule": "Maximum validation micro F1 at IoU 0.50, higher confidence breaks ties",
        "reference_confidence": REFERENCE_CONFIDENCE,
        "global_optimum": asdict(best),
        "exploratory_class_optima": {name: asdict(row) for name, row in class_best.items()},
        "operating_points": [asdict(row) for row in rows],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_sweep(output, rows, best)
    return best


def run_sweep(config: SweepConfig) -> OperatingPoint:
    """Run validation inference once and save the threshold and error analysis."""
    if config.batch_size < 1 or config.device not in {"cpu", "cuda"}:
        raise ValueError("Use a positive batch size and device cpu or cuda")
    if config.output_dir.resolve().is_relative_to(config.dataset_dir.resolve()):
        raise ValueError("Analysis output must be outside the raw dataset directory")
    if config.output_dir.exists():
        raise ValueError(f"Analysis output already exists: {config.output_dir}. Choose a new --output-dir.")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    manifest_hash = sha256(config.manifest.read_bytes()).hexdigest()
    dataset = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="validation")
    model, checkpoint = load_checkpoint(config.checkpoint, manifest_hash, device)
    if model.roi_heads.score_thresh > CONFIDENCES[0]:
        raise ValueError("The model's existing score floor is above the lowest requested cutoff")
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_detection)
    print(f"Reading {len(dataset)} validation images on {device} with checkpoint epoch {checkpoint['epoch']}", flush=True)

    sweep = ThresholdSweep()
    for _, target, prediction in infer_detections(model, loader, device):
        sweep.add(target, prediction)
    if sweep.images != len(dataset):
        raise RuntimeError("Inference did not cover the entire validation list")
    config.output_dir.mkdir(parents=True, exist_ok=False)
    return _save_report(config.output_dir, sweep, {
        "checkpoint": checkpoint,
        "dataset_dir": str(config.dataset_dir),
        "manifest": str(config.manifest),
        "manifest_sha256": manifest_hash,
        "split": "validation",
        "images": sweep.images,
        "class_to_id": {name: label for label, name in ID_TO_CLASS.items()},
        "inference": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "matplotlib": version("matplotlib"),
            "batch_size": config.batch_size,
            "score_floor": model.roi_heads.score_thresh,
            "nms_iou": model.roi_heads.nms_thresh,
            "max_detections_per_image": model.roi_heads.detections_per_img,
        },
    })


def main(argv: Sequence[str] | None = None) -> int:
    """Run the confidence sweep and print the best global operating point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Existing best.pt file")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="Dataset root")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"),
                        help="Existing split manifest")
    parser.add_argument("--output-dir", type=Path, help="New directory under artifacts/evaluations by default")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Inference device")
    parser.add_argument("--batch-size", type=int, default=1, help="Images per inference batch")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = Path("artifacts/evaluations") / f"neudet-sweep-{timestamp}"
    try:
        best = run_sweep(SweepConfig(**vars(args)))
    except (OSError, RuntimeError, ValueError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight threshold analysis failed: {error}", file=sys.stderr)
        return 1
    print(f"Best validation cutoff {best.confidence:.2f} at IoU {best.iou:.2f} | "
          f"precision {best.precision:.4f} | recall {best.recall:.4f} | F1 {best.f1:.4f} | "
          f"TP {best.tp} FP {best.fp} FN {best.fn}")
    print(f"Saved threshold, localization, and error reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

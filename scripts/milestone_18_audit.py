"""Reproduce the Milestone 18 audit on the frozen validation split."""

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

import torch
import torchvision  # type: ignore[import-untyped]
from torch.utils.data import DataLoader
from torchvision.ops import box_iou  # type: ignore[import-untyped]

from steelsight.data.detection import CLASS_TO_ID, NEUDETDetectionDataset
from steelsight.detection.crazing_postprocess import wide_mask
from steelsight.detection.engine import collate_detection
from steelsight.detection.evaluate import detector_postprocessing, load_checkpoint
from steelsight.detection.evaluation import CocoBoxEvaluator, infer_detections
from steelsight.detection.matched_recall import CrazingSweep
from steelsight.detection.operating_points import (
    ThresholdSweep,
    best_operating_point,
    classify_false_positive,
)
from steelsight.detection.review import (
    ImageReview,
    ReviewExample,
    compare_image,
    save_comparison,
)


def run_audit(output: Path) -> None:
    """Verify the selected checkpoint and write the original validation reports."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output}. Choose a fresh --output-dir.")

    checkpoint = Path("artifacts/experiments/neudet-crazing-roi-classification-weight/weight-1/best.pt")
    manifest = Path("data/processed/NEU-DET/splits/seed-42.json")
    dataset_path = Path("data/raw/NEU-DET")
    with manifest.open("rb") as file:
        manifest_hash = file_digest(file, "sha256").hexdigest()
    if manifest_hash != "27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4":
        raise ValueError("Manifest hash does not match the frozen seed-42 split")
    dataset = NEUDETDetectionDataset(dataset_path, manifest, split="validation")
    if len(dataset) != 270:
        raise ValueError("Expected 270 validation images")
    device = torch.device("cuda:0")
    model, provenance = load_checkpoint(checkpoint, manifest_hash, device)
    if provenance["sha256"] != "bfd835b62ef18cfd9b5ebd519f8abece28526bb71ca5804dbb1f76718fba2046":
        raise ValueError("Checkpoint hash does not match the Milestone 18 release candidate")
    if provenance["epoch"] != 33 or provenance["dry_run"]:
        raise ValueError("Expected the completed epoch-33 release candidate")
    native = detector_postprocessing(model)
    if native != {"score_threshold": 0.05, "nms_threshold": 0.5, "detections_per_image": 100}:
        raise ValueError("Detector postprocessing differs from the frozen configuration")
    config = {
        "min_size": list(model.transform.min_size), "max_size": model.transform.max_size,
        "image_mean": model.transform.image_mean, "image_std": model.transform.image_std,
        "size_divisible": model.transform.size_divisible, "rpn_nms_threshold": model.rpn.nms_thresh,
        "parameters": sum(p.numel() for p in model.parameters()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
    }
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_detection)
    evaluator = CocoBoxEvaluator()
    sweep = ThresholdSweep()
    shapes = CrazingSweep()
    crazing = CLASS_TO_ID["crazing"]
    gallery: defaultdict[str, list[tuple[float, str, str, ImageReview, dict[str, object]]]] = defaultdict(list)
    confidence = 0.30
    for name, (image, target, prediction) in zip(dataset.filenames, infer_detections(model, loader, device), strict=True):
        evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
        sweep.add(target, prediction)
        shapes.add(target, prediction)
        review = compare_image(name, target, prediction, confidence)
        target_labels = target["labels"].tolist()
        wide = wide_mask(target["boxes"]).tolist()
        missed = [i for i in review.missed if target_labels[i] == crazing and not wide[i]]
        if missed:
            gallery["missed-non-wide"].append((len(missed), name, "missed", review, {"missed_non_wide_target_indices": missed}))
        overlaps = box_iou(review.predictions["boxes"], target["boxes"]).tolist()
        for i in review.false_positives:
            if review.predictions["labels"][i].item() != crazing:
                continue
            error, actual = classify_false_positive(overlaps[i], crazing, target_labels, 0.50)
            score = review.predictions["scores"][i].item()
            gallery[error].append((score, name, "false-positive", review, {
                "prediction_index": i, "score": score, "error": error,
                "highest_iou": max(overlaps[i], default=0.0), "confused_class_id": actual,
            }))
        for match in review.matches:
            if target_labels[match.target] == crazing and match.iou < 0.75:
                score = review.predictions["scores"][match.prediction].item()
                gallery["loose-match"].append((score, name, "localization", review, {
                    "prediction_index": match.prediction, "target_index": match.target, "score": score, "iou": match.iou,
                }))

    metrics = evaluator.compute_details()
    if not sweep.images == shapes.images == metrics.overall.images == 270:
        raise RuntimeError("Audit did not cover all 270 validation images")
    if shapes.wide_gt != 58 or shapes.non_wide_gt != 42:
        raise RuntimeError("Crazing ground-truth shape counts differ from the frozen validation split")
    output.mkdir(parents=True, exist_ok=False)
    points = [asdict(point) for point in sweep.rows()]
    shape_rows = [asdict(point) for iou in (0.50, 0.75) for point in shapes.curve(iou)]

    def save_csv(name: str, rows: list[dict[str, object]]) -> None:
        with (output / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    save_csv("sweep.csv", points)
    save_csv("crazing-curve.csv", shape_rows)
    save_csv("per-class-ap.csv", [asdict(row) for row in metrics.per_class])
    save_csv("class-confusions.csv", [
        {"confidence": c, "iou": i, "ground_truth_class_id": a, "predicted_class_id": p, "count": n}
        for (c, i, a, p), n in sorted(sweep.confusions.items())
    ])
    (output / "gallery").mkdir()
    examples = []
    seen: set[str] = set()
    for error in ("missed-non-wide", "background", "class_confusion", "duplicate", "loose-match"):
        for rank, name, kind, review, detail in sorted(gallery[error], key=lambda row: (-row[0], row[1])):
            if name in seen:
                continue
            seen.add(name)
            destination = output / "gallery" / f"{error}-{Path(name).stem}.png"
            save_comparison(dataset_path / "IMAGES" / name, destination, ReviewExample(kind, crazing, rank, review), confidence)
            examples.append({"category": error, "image": name, "plot": destination.relative_to(output).as_posix(), **detail})
            break
    overall = {**asdict(metrics.overall), "map_75": metrics.map_75, "objects": metrics.objects}
    summary = {
        "checkpoint": provenance, "manifest_sha256": manifest_hash, "split": "validation", "native_postprocessing": native,
        "configuration": config, "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "device": torch.cuda.get_device_name(device), "overall": overall,
        "per_class": [asdict(row) for row in metrics.per_class],
        "anchor": [row for row in points if row["confidence"] == confidence],
        "crazing_shape_anchor": [row for row in shape_rows if row["confidence"] == confidence],
        "global_best_f1": asdict(best_operating_point([row for row in sweep.rows() if row.class_name == "overall" and row.iou == 0.50])),
        "gallery": examples,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("overall", "configuration", "crazing_shape_anchor", "global_best_f1", "gallery")}, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh directory for local validation reports")
    args = parser.parse_args(argv)
    try:
        run_audit(args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

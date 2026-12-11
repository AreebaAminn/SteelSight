"""Evaluate experimental crazing postprocessing on the fixed validation split."""

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError

import torch
import torchvision  # type: ignore[import-untyped]
from torch import Tensor
from torchvision.ops import batched_nms, box_iou  # type: ignore[import-untyped]

from steelsight.data.detection import DetectionTarget, NEUDETDetectionDataset
from steelsight.detection.evaluate import detector_postprocessing, load_checkpoint
from steelsight.detection.evaluation import CocoBoxEvaluator
from steelsight.detection.proposal_audit import CLASS_ID, WIDE_ASPECT_RATIO
from steelsight.detection.review import MATCH_IOU, TIGHT_IOU, match_boxes
from steelsight.detection.roi_audit import Candidates, observe

DEFAULT_NMS_GRID = (0.50, 0.60, 0.70, 0.80)
DEFAULT_CONFIDENCES = (0.10, 0.20, 0.30)
SHAPES = ("overall", "wide", "non-wide")


@dataclass(frozen=True)
class PostprocessingConfig:
    crazing_nms_iou: float
    crazing_confidence: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.crazing_nms_iou <= 1:
            raise ValueError("Crazing NMS IoU must be in [0, 1]")
        if self.crazing_confidence is not None and not 0 <= self.crazing_confidence <= 1:
            raise ValueError("Crazing confidence must be in [0, 1]")


def filter_crazing_confidence(prediction: DetectionTarget, confidence: float) -> DetectionTarget:
    """Apply an inclusive operating cutoff to crazing after the global detection cap."""
    keep = (prediction["labels"] != CLASS_ID) | (prediction["scores"] >= confidence)
    return {name: value[keep] for name, value in prediction.items()}


def postprocess_candidates(
    candidates: Candidates, config: PostprocessingConfig, *, native_nms_iou: float, cap: int,
) -> DetectionTarget:
    """Suppress clipped, size-filtered ROI candidates and preserve the native global cap."""
    # The audit provides the native score and minimum-size mask before NMS.
    boxes = candidates.boxes[candidates.after_size_filter]
    scores = candidates.scores[candidates.after_size_filter]
    labels = candidates.after_size_filter.nonzero(as_tuple=True)[1]
    if config.crazing_nms_iou == native_nms_iou:
        order = batched_nms(boxes, scores, labels, native_nms_iou)
    else:
        crazing = labels == CLASS_ID
        kept = []
        for mask, threshold in ((~crazing, native_nms_iou), (crazing, config.crazing_nms_iou)):
            indices = mask.nonzero(as_tuple=True)[0]
            kept.append(indices[batched_nms(boxes[indices], scores[indices], labels[indices], threshold)])
        by_candidate = torch.cat(kept).sort().values
        order = by_candidate[scores[by_candidate].argsort(descending=True, stable=True)]
    order = order[:cap]
    prediction = {"boxes": boxes[order], "scores": scores[order], "labels": labels[order]}
    if config.crazing_confidence is not None:
        prediction = filter_crazing_confidence(prediction, config.crazing_confidence)
    return prediction


def wide_mask(boxes: Tensor) -> Tensor:
    """Identify wide boxes using their original pixel edges."""
    return boxes[:, 2] - boxes[:, 0] >= WIDE_ASPECT_RATIO * (boxes[:, 3] - boxes[:, 1])


def match_counts(target: DetectionTarget, prediction: DetectionTarget) -> dict[tuple[float, str], Counter[str]]:
    """Match across shapes once per IoU, then group targets and false positives."""
    targets = target["boxes"][target["labels"] == CLASS_ID]
    selected = (prediction["labels"] == CLASS_ID).nonzero(as_tuple=True)[0]
    order = selected[prediction["scores"][selected].argsort(descending=True, stable=True)]
    predicted = prediction["boxes"][order]
    target_wide, prediction_wide = wide_mask(targets).tolist(), wide_mask(predicted).tolist()
    overlaps = box_iou(predicted, targets).tolist()
    result = {}
    for iou in (MATCH_IOU, TIGHT_IOU):
        matches = match_boxes(overlaps, [CLASS_ID] * len(predicted), [CLASS_ID] * len(targets), iou)
        matched_predictions = {match.prediction for match in matches}
        wide_tp = sum(target_wide[match.target] for match in matches)
        wide_fp = sum(wide for index, wide in enumerate(prediction_wide) if index not in matched_predictions)
        overall = Counter(gt=len(targets), tp=len(matches), fp=len(predicted) - len(matches))
        wide = Counter(gt=sum(target_wide), tp=wide_tp, fp=wide_fp)
        result[iou, "overall"] = overall
        result[iou, "wide"] = wide
        result[iou, "non-wide"] = Counter({name: overall[name] - wide[name] for name in ("gt", "tp", "fp")})
    return result


def operating_rows(counts: dict[tuple[float, float, float, str], Counter[str]]) -> list[dict[str, object]]:
    """Convert cumulative counts to precision, recall, and F1 on a 0–1 scale."""
    rows = []
    for (nms, confidence, iou, shape), count in counts.items():
        gt, tp, fp = count["gt"], count["tp"], count["fp"]
        rows.append({
            "crazing_nms_iou": nms, "crazing_confidence": confidence, "match_iou": iou, "shape": shape,
            "gt": gt, "tp": tp, "fp": fp, "fn": gt - tp,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / gt if gt else None,
            "f1": 2 * tp / (gt + tp + fp) if gt + tp + fp else 0.0,
        })
    return rows


@torch.inference_mode()
def run_experiment(
    checkpoint: Path, dataset_dir: Path, manifest: Path, output_dir: Path, device_name: str,
    crazing_nms: Sequence[float], confidences: Sequence[float],
) -> None:
    """Compare fixed-floor COCO AP and separate operating points on validation."""
    if output_dir.exists() or output_dir.resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError("Choose a new output directory outside the raw dataset")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if device_name == "cuda" else device_name)
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    model, provenance = load_checkpoint(checkpoint, manifest_hash, device)
    if provenance["dry_run"]:
        raise ValueError("Use a checkpoint from a completed training run")
    native = detector_postprocessing(model)
    native_nms, floor, cap = float(native["nms_threshold"]), float(native["score_threshold"]), int(native["detections_per_image"])
    configs = [PostprocessingConfig(value) for value in dict.fromkeys((native_nms, *crazing_nms))]
    cutoffs = tuple(dict.fromkeys(confidences))
    if not cutoffs or any(not floor <= cutoff <= 1 for cutoff in cutoffs):
        raise ValueError("Operating confidence thresholds must be between the native score floor and 1")
    dataset = NEUDETDetectionDataset(dataset_dir, manifest, split="validation")
    evaluators = {config.crazing_nms_iou: CocoBoxEvaluator() for config in configs}
    counts: dict[tuple[float, float, float, str], Counter[str]] = {
        (config.crazing_nms_iou, cutoff, iou, shape): Counter()
        for config in configs for cutoff in cutoffs for iou in (MATCH_IOU, TIGHT_IOU) for shape in SHAPES
    }
    print(f"Evaluating {len(dataset)} validation images (checkpoint epoch {provenance['epoch']})", flush=True)
    for index, name in enumerate(dataset.filenames):
        image, target = dataset[index]
        _, _, candidates, _, resized = observe(model, image, target, device)
        ordinary, = model([image.to(device)])
        height, width = image.shape[-2:]
        for config in configs:
            nms = config.crazing_nms_iou
            prediction = postprocess_candidates(candidates, config, native_nms_iou=native_nms, cap=cap)
            prediction, = model.transform.postprocess([prediction], [resized], [(height, width)])
            if nms == native_nms:
                for key in ("boxes", "scores", "labels"):
                    torch.testing.assert_close(prediction[key], ordinary[key], rtol=0, atol=0, msg=f"Native parity failed for {name} {key}")
            prediction = {key: value.cpu() for key, value in prediction.items()}
            evaluators[nms].add((width, height), target, prediction)
            for cutoff in cutoffs:
                operating = filter_crazing_confidence(prediction, cutoff)
                for (iou, shape), count in match_counts(target, operating).items():
                    counts[nms, cutoff, iou, shape].update(count)

    ap = []
    for nms, evaluator in evaluators.items():
        metrics = evaluator.compute_details()
        header = {"crazing_nms_iou": nms, "score_floor": floor}
        ap.append({**header, "class_id": 0, "class_name": "overall", "images": metrics.overall.images,
                   "objects": metrics.objects, "ap_50": metrics.overall.map_50, "ap_75": metrics.map_75, "ap_50_95": metrics.overall.map_50_95})
        ap.extend({**header, **asdict(row)} for row in metrics.per_class)
    operating_points = operating_rows(counts)
    summary = {
        "checkpoint": provenance, "dataset_dir": str(dataset_dir), "manifest": str(manifest), "manifest_sha256": manifest_hash,
        "split": "validation", "images": len(dataset), "exact_native_parity_images": len(dataset), "native_postprocessing": native,
        "device": str(device), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "crazing_nms_grid": [config.crazing_nms_iou for config in configs], "crazing_operating_confidences": cutoffs,
        "definitions": {
            "ap": "COCO bbox AP using the same native score floor and global detection cap in every NMS arm.",
            "operating_points": "Inclusive crazing cutoff after NMS and the global cap. Score-ordered one-to-one matches at each IoU.",
            "shape": "Width divided by height at least 1.5 in original coordinates. Assign TP and FN by ground-truth shape and FP by prediction shape.",
            "ordering": "Native ordering in the baseline. Variants merge surviving classes by score with original candidate order for score ties.",
        },
        "ap": ap, "operating_points": operating_points,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for filename, rows in (("ap.csv", ap), ("operating-points.csv", operating_points)):
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", dest="device_name", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--crazing-nms", type=float, nargs="+", default=DEFAULT_NMS_GRID)
    parser.add_argument("--confidences", type=float, nargs="+", default=DEFAULT_CONFIDENCES)
    args = parser.parse_args(argv)
    try:
        run_experiment(**vars(args))
    except (OSError, RuntimeError, ValueError, AssertionError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight crazing postprocessing failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved postprocessing experiment reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

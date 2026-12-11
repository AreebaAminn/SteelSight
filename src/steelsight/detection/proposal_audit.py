"""Audit RPN proposal coverage and final crazing detections on validation."""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError

import torch
import torchvision  # type: ignore[import-untyped]
from torch import Tensor, nn
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]
from torchvision.ops import box_iou  # type: ignore[import-untyped]

from steelsight.data.detection import (
    CLASS_TO_ID,
    DetectionTarget,
    NEUDETDetectionDataset,
)
from steelsight.detection.evaluate import detector_postprocessing, load_checkpoint
from steelsight.detection.review import MATCH_IOU, TIGHT_IOU, match_boxes

CLASS_NAME = "crazing"
CLASS_ID = CLASS_TO_ID[CLASS_NAME]
SCORE_THRESHOLD = 0.30
WIDE_ASPECT_RATIO = 1.5


@dataclass(frozen=True)
class AuditConfig:
    checkpoint: Path
    dataset_dir: Path
    manifest: Path
    output_dir: Path
    device: str = "cuda"


@dataclass(frozen=True)
class GroundTruthResult:
    image: str
    gt_index: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    aspect_ratio: float
    shape: str
    proposals_in_image: int
    max_proposal_iou: float
    final_match_iou_50: float | None
    final_match_iou_75: float | None


@dataclass(frozen=True)
class RecallRow:
    shape: str
    iou_threshold: float
    gt_count: int
    rpn_matched: int
    rpn_recall_pct: float | None
    final_matched: int
    final_recall_pct: float | None
    final_missed_with_proposal: int
    final_missed_without_proposal: int
    final_matched_without_proposal: int


def audit_boxes(
    filename: str, target: DetectionTarget, transformed_boxes: Tensor, proposals: Tensor, prediction: DetectionTarget,
) -> list[GroundTruthResult]:
    """Use resized boxes for proposal IoU and original boxes for shape and final matching."""
    indices = (target["labels"] == CLASS_ID).nonzero(as_tuple=True)[0]
    if not indices.numel():
        return []
    original_boxes = target["boxes"][indices]
    if proposals.numel():
        proposal_ious = box_iou(transformed_boxes[indices], proposals).amax(dim=1).tolist()
    else:
        proposal_ious = [0.0] * len(indices)

    scores = prediction["scores"]
    order = scores.argsort(descending=True, stable=True)
    order = order[(scores[order] >= SCORE_THRESHOLD) & (prediction["labels"][order] == CLASS_ID)]
    overlaps = box_iou(prediction["boxes"][order], original_boxes).tolist()
    prediction_labels = [CLASS_ID] * len(order)
    target_labels = [CLASS_ID] * len(indices)
    loose_matches = {match.target: match.iou for match in match_boxes(overlaps, prediction_labels, target_labels, MATCH_IOU)}
    tight_matches = {match.target: match.iou for match in match_boxes(overlaps, prediction_labels, target_labels, TIGHT_IOU)}

    results = []
    for index, (gt_index, box, proposal_iou) in enumerate(zip(indices.tolist(), original_boxes.tolist(), proposal_ious, strict=True)):
        xmin, ymin, xmax, ymax = box
        aspect_ratio = (xmax - xmin) / (ymax - ymin)
        results.append(GroundTruthResult(
            filename, gt_index, xmin, ymin, xmax, ymax, aspect_ratio,
            "wide" if aspect_ratio >= WIDE_ASPECT_RATIO else "non-wide",
            len(proposals), proposal_iou, loose_matches.get(index), tight_matches.get(index),
        ))
    return results


@torch.inference_mode()
def audit_image(
    model: FasterRCNN, filename: str, image: Tensor, target: DetectionTarget, device: torch.device,
) -> list[GroundTruthResult]:
    """Observe the RPN in the detector's ordinary evaluation forward pass."""
    captured: list[tuple[Tensor, Tensor]] = []

    def capture_rpn(
        module: nn.Module, inputs: tuple[object, object, list[DetectionTarget]],
        output: tuple[list[Tensor], dict[str, Tensor]],
    ) -> None:
        # GeneralizedRCNN passes the resized targets and returns proposals before the ROI heads.
        captured.append((inputs[2][0]["boxes"], output[0][0]))

    with model.rpn.register_forward_hook(capture_rpn):
        prediction, = model([image.to(device)], [{name: value.to(device) for name, value in target.items()}])
    (transformed_boxes, proposals), = captured
    return audit_boxes(
        filename, target, transformed_boxes.cpu(), proposals.cpu(), {name: value.cpu() for name, value in prediction.items()},
    )


def summarize(results: Sequence[GroundTruthResult]) -> list[RecallRow]:
    """Count each ground-truth box once and partition final misses by proposal coverage."""
    rows = []
    for shape in ("wide", "non-wide"):
        group = [result for result in results if result.shape == shape]
        gt_count = len(group)
        for threshold, final_matches in (
            (MATCH_IOU, [item.final_match_iou_50 is not None for item in group]),
            (TIGHT_IOU, [item.final_match_iou_75 is not None for item in group]),
        ):
            rpn_matches = [item.max_proposal_iou >= threshold for item in group]
            pairs = list(zip(rpn_matches, final_matches, strict=True))
            rpn_matched = sum(rpn_matches)
            final_matched = sum(final_matches)
            rows.append(RecallRow(
                shape, threshold, gt_count,
                rpn_matched, 100 * rpn_matched / gt_count if gt_count else None,
                final_matched, 100 * final_matched / gt_count if gt_count else None,
                pairs.count((True, False)), pairs.count((False, False)), pairs.count((False, True)),
            ))
    return rows


def run_audit(config: AuditConfig) -> list[RecallRow]:
    """Evaluate the fixed validation membership and write a fresh report directory."""
    if config.output_dir.exists() or config.output_dir.resolve().is_relative_to(config.dataset_dir.resolve()):
        raise ValueError("Choose a new output directory outside the raw dataset")
    if config.device not in ("cuda", "cpu"):
        raise ValueError("Device must be cuda or cpu")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    manifest_hash = sha256(config.manifest.read_bytes()).hexdigest()
    model, checkpoint = load_checkpoint(config.checkpoint, manifest_hash, device)
    if checkpoint["dry_run"]:
        raise ValueError("The proposal audit requires a checkpoint from a complete training run")
    if model.roi_heads.score_thresh >= SCORE_THRESHOLD:
        raise ValueError("The model's score floor must be below the audit cutoff")
    dataset = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="validation")

    print(f"Auditing RPN proposals on {len(dataset)} validation images (checkpoint epoch {checkpoint['epoch']})", flush=True)
    results = []
    for index, filename in enumerate(dataset.filenames):
        image, target = dataset[index]
        results.extend(audit_image(model, filename, image, target, device))
    rows = summarize(results)
    summary = {
        "checkpoint": checkpoint,
        "dataset_dir": str(config.dataset_dir),
        "manifest": str(config.manifest),
        "manifest_sha256": manifest_hash,
        "split": "validation",
        "images": len(dataset),
        "class_name": CLASS_NAME,
        "class_id": CLASS_ID,
        "wide_aspect_ratio_min": WIDE_ASPECT_RATIO,
        "final_score_threshold": SCORE_THRESHOLD,
        "inference": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "batch_size": 1,
        },
        "rpn": {
            "pre_nms_top_n": model.rpn.pre_nms_top_n(), "post_nms_top_n": model.rpn.post_nms_top_n(),
            "nms_threshold": model.rpn.nms_thresh, "score_threshold": model.rpn.score_thresh,
        },
        "roi": detector_postprocessing(model),
        "recall": [asdict(row) for row in rows],
        "ground_truth": [asdict(result) for result in results],
    }
    config.output_dir.mkdir(parents=True, exist_ok=False)
    (config.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, record_type, data in (("summary.csv", RecallRow, rows), ("per-ground-truth.csv", GroundTruthResult, results)):
        with (config.output_dir / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(record_type)])
            writer.writeheader()
            writer.writerows(asdict(row) for row in data)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Run the audit and print proposal and final recall counts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Existing best.pt")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="Dataset root")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New report directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    try:
        rows = run_audit(AuditConfig(**vars(args)))
    except (OSError, RuntimeError, ValueError, UnpicklingError, EOFError) as error:
        print(f"SteelSight proposal audit failed: {error}", file=sys.stderr)
        return 1
    for row in rows:
        print(f"{row.shape} at IoU {row.iou_threshold:.2f} | RPN {row.rpn_matched}/{row.gt_count} | final {row.final_matched}/{row.gt_count}")
    print(f"Saved summary.json, summary.csv, and per-ground-truth.csv to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

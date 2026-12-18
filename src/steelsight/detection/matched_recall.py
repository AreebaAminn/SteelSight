"""Compare native crazing detections at matched recall on validation."""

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
from torch.utils.data import DataLoader
from torchvision.ops import box_iou  # type: ignore[import-untyped]

from steelsight.data.detection import (
    CLASS_TO_ID,
    DetectionTarget,
    NEUDETDetectionDataset,
)
from steelsight.detection.crazing_postprocess import wide_mask
from steelsight.detection.engine import collate_detection
from steelsight.detection.evaluate import detector_postprocessing, load_checkpoint
from steelsight.detection.evaluation import infer_detections
from steelsight.detection.review import MATCH_IOU, TIGHT_IOU, match_boxes

CRAZING = CLASS_TO_ID["crazing"]
IOUS = (MATCH_IOU, TIGHT_IOU)
ANCHOR = 0.30


@dataclass(frozen=True)
class RecallPoint:
    confidence: float
    iou: float
    ground_truth: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    wide_gt: int
    wide_tp: int
    wide_recall: float | None
    non_wide_gt: int
    non_wide_tp: int
    non_wide_recall: float | None


class CrazingSweep:
    """Cache scored detections and match outcomes for all score prefixes."""

    def __init__(self) -> None:
        self.images = 0
        self.wide_gt = 0
        self.non_wide_gt = 0
        self._detections: Counter[float] = Counter()
        self._wide_matches: dict[float, Counter[float]] = {iou: Counter() for iou in IOUS}
        self._non_wide_matches: dict[float, Counter[float]] = {iou: Counter() for iou in IOUS}

    def add(self, target: DetectionTarget, prediction: DetectionTarget) -> None:
        """Match native predictions once per image and IoU, preserving score tie order."""
        ground_truth = target["boxes"][target["labels"] == CRAZING]
        keep = prediction["labels"] == CRAZING
        scores = prediction["scores"][keep]
        boxes = prediction["boxes"][keep]
        if not (torch.isfinite(boxes).all().item() and ((scores >= 0) & (scores <= 1)).all().item()):
            raise ValueError("Expected finite boxes and crazing scores in [0, 1]")
        order = scores.argsort(descending=True, stable=True)
        score_values = scores[order].tolist()
        overlaps = box_iou(boxes[order], ground_truth).tolist()
        is_wide = wide_mask(ground_truth).tolist()
        self.images += 1
        self.wide_gt += sum(is_wide)
        self.non_wide_gt += len(is_wide) - sum(is_wide)
        self._detections.update(score_values)
        for iou in IOUS:
            for match in match_boxes(overlaps, [CRAZING] * len(boxes), [CRAZING] * len(ground_truth), iou):
                counts = self._wide_matches[iou] if is_wide[match.target] else self._non_wide_matches[iou]
                counts[score_values[match.prediction]] += 1

    def curve(self, iou: float) -> list[RecallPoint]:
        """Return inclusive operating points at every native score and at the fixed anchor."""
        points = []
        predictions = wide_tp = non_wide_tp = 0
        gt = self.wide_gt + self.non_wide_gt
        for confidence in sorted(self._detections.keys() | {1.0, ANCHOR}, reverse=True):
            predictions += self._detections[confidence]
            wide_tp += self._wide_matches[iou][confidence]
            non_wide_tp += self._non_wide_matches[iou][confidence]
            tp = wide_tp + non_wide_tp
            points.append(RecallPoint(
                confidence, iou, gt, tp, predictions - tp, gt - tp,
                tp / predictions if predictions else 0.0, tp / gt if gt else 0.0,
                2 * tp / (gt + predictions) if gt + predictions else 0.0,
                self.wide_gt, wide_tp, wide_tp / self.wide_gt if self.wide_gt else None,
                self.non_wide_gt, non_wide_tp, non_wide_tp / self.non_wide_gt if self.non_wide_gt else None,
            ))
        return points


def highest_threshold(points: Sequence[RecallPoint], target_tp: int) -> RecallPoint:
    """Reach the target count if possible, otherwise reach maximum recall with the highest cutoff."""
    attainable = min(target_tp, max(point.tp for point in points))
    return max((point for point in points if point.tp >= attainable), key=lambda point: point.confidence)


def _matched_rows(curves: dict[str, dict[float, list[RecallPoint]]]) -> list[dict[str, object]]:
    lookups = {
        arm: {iou: {point.confidence: point for point in points} for iou, points in curve.items()}
        for arm, curve in curves.items()
    }
    rows = []
    for name, reference in (("primary", "control"), ("secondary", "candidate")):
        target = lookups[reference][MATCH_IOU][ANCHOR]
        for arm, curve in curves.items():
            choice = highest_threshold(curve[MATCH_IOU], target.tp)
            for iou in IOUS:
                rows.append({
                    "target": name, "target_model": reference, "model": arm,
                    "target_tp_iou50": target.tp, "target_recall_iou50": target.recall,
                    "achieved_recall_iou50": choice.recall,
                    "recall_delta_iou50": choice.recall - target.recall,
                    "target_met_iou50": choice.tp >= target.tp, "exact_match_iou50": choice.tp == target.tp,
                    **asdict(lookups[arm][iou][choice.confidence]),
                })
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, curves: dict[str, dict[float, list[RecallPoint]]]) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    try:
        for iou, axis in zip(IOUS, axes, strict=True):
            for arm, curve in curves.items():
                points = [point for point in curve[iou] if point.tp + point.fp]
                line, = axis.step([p.recall for p in points], [p.precision for p in points], where="post", label=arm.title())
                anchor = next(p for p in curve[iou] if p.confidence == ANCHOR)
                if anchor.tp + anchor.fp:
                    axis.scatter(anchor.recall, anchor.precision, color=line.get_color(), zorder=3)
            axis.set(title=f"IoU {iou:.2f}", xlabel="Crazing recall", xlim=(0, 1), ylim=(0, 1.02))
            axis.grid(alpha=0.25)
        axes[0].set_ylabel("Crazing precision")
        axes[0].legend()
        figure.suptitle("Validation precision–recall · dots mark confidence 0.30")
        figure.savefig(path, dpi=160)
    finally:
        plt.close(figure)


def run_comparison(
    control: Path, candidate: Path, *, dataset_dir: Path, manifest: Path, output: Path,
    device_name: str = "cuda", batch_size: int = 1,
) -> dict[str, object]:
    """Infer once per checkpoint on validation and save native operating curves."""
    if batch_size < 1 or device_name not in {"cpu", "cuda"}:
        raise ValueError("Use a positive batch size and device cpu or cuda")
    if output.resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError("Comparison output must be outside the raw dataset directory")
    if output.exists():
        raise ValueError(f"Comparison output already exists: {output}. Choose a new --output-dir.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    dataset = NEUDETDetectionDataset(dataset_dir, manifest, split="validation")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_detection)
    curves = {}
    checkpoints = {}
    supports = {}
    postprocessing = None
    for arm, path in (("control", control), ("candidate", candidate)):
        model, provenance = load_checkpoint(path, manifest_hash, device)
        current = detector_postprocessing(model)
        if postprocessing is not None and postprocessing != current:
            raise ValueError("Checkpoint postprocessing settings differ")
        postprocessing = current
        print(f"{arm}: scoring {len(dataset)} validation images from epoch {provenance['epoch']}", flush=True)
        sweep = CrazingSweep()
        for _, target, prediction in infer_detections(model, loader, device):
            sweep.add(target, prediction)
        del model
        if sweep.images != len(dataset):
            raise RuntimeError("Inference did not cover the entire validation split")
        supports[arm] = (sweep.wide_gt, sweep.non_wide_gt)
        curves[arm] = {iou: sweep.curve(iou) for iou in IOUS}
        checkpoints[arm] = provenance
    if supports["control"] != supports["candidate"] or not sum(supports["control"]):
        raise RuntimeError("Expected the same nonempty crazing ground truth for both checkpoints")

    matched = _matched_rows(curves)
    wide_gt, non_wide_gt = supports["control"]
    summary = {
        "split": "validation", "images": len(dataset), "manifest": str(manifest), "manifest_sha256": manifest_hash,
        "checkpoints": checkpoints, "postprocessing": postprocessing, "dataset_dir": str(dataset_dir),
        "runtime": {"device": str(device), "batch_size": batch_size, "torch": torch.__version__, "torchvision": torchvision.__version__},
        "ground_truth": {"overall": wide_gt + non_wide_gt, "wide": wide_gt, "non_wide": non_wide_gt},
        "threshold_policy": "Inclusive native score boundaries, with tied scores entering together.",
        "matching_policy": "Stable descending score per image, greatest available same-class IoU, annotation order for IoU ties. Wide GT has width/height >= 1.5.",
        "selection_policy": "Highest cutoff reaching target at IoU 0.50, or the highest cutoff at maximum recall if unreachable. IoU 0.75 uses the same chosen cutoffs.",
        "anchor_confidence": ANCHOR,
        "anchor": [{"model": arm, **asdict(p)} for arm, curve in curves.items() for points in curve.values()
                   for p in points if p.confidence == ANCHOR],
        "matched_recall": matched,
    }
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "threshold-curves.csv", [
        {"model": arm, **asdict(point)} for arm, curve in curves.items() for points in curve.values() for point in points
    ])
    _write_csv(output / "matched-recall.csv", matched)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _plot(output / "precision-recall.png", curves)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        run_comparison(args.control, args.candidate, dataset_dir=args.dataset_dir, manifest=args.manifest,
                       output=args.output_dir, device_name=args.device, batch_size=args.batch_size)
    except (OSError, ValueError, RuntimeError, UnpicklingError, EOFError) as error:
        print(f"Matched-recall analysis failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved validation comparison to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

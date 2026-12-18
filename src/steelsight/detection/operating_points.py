"""Compute fixed-threshold detection counts and overlap-based error types."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

import torch
from torchvision.ops import box_iou

from steelsight.data.detection import DetectionTarget
from steelsight.detection.review import ID_TO_CLASS, MATCH_IOU, TIGHT_IOU, match_boxes

CONFIDENCES = tuple(percent / 100 for percent in range(5, 100, 5))
IOUS = (MATCH_IOU, TIGHT_IOU)
BACKGROUND_IOU = 0.10
FP_TYPES = ("duplicate", "class_confusion", "localization", "class_and_localization", "background")


@dataclass(frozen=True)
class OperatingPoint:
    """Micro-averaged or class-level counts and scores at one operating point."""

    confidence: float
    iou: float
    class_name: str
    ground_truth: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    median_matched_iou: float | None
    loose_matches: int
    fp_duplicate: int
    fp_class_confusion: int
    fp_localization: int
    fp_class_and_localization: int
    fp_background: int
    fn_recoverable_at_floor: int
    fn_unmatched_at_floor: int


def classify_false_positive(
    overlaps: Sequence[float], label: int, target_labels: Sequence[int], iou: float
) -> tuple[str, int | None]:
    """Assign one type to an unmatched prediction and report the confused class, if any."""
    same = max((value for value, actual in zip(overlaps, target_labels, strict=True) if actual == label), default=0.0)
    other = max(
        ((value, actual) for value, actual in zip(overlaps, target_labels, strict=True) if actual != label),
        key=lambda entry: entry[0],
        default=(0.0, None),
    )
    if same >= iou:
        return "duplicate", None
    if other[0] >= iou:
        return "class_confusion", other[1]
    if same >= BACKGROUND_IOU:
        return "localization", None
    if other[0] >= BACKGROUND_IOU:
        return "class_and_localization", None
    return "background", None


class ThresholdSweep:
    """Aggregate score-prefix matches over images without rerunning inference per cutoff."""

    def __init__(self, confidences: Sequence[float] = CONFIDENCES) -> None:
        if not confidences or any(not CONFIDENCES[0] <= value <= 1.0 for value in confidences):
            raise ValueError("Confidence cutoffs must be nonempty and within the native analysis range [0.05, 1]")
        self.confidences = tuple(dict.fromkeys(confidences))
        self.images = 0
        self.support: Counter[int] = Counter()
        self._counts: dict[tuple[float, float, int], Counter[str]] = defaultdict(Counter)
        self._ious: dict[tuple[float, float, int], list[float]] = defaultdict(list)
        self.confusions: Counter[tuple[float, float, int, int]] = Counter()

    def add(self, target: DetectionTarget, prediction: DetectionTarget) -> None:
        """Accumulate one image's targets and finite post-NMS detections."""
        scores = prediction["scores"]
        boxes = prediction["boxes"]
        if not (torch.isfinite(scores).all().item() and torch.isfinite(boxes).all().item()):
            raise ValueError("Predictions must have finite scores and coordinates")
        order = scores.argsort(descending=True, stable=True)
        order = order[scores[order] >= CONFIDENCES[0]]
        scores = scores[order]
        labels = prediction["labels"][order].tolist()
        target_labels = target["labels"].tolist()
        if not set(labels + target_labels) <= ID_TO_CLASS.keys():
            raise ValueError("Threshold analysis expects NEU-DET foreground class IDs")
        overlaps = box_iou(boxes[order], target["boxes"]).tolist()
        cutoffs = scores.new_tensor(self.confidences)
        prefix_sizes = (scores[:, None] >= cutoffs).sum(dim=0).tolist()
        self.images += 1
        self.support.update(target_labels)

        for iou in IOUS:
            matches = {match.prediction: match for match in match_boxes(overlaps, labels, target_labels, iou)}
            matched_at_floor = Counter(target_labels[match.target] for match in matches.values())
            errors = {
                index: classify_false_positive(row, label, target_labels, iou)
                for index, (row, label) in enumerate(zip(overlaps, labels, strict=True))
                if index not in matches
            }
            for confidence, prefix in zip(self.confidences, prefix_sizes, strict=True):
                for label, count in matched_at_floor.items():
                    self._counts[confidence, iou, label]["matched_at_floor"] += count
                for index, label in enumerate(labels[:prefix]):
                    counts = self._counts[confidence, iou, label]
                    match = matches.get(index)
                    if match is not None:
                        counts["tp"] += 1
                        counts["loose_matches"] += match.iou < TIGHT_IOU
                        self._ious[confidence, iou, label].append(match.iou)
                    else:
                        error, actual = errors[index]
                        counts[error] += 1
                        if actual is not None:
                            self.confusions[confidence, iou, actual, label] += 1

    def rows(self) -> list[OperatingPoint]:
        """Return all confidence/IoU points for each class and their micro totals."""
        results = []
        scopes = [("overall", tuple(ID_TO_CLASS)), *((name, (label,)) for label, name in ID_TO_CLASS.items())]
        for confidence in self.confidences:
            for iou in IOUS:
                for class_name, labels in scopes:
                    counts: Counter[str] = Counter()
                    values = []
                    for label in labels:
                        counts.update(self._counts[confidence, iou, label])
                        values.extend(self._ious[confidence, iou, label])
                    ground_truth = sum(self.support[label] for label in labels)
                    tp = counts["tp"]
                    fp = sum(counts[error] for error in FP_TYPES)
                    fn = ground_truth - tp
                    f1_denominator = 2 * tp + fp + fn
                    results.append(OperatingPoint(
                        confidence=confidence,
                        iou=iou,
                        class_name=class_name,
                        ground_truth=ground_truth,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        precision=tp / (tp + fp) if tp + fp else 0.0,
                        recall=tp / ground_truth if ground_truth else 0.0,
                        f1=2 * tp / f1_denominator if f1_denominator else 0.0,
                        median_matched_iou=median(values) if values else None,
                        loose_matches=counts["loose_matches"],
                        fp_duplicate=counts["duplicate"],
                        fp_class_confusion=counts["class_confusion"],
                        fp_localization=counts["localization"],
                        fp_class_and_localization=counts["class_and_localization"],
                        fp_background=counts["background"],
                        fn_recoverable_at_floor=counts["matched_at_floor"] - tp,
                        fn_unmatched_at_floor=ground_truth - counts["matched_at_floor"],
                    ))
        return results


def best_operating_point(rows: Sequence[OperatingPoint]) -> OperatingPoint:
    """Select maximum F1, with the higher confidence cutoff winning exact ties."""
    return max(rows, key=lambda row: (row.f1, row.confidence))

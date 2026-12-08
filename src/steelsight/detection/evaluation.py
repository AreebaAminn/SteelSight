"""Adapt NEU-DET ground truth and TorchVision predictions to official COCO evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torchvision.models.detection import FasterRCNN
from torchvision.ops import box_convert

from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
from steelsight.detection.engine import DetectionBatch

if TYPE_CHECKING:
    from pycocotools.cocoeval import COCOeval


class _CocoAnnotation(TypedDict):
    id: int
    image_id: int
    category_id: int
    bbox: list[float]
    area: float
    iscrowd: int


@dataclass(frozen=True)
class ValidationMetrics:
    """COCO bounding-box AP on a 0–1 scale and the evaluated image count."""

    map_50: float
    map_50_95: float
    images: int


@dataclass(frozen=True)
class ClassAP:
    class_id: int
    class_name: str
    images: int
    objects: int
    ap_50: float | None
    ap_75: float | None
    ap_50_95: float | None


@dataclass(frozen=True)
class DetailedMetrics:
    overall: ValidationMetrics
    map_75: float
    objects: int
    per_class: tuple[ClassAP, ...]


def _mean_ap(values: NDArray[np.float64]) -> float | None:
    valid = values[values > -1]
    return float(valid.mean()) if valid.size else None


class CocoBoxEvaluator:
    """Collect CPU box records for the validation images seen in one epoch."""

    def __init__(self) -> None:
        self.images: list[dict[str, int]] = []
        self.annotations: list[_CocoAnnotation] = []
        self.predictions: list[dict[str, int | float | list[float]]] = []

    def add(
        self, image_size: tuple[int, int], target: DetectionTarget, prediction: DetectionTarget
    ) -> None:
        """Record the original image size (width, height), labels, boxes, and scores."""
        image_id = len(self.images) + 1
        width, height = image_size
        self.images.append({"id": image_id, "width": width, "height": height})
        target_boxes = box_convert(target["boxes"], "xyxy", "xywh").tolist()
        for box, label in zip(target_boxes, target["labels"].tolist(), strict=True):
            self.annotations.append({
                "id": len(self.annotations) + 1,
                "image_id": image_id,
                "category_id": label,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
            })

        boxes = prediction["boxes"].detach().cpu()
        scores = prediction["scores"].detach().cpu()
        if not (torch.isfinite(boxes).all().item() and torch.isfinite(scores).all().item()):
            raise RuntimeError(f"Validation produced nonfinite boxes or scores for image {image_id}")
        for box, label, score in zip(
            box_convert(boxes, "xyxy", "xywh").tolist(),
            prediction["labels"].tolist(),
            scores.tolist(),
            strict=True,
        ):
            self.predictions.append({
                "image_id": image_id, "category_id": label, "bbox": box, "score": score,
            })

    def _evaluate(self) -> COCOeval:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        if not self.annotations:
            raise ValueError("Validation AP requires at least one ground-truth box")
        with redirect_stdout(StringIO()):
            ground_truth = COCO()
            ground_truth.dataset = {
                "images": self.images,
                "annotations": self.annotations,
                "categories": [{"id": index, "name": name} for name, index in CLASS_TO_ID.items()],
            }
            ground_truth.createIndex()
            if self.predictions:
                detections = ground_truth.loadRes([prediction.copy() for prediction in self.predictions])
            else:
                # loadRes expects at least one detection. Index an empty result for the same images.
                detections = COCO()
                detections.dataset = {**ground_truth.dataset, "annotations": []}
                detections.createIndex()

            evaluator = COCOeval(ground_truth, detections, "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        return evaluator

    def _summary(self, evaluator: COCOeval) -> ValidationMetrics:
        return ValidationMetrics(
            map_50=float(evaluator.stats[1]),
            map_50_95=float(evaluator.stats[0]),
            images=len(self.images),
        )

    def compute(self) -> ValidationMetrics:
        """Calculate the overall COCO AP metrics used during training."""
        return self._summary(self._evaluate())

    def compute_details(self) -> DetailedMetrics:
        """Read each class's AP from the official COCO precision tensor."""
        evaluator = self._evaluate()
        params = evaluator.params
        precision = evaluator.eval["precision"][
            :, :, :, params.areaRngLbl.index("all"), params.maxDets.index(100)
        ]
        iou_50 = int(np.flatnonzero(np.isclose(params.iouThrs, 0.50)).item())
        iou_75 = int(np.flatnonzero(np.isclose(params.iouThrs, 0.75)).item())
        objects: Counter[int] = Counter()
        images: dict[int, set[int]] = defaultdict(set)
        for annotation in self.annotations:
            category = annotation["category_id"]
            objects[category] += 1
            images[category].add(annotation["image_id"])

        per_class = []
        for name, category in CLASS_TO_ID.items():
            scores = precision[:, :, params.catIds.index(category)]
            per_class.append(ClassAP(
                class_id=category,
                class_name=name,
                images=len(images[category]),
                objects=objects[category],
                ap_50=_mean_ap(scores[iou_50]),
                ap_75=_mean_ap(scores[iou_75]),
                ap_50_95=_mean_ap(scores),
            ))
        return DetailedMetrics(
            self._summary(evaluator), float(evaluator.stats[2]), len(self.annotations), tuple(per_class)
        )


def infer_detections(
    model: FasterRCNN, batches: Iterable[DetectionBatch], device: torch.device
) -> Iterator[tuple[Tensor, DetectionTarget, DetectionTarget]]:
    """Yield each input, target, and CPU predictions in the original coordinates."""
    model.eval()
    for images, targets in batches:
        with torch.inference_mode():
            predictions: list[DetectionTarget] = model([image.to(device) for image in images])
        for image, target, prediction in zip(images, targets, predictions, strict=True):
            yield image, target, {name: value.cpu() for name, value in prediction.items()}


def evaluate(
    model: FasterRCNN, batches: Iterable[DetectionBatch], device: torch.device
) -> ValidationMetrics:
    """Evaluate postprocessed predictions in the original image coordinates."""
    evaluator = CocoBoxEvaluator()
    for image, target, prediction in infer_detections(model, batches, device):
        evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
    return evaluator.compute()

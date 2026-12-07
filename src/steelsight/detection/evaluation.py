"""Adapt NEU-DET ground truth and TorchVision predictions to official COCO evaluation."""

from collections.abc import Iterable
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO

import torch
from torchvision.models.detection import FasterRCNN
from torchvision.ops import box_convert

from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
from steelsight.detection.engine import DetectionBatch


@dataclass(frozen=True)
class ValidationMetrics:
    """COCO bounding-box AP on a 0–1 scale and the evaluated image count."""

    map_50: float
    map_50_95: float
    images: int


class CocoBoxEvaluator:
    """Collect CPU box records for the validation images seen in one epoch."""

    def __init__(self) -> None:
        self.images: list[dict[str, int]] = []
        self.annotations: list[dict[str, int | float | list[float]]] = []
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

        boxes = prediction["boxes"].cpu()
        scores = prediction["scores"].cpu()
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

    def compute(self) -> ValidationMetrics:
        """Calculate COCO AP at IoU 0.50 and averaged across IoUs 0.50 through 0.95."""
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
                detections = ground_truth.loadRes(self.predictions)
            else:
                # loadRes expects at least one detection. Index an empty result for the same images.
                detections = COCO()
                detections.dataset = {**ground_truth.dataset, "annotations": []}
                detections.createIndex()

            evaluator = COCOeval(ground_truth, detections, "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        return ValidationMetrics(
            map_50=float(evaluator.stats[1]),
            map_50_95=float(evaluator.stats[0]),
            images=len(self.images),
        )


def evaluate(
    model: FasterRCNN, batches: Iterable[DetectionBatch], device: torch.device
) -> ValidationMetrics:
    """Evaluate postprocessed predictions in the original image coordinates."""
    model.eval()
    evaluator = CocoBoxEvaluator()
    with torch.inference_mode():
        for images, targets in batches:
            predictions: list[DetectionTarget] = model([image.to(device) for image in images])
            for image, target, prediction in zip(images, targets, predictions, strict=True):
                evaluator.add((image.shape[-1], image.shape[-2]), target, prediction)
    return evaluator.compute()

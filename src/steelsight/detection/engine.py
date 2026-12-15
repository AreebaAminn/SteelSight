"""Shared detection batching and optimizer steps."""

from collections.abc import Sequence
from math import isfinite

import torch
from torch import Tensor
from torch.optim import Optimizer
from torchvision.models.detection import FasterRCNN

from steelsight.data.detection import DetectionSample, DetectionTarget
from steelsight.detection.roi_classification import (
    DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT,
    DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT,
    DEFAULT_ROI_FOCAL_GAMMA,
    forward_with_roi_classification_loss,
    validate_crazing_hard_negative_weight,
    validate_crazing_roi_classification_weight,
    validate_roi_focal_gamma,
)

DetectionBatch = tuple[list[Tensor], list[DetectionTarget]]
DEFAULT_ROI_BOX_LOSS_WEIGHT = 1.0


def validate_roi_box_loss_weight(value: object) -> float:
    """Return a valid multiplier for the ROI box regression loss."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError("ROI box loss weight must be positive and finite")
    return float(value)


def collate_detection(samples: Sequence[DetectionSample]) -> DetectionBatch:
    """Keep each image and its variable-length boxes in separate batch entries."""
    return [image for image, _ in samples], [target for _, target in samples]


def train_batch(
    model: FasterRCNN, optimizer: Optimizer, batch: DetectionBatch, device: torch.device,
    *, roi_box_loss_weight: float = DEFAULT_ROI_BOX_LOSS_WEIGHT,
    crazing_roi_classification_weight: float = DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT,
    roi_focal_gamma: float = DEFAULT_ROI_FOCAL_GAMMA,
    crazing_hard_negative_weight: float = DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT,
) -> tuple[dict[str, Tensor], Tensor]:
    """Update the detector and return the raw losses and weighted optimization total."""
    weight = validate_roi_box_loss_weight(roi_box_loss_weight)
    classification_weight = validate_crazing_roi_classification_weight(crazing_roi_classification_weight)
    gamma = validate_roi_focal_gamma(roi_focal_gamma)
    hard_negative_weight = validate_crazing_hard_negative_weight(crazing_hard_negative_weight)
    images, targets = batch
    optimizer.zero_grad(set_to_none=True)
    images = [image.to(device) for image in images]
    targets = [{name: value.to(device) for name, value in target.items()} for target in targets]
    if (gamma == DEFAULT_ROI_FOCAL_GAMMA and classification_weight == DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT
            and hard_negative_weight == DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT):
        losses: dict[str, Tensor] = model(images, targets)
        weighted_losses = losses
    else:
        losses, weighted_classifier = forward_with_roi_classification_loss(
            model, images, targets, classification_weight, gamma=gamma, hard_negative_weight=hard_negative_weight,
        )
        weighted_losses = {**losses, "loss_classifier": weighted_classifier}
    if weight != DEFAULT_ROI_BOX_LOSS_WEIGHT:
        if "loss_box_reg" not in losses:
            raise RuntimeError("Detector did not return the ROI loss_box_reg term")
        weighted_losses = {**weighted_losses, "loss_box_reg": losses["loss_box_reg"] * weight}
    total = torch.stack(tuple(weighted_losses.values())).sum()
    if not torch.isfinite(total).item():
        raise RuntimeError(f"Training loss is not finite ({total.item()})")
    total.backward()
    optimizer.step()
    return {name: loss.detach() for name, loss in losses.items()}, total.detach()

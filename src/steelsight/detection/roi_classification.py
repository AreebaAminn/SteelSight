"""Weight the sampled crazing contributions to Faster R-CNN ROI classification."""

from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]

from steelsight.data.detection import CLASS_TO_ID, DetectionTarget

DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT = 1.0
CRAZING_ID = CLASS_TO_ID["crazing"]


def validate_crazing_roi_classification_weight(value: object) -> float:
    """Return a positive finite crazing weight."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError("Crazing ROI classification weight must be positive and finite")
    return float(value)


def crazing_weighted_cross_entropy(logits: Tensor, labels: Tensor, weight: float) -> Tensor:
    """Normalize by the sampled proposal count, the same denominator as native CE."""
    weight = validate_crazing_roi_classification_weight(weight)
    if weight == DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT:
        return F.cross_entropy(logits, labels)
    class_weights = logits.new_ones(logits.shape[-1])
    class_weights[CRAZING_ID] = weight
    return F.cross_entropy(logits, labels, weight=class_weights, reduction="sum") / labels.numel()


def forward_with_crazing_weight(
    model: FasterRCNN, images: list[Tensor], targets: list[DetectionTarget], weight: float,
) -> tuple[dict[str, Tensor], Tensor]:
    """Observe the native sampled labels and logits and return an alternate classifier loss."""
    heads = model.roi_heads
    original_sample = heads.select_training_samples
    had_instance_method = "select_training_samples" in vars(heads)
    sampled_labels: list[list[Tensor]] = []
    logits: list[Tensor] = []

    def capture_sample(
        proposals: list[Tensor], annotations: list[DetectionTarget] | None,
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
        sample: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]] = original_sample(proposals, annotations)
        _, _, labels, _ = sample
        sampled_labels.append(labels)
        return sample

    def capture_logits(module: nn.Module, inputs: tuple[Tensor], output: tuple[Tensor, Tensor]) -> None:
        logits.append(output[0])

    # TorchVision 0.26 obtains the sampled labels locally inside RoIHeads.forward.
    # Keep the observation on this instance and restore it even if forward raises.
    heads.select_training_samples = capture_sample
    try:
        with heads.box_predictor.register_forward_hook(capture_logits):
            losses: dict[str, Tensor] = model(images, targets)
    finally:
        if had_instance_method:
            heads.select_training_samples = original_sample
        else:
            del heads.select_training_samples

    if len(sampled_labels) != 1 or len(logits) != 1:
        raise RuntimeError("Expected one native ROI sampling and classification pass")
    labels = torch.cat(sampled_labels[0])
    return losses, crazing_weighted_cross_entropy(logits[0], labels, weight)

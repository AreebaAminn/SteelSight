"""Optional objectives for sampled Faster R-CNN ROI classification targets."""

from collections.abc import Sequence
from math import ceil, isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]

from steelsight.data.detection import CLASS_TO_ID, DetectionTarget

DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT = 1.0
DEFAULT_ROI_FOCAL_GAMMA = 0.0
DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT = 1.0
CRAZING_HARD_NEGATIVE_FRACTION = 0.25
CRAZING_ID = CLASS_TO_ID["crazing"]


def validate_crazing_roi_classification_weight(value: object) -> float:
    """Return a positive finite crazing weight."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError("Crazing ROI classification weight must be positive and finite")
    return float(value)


def validate_roi_focal_gamma(value: object) -> float:
    """Return a nonnegative finite focal exponent."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value < 0:
        raise ValueError("ROI focal gamma must be nonnegative and finite")
    return float(value)


def validate_crazing_hard_negative_weight(value: object) -> float:
    """Return a positive finite multiplier for selected background ROIs."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError("Crazing hard-negative weight must be positive and finite")
    return float(value)


def crazing_hard_negative_indices(logits: Tensor, labels: Tensor, image_roi_counts: Sequence[int]) -> Tensor:
    """Return flat indices of the top ceil(25%) backgrounds per image, with ties in sampled order."""
    scores = logits.detach().softmax(dim=1)[:, CRAZING_ID]
    sections = list(image_roi_counts)
    selected = []
    offset = 0
    for image_scores, image_labels in zip(torch.split(scores, sections), torch.split(labels, sections), strict=True):
        background = (image_labels == 0).nonzero().flatten()
        count = ceil(background.numel() * CRAZING_HARD_NEGATIVE_FRACTION)
        rank = image_scores[background].argsort(descending=True, stable=True)
        selected.append(background[rank[:count]] + offset)
        offset += image_labels.numel()
    return torch.cat(selected)


def roi_classification_loss(
    logits: Tensor, labels: Tensor, weight: float = DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT,
    *, gamma: float = DEFAULT_ROI_FOCAL_GAMMA,
    hard_negative_weight: float = DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT,
    image_roi_counts: Sequence[int] | None = None,
) -> Tensor:
    """Average ROI terms over all samples. Omitted image counts represent one image."""
    weight = validate_crazing_roi_classification_weight(weight)
    gamma = validate_roi_focal_gamma(gamma)
    hard_negative_weight = validate_crazing_hard_negative_weight(hard_negative_weight)
    selected = None
    if hard_negative_weight != DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT:
        indices = crazing_hard_negative_indices(logits, labels, image_roi_counts or (labels.numel(),))
        if indices.numel():
            selected = indices
    if gamma == DEFAULT_ROI_FOCAL_GAMMA and selected is None:
        if weight == DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT:
            return F.cross_entropy(logits, labels)
        class_weights = logits.new_ones(logits.shape[-1])
        class_weights[CRAZING_ID] = weight
        return F.cross_entropy(logits, labels, weight=class_weights, reduction="sum") / labels.numel()

    terms = F.cross_entropy(logits, labels, reduction="none")
    if gamma != DEFAULT_ROI_FOCAL_GAMMA:
        # expm1 retains precision near p_t=1. Avoid a singular power derivative
        # at exactly zero CE for fractional gamma, where focal loss and its gradient are zero.
        zero_ce = terms == 0
        modulation = (-torch.expm1(-terms)).masked_fill(zero_ce, 1).pow(gamma).masked_fill(zero_ce, 0)
        terms = modulation * terms
    if weight != DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT:
        terms = torch.where(labels == CRAZING_ID, terms * weight, terms)
    if selected is not None:
        multipliers = torch.ones_like(terms).index_fill_(0, selected, hard_negative_weight)
        terms = terms * multipliers
    return terms.mean()


def forward_with_roi_classification_loss(
    model: FasterRCNN, images: list[Tensor], targets: list[DetectionTarget], weight: float,
    *, gamma: float = DEFAULT_ROI_FOCAL_GAMMA,
    hard_negative_weight: float = DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT,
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
    labels = sampled_labels[0]
    return losses, roi_classification_loss(
        logits[0], torch.cat(labels), weight, gamma=gamma, hard_negative_weight=hard_negative_weight,
        image_roi_counts=[image_labels.numel() for image_labels in labels],
    )

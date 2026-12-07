"""Shared detection batching and optimizer steps."""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.optim import Optimizer
from torchvision.models.detection import FasterRCNN

from steelsight.data.detection import DetectionSample, DetectionTarget

DetectionBatch = tuple[list[Tensor], list[DetectionTarget]]


def collate_detection(samples: Sequence[DetectionSample]) -> DetectionBatch:
    """Keep each image and its variable-length boxes in separate batch entries."""
    return [image for image, _ in samples], [target for _, target in samples]


def train_batch(
    model: FasterRCNN, optimizer: Optimizer, batch: DetectionBatch, device: torch.device
) -> tuple[dict[str, Tensor], Tensor]:
    """Update the detector once and return detached losses and their sum."""
    images, targets = batch
    optimizer.zero_grad(set_to_none=True)
    images = [image.to(device) for image in images]
    targets = [{name: value.to(device) for name, value in target.items()} for target in targets]
    losses: dict[str, Tensor] = model(images, targets)
    total = torch.stack(tuple(losses.values())).sum()
    if not torch.isfinite(total).item():
        raise RuntimeError(f"Training loss is not finite ({total.item()})")
    total.backward()
    optimizer.step()
    return {name: loss.detach() for name, loss in losses.items()}, total.detach()

"""Construct the SteelSight Faster R-CNN detector for training or checkpoint loading."""

from collections.abc import Mapping

from torch.nn import BatchNorm2d
from torchvision.models.detection import (
    FasterRCNN,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

from steelsight.data.detection import NUM_CLASSES

WEIGHTS = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
TRAINABLE_BACKBONE_LAYERS = 1
MAX_TRAINABLE_BACKBONE_STAGES = 6
ARCHITECTURE = "fasterrcnn_mobilenet_v3_large_320_fpn"
DEFAULT_INPUT_RESOLUTION = 320
DEFAULT_MAX_INPUT_SIZE = 640


def checkpoint_input_resolution(metadata: Mapping[str, object]) -> int:
    """Read the short-side target, using the factory default for legacy checkpoints."""
    settings = metadata.get("configuration")
    size = settings.get("input_resolution", DEFAULT_INPUT_RESOLUTION) if isinstance(settings, dict) else DEFAULT_INPUT_RESOLUTION
    if type(size) is not int or size < 1:
        raise ValueError("Checkpoint input resolution must be a positive integer")
    return size


def configure_input_resolution(model: FasterRCNN, size: int) -> None:
    """Set the short-side target and allow a square image to reach that size."""
    model.transform.min_size = (size,)
    model.transform.max_size = max(DEFAULT_MAX_INPUT_SIZE, size)


def build_detector(
    *, pretrained: bool = True, trainable_backbone_stages: int = TRAINABLE_BACKBONE_LAYERS
) -> FasterRCNN:
    """Initialize with COCO weights for training or prepare to load a full checkpoint."""
    if not pretrained:
        model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=None, weights_backbone=None, num_classes=NUM_CLASSES
        )
        # TorchVision selects ordinary batch norm without pretrained weights. The
        # SteelSight checkpoint was trained with frozen batch norm in this backbone.
        for module in model.backbone.modules():
            for name, child in module.named_children():
                if isinstance(child, BatchNorm2d):
                    setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
        return model

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=WEIGHTS, trainable_backbone_layers=trainable_backbone_stages
    )
    input_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(input_features, NUM_CLASSES)
    return model


def freeze_mobile_backbone(model: FasterRCNN, trainable_stages: int) -> None:
    """Apply TorchVision's MobileNet stage boundaries to a restored detector."""
    blocks = list(model.backbone.body.children())
    starts = [0, *(index for index, block in enumerate(blocks) if getattr(block, "_is_cn", False)), len(blocks) - 1]
    first_trainable = starts[-trainable_stages] if trainable_stages else len(blocks)
    for index, block in enumerate(blocks):
        block.requires_grad_(index >= first_trainable)

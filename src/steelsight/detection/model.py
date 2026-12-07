"""Construct the pretrained SteelSight Faster R-CNN detector."""

from torchvision.models.detection import (
    FasterRCNN,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from steelsight.data.detection import NUM_CLASSES

WEIGHTS = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
TRAINABLE_BACKBONE_LAYERS = 1


def build_detector() -> FasterRCNN:
    """Load the COCO detector and replace its box predictor for six defects and background."""
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=WEIGHTS, trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS
    )
    input_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(input_features, NUM_CLASSES)
    return model

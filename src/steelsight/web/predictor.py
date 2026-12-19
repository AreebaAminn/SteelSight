"""Restore the frozen detector once and inspect uploaded images in memory."""

from base64 import b64encode
from collections import Counter
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import torch
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]
from torchvision.transforms.functional import pil_to_tensor  # type: ignore[import-untyped]

from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
from steelsight.detection.evaluate import load_checkpoint
from steelsight.detection.frozen_release import (
    SPEC_PATH,
    load_frozen_specification,
    verify_artifacts,
    verify_detector,
)
from steelsight.web.images import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_BYTES,
    decode_upload,
)
from steelsight.web.schemas import (
    ID_TO_CLASS,
    ClassCount,
    DefectClass,
    Detection,
    DeviceName,
    IndependentEvaluation,
    ModelIdentity,
    ModelInfo,
    PredictionResponse,
    UploadLimits,
)


class ModelUnavailable(RuntimeError):
    """A model initialization failure with a safe public explanation."""


def choose_device(mode: str) -> DeviceName:
    """Use the requested device or choose CUDA when it is available."""
    if mode == "cpu":
        return "cpu"
    if mode not in ("auto", "cuda"):
        raise ModelUnavailable("Model device configuration must be auto, cuda or cpu.")
    if torch.cuda.is_available():
        return "cuda"
    if mode == "cuda":
        raise ModelUnavailable("CUDA was requested but is unavailable. Use CPU mode or restore CUDA support.")
    return "cpu"


def model_information(spec: dict[str, Any]) -> ModelInfo:
    """Publish frozen settings and the recorded independent test evidence."""
    inference = spec["inference"]
    # Independently measured and documented in docs/research/milestone-19-results.md.
    # These reference values are attached to the verified Milestone 18 selection.
    return ModelInfo(
        model=ModelIdentity(
            name="Faster R-CNN MobileNetV3-Large FPN", architecture=spec["architecture"],
            epoch=spec["checkpoint"]["selected_epoch"], checkpoint_sha256=spec["checkpoint"]["sha256"],
        ),
        classes=tuple(DefectClass(class_id=index, class_name=name) for name, index in CLASS_TO_ID.items()),
        input_resolution=inference["input_resolution"], native_score_floor=inference["native_score_floor"],
        native_nms_iou=inference["native_nms_iou"], detection_cap=inference["detections_per_image"],
        confidence_threshold=inference["application_confidence"],
        evaluation=IndependentEvaluation(
            dataset="NEU-DET", test_images=270, ap50=0.7335720402839447, ap75=0.33520998773453037,
            map50_95=0.37137770148802124, confidence_threshold=0.30, match_iou=0.50,
            precision=0.5493895671476138, recall=0.7819905213270142,
        ),
        upload_limits=UploadLimits(max_bytes=MAX_UPLOAD_BYTES, max_pixels=MAX_IMAGE_PIXELS, max_side=MAX_IMAGE_SIDE),
        limits=(
            "Scores are detector confidence values with no established probability calibration.",
            "Crazing localization is particularly weak, especially for non-wide defects.",
            "Independent test results describe NEU-DET. Industrial performance on other images remains unestablished.",
            "Human review is required. This research tool has no industrial quality-control certification.",
        ),
    )


def serialize_predictions(prediction: DetectionTarget, info: ModelInfo) -> tuple[Detection, ...]:
    """Validate native outputs and apply the inclusive application cutoff."""
    boxes, labels, scores = prediction["boxes"], prediction["labels"], prediction["scores"]
    if (
        boxes.shape != (scores.numel(), 4) or labels.shape != scores.shape or scores.ndim != 1
        or labels.dtype != torch.int64 or len(scores) > info.detection_cap
        or not torch.isfinite(boxes).all().item()
        or not ((scores > info.native_score_floor) & (scores <= 1)).all().item()
        or not set(labels.tolist()) <= ID_TO_CLASS.keys()
    ):
        raise ValueError("Unexpected native detector output")
    order = scores.argsort(descending=True, stable=True)
    keep = order[scores[order] >= info.confidence_threshold]
    return tuple(
        Detection(class_id=label, class_name=ID_TO_CLASS[label], confidence=score, bbox_xyxy=tuple(box))
        for label, score, box in zip(labels[keep].tolist(), scores[keep].tolist(), boxes[keep].tolist(), strict=True)
    )


class InspectionService:
    """Hold one restored model and serialize GPU/CPU forward passes."""

    def __init__(self, model: FasterRCNN, device: DeviceName, info: ModelInfo) -> None:
        self.model = model
        self.device = device
        self.info = info
        self._lock = Lock()

    def predict(self, data: bytes) -> PredictionResponse:
        with decode_upload(data) as image:
            width, height = image.size
            pixels = pil_to_tensor(image).to(dtype=torch.float32).div_(255)
            with self._lock, torch.inference_mode():
                if self.device == "cuda":
                    torch.cuda.synchronize()
                started = perf_counter()
                raw, = self.model([pixels.to(self.device)])
                prediction = {name: value.cpu() for name, value in raw.items()}
                if self.device == "cuda":
                    torch.cuda.synchronize()
                inference_ms = 1000 * (perf_counter() - started)
            detections = serialize_predictions(prediction, self.info)
            counts = Counter(detection.class_id for detection in detections)
            # Retain original displayed pixels and remove source metadata from the preview.
            image.info.clear()
            preview = BytesIO()
            image.save(preview, format="PNG", compress_level=1)
            return PredictionResponse(
                width=width, height=height, model=self.info.model, confidence_threshold=self.info.confidence_threshold,
                detections=detections, class_counts=tuple(
                    ClassCount(class_id=item.class_id, class_name=item.class_name, count=counts[item.class_id])
                    for item in self.info.classes
                ), detection_count=len(detections), inference_ms=inference_ms,
                preview_png_base64=b64encode(preview.getvalue()).decode("ascii"),
            )


def load_service(root: Path, device_mode: str = "auto") -> InspectionService:
    """Restore and verify the frozen candidate without opening dataset samples."""
    spec, _ = load_frozen_specification(root / SPEC_PATH)
    checkpoint, _ = verify_artifacts(spec, root)
    device = choose_device(device_mode)
    model, provenance = load_checkpoint(checkpoint, spec["dataset"]["manifest_sha256"], torch.device(device))
    verify_detector(model, provenance, spec)
    return InspectionService(model, device, model_information(spec))

"""Validated public inspection API contracts."""

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from steelsight.data.detection import CLASS_TO_ID

UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Coordinate = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]
DeviceName = Literal["cuda", "cpu"]
ID_TO_CLASS = {value: name for name, value in CLASS_TO_ID.items()}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelIdentity(Contract):
    name: str
    architecture: str
    epoch: Annotated[int, Field(gt=0)]
    checkpoint_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class HealthResponse(Contract):
    status: Literal["ready", "unavailable"]
    device: DeviceName | None = None
    message: str | None = None


class DefectClass(Contract):
    class_id: Annotated[int, Field(ge=1, le=6)]
    class_name: str

    @model_validator(mode="after")
    def check_class_mapping(self) -> Self:
        if ID_TO_CLASS.get(self.class_id) != self.class_name:
            raise ValueError("Unexpected defect class mapping")
        return self


class ClassCount(DefectClass):
    count: Count


class Detection(DefectClass):
    confidence: UnitScore
    bbox_xyxy: tuple[Coordinate, Coordinate, Coordinate, Coordinate]

    @model_validator(mode="after")
    def check_box(self) -> Self:
        xmin, ymin, xmax, ymax = self.bbox_xyxy
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("Detection boxes must have positive area")
        return self


class IndependentEvaluation(Contract):
    dataset: str
    test_images: Annotated[int, Field(gt=0)]
    ap50: UnitScore
    ap75: UnitScore
    map50_95: UnitScore
    confidence_threshold: UnitScore
    match_iou: UnitScore
    precision: UnitScore
    recall: UnitScore


class UploadLimits(Contract):
    max_bytes: Annotated[int, Field(gt=0)]
    max_pixels: Annotated[int, Field(gt=0)]
    max_side: Annotated[int, Field(gt=0)]


class ModelInfo(Contract):
    model: ModelIdentity
    classes: tuple[DefectClass, ...]
    input_resolution: Annotated[int, Field(gt=0)]
    native_score_floor: UnitScore
    native_nms_iou: UnitScore
    detection_cap: Annotated[int, Field(gt=0)]
    confidence_threshold: UnitScore
    evaluation: IndependentEvaluation
    upload_limits: UploadLimits
    limits: tuple[str, ...]


class PredictionResponse(Contract):
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    model: ModelIdentity
    confidence_threshold: UnitScore
    detections: tuple[Detection, ...]
    class_counts: tuple[ClassCount, ...]
    detection_count: Count
    inference_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    preview_png_base64: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def check_results(self) -> Self:
        if self.detection_count != len(self.detections) or self.detection_count > 100:
            raise ValueError("Invalid detection count")
        counts = Counter(detection.class_id for detection in self.detections)
        if tuple(item.class_id for item in self.class_counts) != tuple(ID_TO_CLASS):
            raise ValueError("Expected all six class counts in canonical order")
        if any(item.count != counts[item.class_id] for item in self.class_counts):
            raise ValueError("Detection counts do not match predictions")
        for detection in self.detections:
            # Native floating-point resize inversion can round an edge slightly beyond the image.
            if detection.bbox_xyxy[2] > self.width + 0.001 or detection.bbox_xyxy[3] > self.height + 0.001:
                raise ValueError("Detection box is outside the displayed image")
            if detection.confidence < self.confidence_threshold:
                raise ValueError("Detection is below the application threshold")
        return self

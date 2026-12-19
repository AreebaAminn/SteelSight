"""CPU-only application tests using generated images and a fixed detector."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch

from PIL import Image

try:
    import torch
    from fastapi.testclient import TestClient
    from pydantic import ValidationError
    from torch import Tensor, nn
    from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]

    from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
    from steelsight.detection.frozen_release import load_frozen_specification
    from steelsight.web import diagnose, predictor
    from steelsight.web.app import create_app
    from steelsight.web.images import UploadError, decode_upload
    from steelsight.web.predictor import InspectionService, ModelUnavailable
    from steelsight.web.schemas import Detection, PredictionResponse
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy", "pycocotools", "fastapi", "pydantic", "httpx"}:
        raise
    raise SkipTest("Web tests require detection, train, web and web-test extras") from error

ROOT = Path(__file__).resolve().parents[1]


def image_bytes(format_name: str = "PNG", *, orientation: int | None = None) -> bytes:
    """Generate a grayscale 20x10 fixture without dataset access."""
    with Image.new("L", (20, 10), 127) as image:
        buffer = BytesIO()
        if orientation is not None:
            exif = image.getexif()
            exif[274] = orientation
            image.save(buffer, format=format_name, exif=exif)
        else:
            image.save(buffer, format=format_name)
        return buffer.getvalue()


class FixedDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.empty = False

    def forward(self, images: list[Tensor]) -> list[DetectionTarget]:
        image, = images
        if not torch.is_inference_mode_enabled() or self.training:
            raise AssertionError("Expected inference-only evaluation")
        if image.dtype != torch.float32 or image.shape != (3, 10, 20):
            raise AssertionError("Unexpected preprocessing")
        if not torch.allclose(image, torch.full_like(image, 127 / 255)):
            raise AssertionError("Unexpected normalization")
        self.calls += 1
        return [{
            "boxes": torch.tensor([[2., 3., 9., 7.], [0., 0., 20., 10.], [4., 2., 8., 4.]]),
            "labels": torch.tensor([1, 6, 2]),
            "scores": torch.tensor([.30, .9, .29]),
        }] if not self.empty else [{
            "boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64), "scores": torch.empty(0),
        }]


class UploadTests(TestCase):
    def test_grayscale_and_exif_orientation(self) -> None:
        with decode_upload(image_bytes()) as image:
            self.assertEqual((image.mode, image.size), ("RGB", (20, 10)))
            self.assertEqual(image.getpixel((0, 0)), (127, 127, 127))
        with decode_upload(image_bytes("JPEG", orientation=6)) as image:
            self.assertEqual((image.mode, image.size), ("RGB", (10, 20)))

    def test_bytes_format_and_decoded_limits(self) -> None:
        for data in (b"", b"corrupt", image_bytes("GIF"), image_bytes()[:30]):
            with self.subTest(data=data[:10]), self.assertRaises(UploadError):
                decode_upload(data)
        with patch("steelsight.web.images.MAX_UPLOAD_BYTES", 4), self.assertRaises(UploadError) as size:
            decode_upload(image_bytes())
        self.assertEqual(size.exception.status_code, 413)
        with patch("steelsight.web.images.MAX_IMAGE_PIXELS", 100), self.assertRaises(UploadError) as pixels:
            decode_upload(image_bytes())
        self.assertEqual(pixels.exception.status_code, 413)
        with patch("steelsight.web.images.MAX_IMAGE_SIDE", 15), self.assertRaises(UploadError):
            decode_upload(image_bytes())


class ApplicationTests(TestCase):
    def setUp(self) -> None:
        self.spec, _ = load_frozen_specification(ROOT / "docs/release-candidate.json")
        self.info = predictor.model_information(self.spec)
        self.detector = FixedDetector().eval()
        self.service = InspectionService(cast(FasterRCNN, self.detector), "cpu", self.info)

    def test_api_contract_coordinates_threshold_mapping_and_single_load(self) -> None:
        factory = Mock(return_value=self.service)
        with TestClient(create_app(factory)) as client:
            self.assertEqual(client.get("/api/health").json()["status"], "ready")
            model = client.get("/api/model").json()
            self.assertEqual(model["native_nms_iou"], .5)
            self.assertEqual(model["confidence_threshold"], .3)
            self.assertEqual({row["class_name"]: row["class_id"] for row in model["classes"]}, CLASS_TO_ID)
            self.assertNotIn("artifacts/", str(model))
            response = client.post("/api/predict", content=image_bytes(), headers={"Content-Type": "image/png"})
            self.assertEqual(response.status_code, 200, response.text)
            result = PredictionResponse.model_validate(response.json())
            self.assertEqual((result.width, result.height, result.detection_count), (20, 10, 2))
            self.assertEqual([d.class_name for d in result.detections], ["scratches", "crazing"])
            self.assertEqual(result.detections[0].bbox_xyxy, (0., 0., 20., 10.))
            self.assertEqual(result.detections[1].bbox_xyxy, (2., 3., 9., 7.))
            self.assertAlmostEqual(result.detections[1].confidence, .3)
            self.assertEqual([item.count for item in result.class_counts], [1, 0, 0, 0, 0, 1])
            with Image.open(BytesIO(b64decode(result.preview_png_base64))) as preview:
                self.assertEqual((preview.size, preview.mode), ((20, 10), "RGB"))
                self.assertEqual(preview.getpixel((0, 0)), (127, 127, 127))
            self.assertGreaterEqual(result.inference_ms, 0.)
            self.detector.empty = True
            empty = client.post("/api/predict", content=image_bytes()).json()
            self.assertEqual(empty["detections"], [])
            self.assertEqual(empty["detection_count"], 0)
            self.assertEqual(sum(item["count"] for item in empty["class_counts"]), 0)
        factory.assert_called_once()
        self.assertEqual(self.detector.calls, 2)

    def test_client_errors_and_safe_prediction_failure(self) -> None:
        with TestClient(create_app(lambda: self.service)) as client:
            self.assertEqual(client.post("/api/predict", content=b"x", headers={"Content-Type": "image/gif"}).status_code, 415)
            self.assertEqual(client.post("/api/predict", content=b"junk").status_code, 415)
            with patch("steelsight.web.app.MAX_UPLOAD_BYTES", 4):
                self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 413)
                self.assertEqual(client.post("/api/predict", content=iter([b"123", b"456"])).status_code, 413)
            with patch.object(self.service, "predict", side_effect=RuntimeError("private/path")):
                with self.assertLogs("steelsight.web.app", level="ERROR"):
                    failure = client.post("/api/predict", content=image_bytes())
                self.assertEqual(failure.status_code, 500)
                self.assertNotIn("private/path", failure.text)

    def test_frozen_verification_and_unavailable_model(self) -> None:
        with (
            patch.object(predictor, "verify_artifacts", side_effect=ValueError("private hash mismatch")) as verify,
            patch.object(predictor, "load_checkpoint") as load,
        ):
            with (
                self.assertLogs("steelsight.web.app", level="ERROR"),
                TestClient(create_app(lambda: predictor.load_service(ROOT, "cpu"))) as client,
            ):
                self.assertEqual(client.get("/api/health").json()["status"], "unavailable")
                self.assertEqual(client.get("/api/model").status_code, 503)
                self.assertNotIn("private", client.post("/api/predict", content=image_bytes()).text)
            verify.assert_called_once()
            load.assert_not_called()
        with (
            patch.object(predictor, "verify_artifacts", return_value=(Path("fixture.pt"), Path("manifest.json"))),
            patch.object(predictor, "load_checkpoint", return_value=(self.detector, {})) as load,
            patch.object(predictor, "verify_detector") as verify_detector,
        ):
            restored = predictor.load_service(ROOT, "cpu")
            self.assertIs(restored.model, self.detector)
            load.assert_called_once_with(Path("fixture.pt"), self.spec["dataset"]["manifest_sha256"], torch.device("cpu"))
            verify_detector.assert_called_once_with(self.detector, {}, self.spec)

    def test_missing_checkpoint_health_is_safe(self) -> None:
        factory = Mock(side_effect=FileNotFoundError("private/path/best.pt"))
        with self.assertLogs("steelsight.web.app", level="ERROR"), TestClient(create_app(factory)) as client:
            response = client.get("/api/health").json()
            self.assertEqual(response["status"], "unavailable")
            self.assertIn("missing", response["message"])
            self.assertNotIn("private/path", response["message"])
            self.assertEqual(client.get("/api/model").status_code, 503)

    def test_device_fallback_and_explicit_cuda_failure(self) -> None:
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(predictor.choose_device("auto"), "cpu")
            with self.assertRaises(ModelUnavailable):
                predictor.choose_device("cuda")

    def test_response_rejects_invalid_mapping_and_coordinates(self) -> None:
        for label, box in (("patches", (0., 0., 1., 1.)), ("crazing", (2., 0., 1., 1.))):
            with self.assertRaises(ValidationError):
                Detection(class_id=1, class_name=label, confidence=.8, bbox_xyxy=box)
        response = self.service.predict(image_bytes()).model_dump()
        response["width"] = 5
        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate(response)

    def test_diagnostic_reports_native_predictions_before_application_cutoff(self) -> None:
        with patch.object(self.detector, "transform", SimpleNamespace(min_size=(640,), max_size=640), create=True):
            report = diagnose.diagnose_image(self.service, image_bytes())
            self.assertIn("20 x 10 px", report)
            self.assertIn("min_size=(640,), max_size=640 px", report)
            self.assertIn("Total native predictions (score > 0.05): 3", report)
            self.assertIn("Remaining at application cutoff (score >= 0.30): 2", report)
            self.assertLess(report.index("scratches:"), report.index("crazing:"))
            self.assertLess(report.index("crazing:"), report.index("inclusion:"))
            self.assertEqual(self.detector.calls, 1)
            self.detector.empty = True
            self.assertIn("No native predictions.", diagnose.diagnose_image(self.service, image_bytes()))

    def test_diagnostic_limits_ranking_to_ten_and_preserves_score_ties(self) -> None:
        native = {
            "boxes": torch.tensor([[0., 0., 1., 1.]] * 12),
            "labels": torch.tensor([2, 1] + [3] * 10),
            "scores": torch.tensor([.25] * 12),
        }
        with (
            patch.object(self.detector, "transform", SimpleNamespace(min_size=(640,), max_size=640), create=True),
            patch.object(self.detector, "forward", return_value=[native]),
        ):
            report = diagnose.diagnose_image(self.service, image_bytes())
        self.assertIn("Total native predictions (score > 0.05): 12", report)
        self.assertIn("Remaining at application cutoff (score >= 0.30): 0", report)
        self.assertLess(report.index("inclusion:"), report.index("crazing:"))
        self.assertEqual(sum(line.startswith("  ") for line in report.splitlines()), 10)

    def test_diagnostic_rejects_dataset_paths_before_loading_or_reading(self) -> None:
        with (
            patch.dict("os.environ", {"STEELSIGHT_ROOT": str(ROOT)}),
            patch.object(diagnose, "load_service") as load,
            patch.object(Path, "open") as open_file,
        ):
            self.assertEqual(diagnose.main([str(ROOT / "data" / "fixture.jpg")]), 1)
            open_file.assert_not_called()
            load.assert_not_called()

    def test_cors_is_limited_to_local_frontend(self) -> None:
        with TestClient(create_app(lambda: self.service)) as client:
            for origin, allowed in (("http://127.0.0.1:5173", True), ("https://unknown.example", False)):
                response = client.options("/api/predict", headers={
                    "Origin": origin, "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type",
                })
                self.assertEqual(response.headers.get("access-control-allow-origin") == origin, allowed)

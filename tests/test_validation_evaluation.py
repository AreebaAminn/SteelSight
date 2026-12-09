"""Exercise detailed COCO metrics, checkpoint loading, and the visual review on CPU."""

import csv
import json
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

from PIL import Image

try:
    import torch
    from torch import Tensor, nn
    from torchvision.ops.misc import FrozenBatchNorm2d

    from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
    from steelsight.detection.evaluate import EvaluationConfig, load_checkpoint, run_evaluation
    from steelsight.detection.evaluation import CocoBoxEvaluator
    from steelsight.detection.model import ARCHITECTURE, build_detector
    from steelsight.detection.review import compare_image, select_examples
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Validation evaluation tests require the detection extra") from error

if find_spec("pycocotools") is None or find_spec("matplotlib") is None:
    raise SkipTest("Validation evaluation tests require the train extra")


def _target() -> DetectionTarget:
    return {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": torch.tensor([1])}


def _prediction(width: float = 10.0) -> DetectionTarget:
    return {
        "boxes": torch.tensor([[0.0, 0.0, width, 10.0]]),
        "labels": torch.tensor([1]),
        "scores": torch.tensor([0.9]),
    }


class DetailedMetricsTests(TestCase):
    def test_per_class_ap_uses_coco_thresholds_and_excludes_absent_classes(self) -> None:
        evaluator = CocoBoxEvaluator()
        target = {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 20.0, 10.0]]),
            "labels": torch.tensor([1, 2]),
        }
        prediction = {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 17.3, 10.0]]),
            "labels": torch.tensor([1, 2]),
            "scores": torch.tensor([0.8, 0.9]),
        }
        evaluator.add((20, 10), target, prediction)

        results = evaluator.compute_details()

        self.assertEqual([row.class_name for row in results.per_class], list(CLASS_TO_ID))
        self.assertEqual(results.objects, 2)
        self.assertAlmostEqual(results.overall.map_50, 1.0)
        self.assertAlmostEqual(results.map_75, 0.5)
        self.assertAlmostEqual(results.overall.map_50_95, 0.75)
        self.assertAlmostEqual(results.per_class[0].ap_50_95, 1.0)
        self.assertAlmostEqual(results.per_class[1].ap_50_95, 0.5)
        self.assertIsNone(results.per_class[2].ap_50_95)
        self.assertEqual(results.per_class[2].objects, 0)


class VisualReviewTests(TestCase):
    def test_matches_by_class_and_score_and_counts_duplicates_once(self) -> None:
        target = {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 20.0, 10.0]]),
            "labels": torch.tensor([1, 2]),
        }
        prediction = {
            "boxes": target["boxes"][[0, 1, 0, 1]],
            "labels": torch.tensor([1, 1, 1, 2]),
            "scores": torch.tensor([0.6, 0.8, 0.9, 0.49]),
        }

        review = compare_image("sample.jpg", target, prediction, 0.5)

        self.assertEqual([(match.target, match.prediction, match.iou) for match in review.matches], [(0, 0, 1.0)])
        self.assertEqual(review.missed, (1,))
        self.assertEqual(review.false_positives, (1, 2))

    def test_selects_good_missed_false_positive_and_loose_examples(self) -> None:
        empty = {name: value[:0] for name, value in _prediction().items()}
        wrong_label = {**_prediction(), "labels": torch.tensor([2])}
        reviews = [
            compare_image("good.jpg", _target(), _prediction(), 0.5),
            compare_image("miss.jpg", _target(), empty, 0.5),
            compare_image("false.jpg", _target(), wrong_label, 0.5),
            compare_image("loose.jpg", _target(), _prediction(6.5), 0.5),
        ]

        examples = select_examples(reviews, per_kind=1)

        self.assertEqual({example.kind: example.review.filename for example in examples}, {
            "good": "good.jpg", "missed": "miss.jpg", "false-positive": "false.jpg", "localization": "loose.jpg",
        })


class CheckpointTests(TestCase):
    def test_inference_factory_disables_downloads_and_restores_frozen_norm_modules(self) -> None:
        original = SimpleNamespace(backbone=nn.Sequential(nn.BatchNorm2d(4)))

        with patch(
            "steelsight.detection.model.fasterrcnn_mobilenet_v3_large_320_fpn", return_value=original
        ) as factory:
            model = build_detector(pretrained=False)

        factory.assert_called_once_with(weights=None, weights_backbone=None, num_classes=7)
        self.assertIsInstance(model.backbone[0], FrozenBatchNorm2d)

    def test_loaded_state_is_read_only_and_wrong_manifest_is_rejected(self) -> None:
        source = nn.Linear(1, 1)
        destination = nn.Linear(1, 1)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            torch.save({
                "format_version": 1,
                "epoch": 10,
                "metadata": {
                    "architecture": ARCHITECTURE,
                    "class_to_id": {"background": 0, **CLASS_TO_ID},
                    "manifest_sha256": "expected-hash",
                    "evaluation_split": "validation",
                },
                "model_state_dict": source.state_dict(),
            }, path)
            original = path.read_bytes()
            with patch("steelsight.detection.evaluate.build_detector", return_value=destination) as factory:
                with self.assertRaisesRegex(ValueError, "manifest SHA-256 differs"):
                    load_checkpoint(path, "other-hash", torch.device("cpu"))
                factory.assert_not_called()
                _, details = load_checkpoint(path, "expected-hash", torch.device("cpu"))
            self.assertEqual(path.read_bytes(), original)

        factory.assert_called_once_with(pretrained=False)
        torch.testing.assert_close(source.weight, destination.weight)
        self.assertFalse(destination.training)
        self.assertEqual(details["epoch"], 10)
        self.assertEqual(details["sha256"], sha256(original).hexdigest())
        self.assertEqual(details["input_resolution"], 320)

    def test_rebuilds_detector_with_checkpoint_resolution(self) -> None:
        model = nn.Linear(1, 1)
        model.transform = SimpleNamespace(min_size=(320,), max_size=640)
        metadata = {
            "architecture": ARCHITECTURE, "class_to_id": {"background": 0, **CLASS_TO_ID},
            "manifest_sha256": "fixture-hash", "evaluation_split": "validation",
            "configuration": {"input_resolution": 640},
        }
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            torch.save({"format_version": 1, "metadata": metadata, "model_state_dict": model.state_dict()}, path)
            with patch("steelsight.detection.evaluate.build_detector", return_value=model):
                restored, details = load_checkpoint(path, "fixture-hash", torch.device("cpu"))
                self.assertEqual(restored.transform.min_size, (640,))
                self.assertEqual((details["input_resolution"], details["max_input_size"]), (640, 640))
                metadata["configuration"]["input_resolution"] = 0
                torch.save({"format_version": 1, "metadata": metadata, "model_state_dict": model.state_dict()}, path)
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    load_checkpoint(path, "fixture-hash", torch.device("cpu"))


class TinyDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100)

    def forward(self, images: list[Tensor]) -> list[DetectionTarget]:
        if self.training or torch.is_grad_enabled():
            raise AssertionError("Validation requires inference mode")
        return [_prediction() for _ in images]


class ValidationRunTests(TestCase):
    def test_run_opens_only_validation_and_visual_threshold_does_not_change_ap(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            images = dataset / "IMAGES"
            annotations = dataset / "ANNOTATIONS"
            images.mkdir(parents=True)
            annotations.mkdir()
            with Image.new("L", (10, 10), 64) as image:
                image.save(images / "validated.jpg")
            (annotations / "validated.xml").write_text(
                "<annotation><filename>validated.jpg</filename><size><width>10</width><height>10</height></size>"
                "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax>"
                "<ymax>10</ymax></bndbox></object></annotation>", encoding="utf-8",
            )
            manifest = root / "seed-42.json"
            manifest.write_text(json.dumps({
                "splits": {"train": ["absent-train.jpg"], "validation": ["validated.jpg"], "test": ["absent-test.jpg"]}
            }), encoding="utf-8")
            output = root / "review"
            config = EvaluationConfig(
                root / "best.pt", dataset, manifest, output, device="cpu", score_threshold=0.95,
                compare_to=root / "original.pt",
            )
            with (
                patch("steelsight.detection.evaluate.load_checkpoint", side_effect=[
                    (TinyDetector(), {"epoch": 20}), (TinyDetector(), {"epoch": 10}),
                ]) as load,
                redirect_stdout(StringIO()),
            ):
                results = run_evaluation(config)

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            with (output / "summary.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(summary["split"], "validation")
            self.assertEqual(results.overall.images, 1)
            self.assertAlmostEqual(results.overall.map_50_95, 1.0)
            self.assertEqual(rows[0]["class_name"], "overall")
            self.assertEqual(len(rows), 7)
            self.assertEqual([call.args[0] for call in load.call_args_list], [root / "best.pt", root / "original.pt"])
            self.assertEqual(summary["comparison"]["original_checkpoint"]["epoch"], 10)
            self.assertEqual(summary["comparison"]["metrics"][0]["delta_ap_75"], 0.0)
            self.assertTrue((output / "comparison.csv").is_file())
            self.assertEqual(summary["visual_review"]["missed_boxes"], 1)
            example, = summary["visual_review"]["examples"]
            self.assertEqual(example["kind"], "missed")
            self.assertEqual(example["image"], "validated.jpg")
            with Image.open(output / example["plot"]) as plot:
                self.assertEqual(plot.format, "PNG")

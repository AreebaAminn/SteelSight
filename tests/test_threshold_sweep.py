"""Exercise score-prefix matching, validation-only inference, and report artifacts."""

import csv
import json
from contextlib import redirect_stdout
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

    from steelsight.data.detection import DetectionTarget
    from steelsight.detection.operating_points import OperatingPoint, ThresholdSweep, best_operating_point
    from steelsight.detection.sweep import SweepConfig, run_sweep
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Threshold tests require the detection extra") from error


def _row(sweep: ThresholdSweep, confidence: float, iou: float = 0.5, name: str = "overall") -> OperatingPoint:
    return next(
        row for row in sweep.rows() if row.confidence == confidence and row.iou == iou and row.class_name == name
    )


class ThresholdMetricsTests(TestCase):
    def setUp(self) -> None:
        target = {
            "boxes": torch.tensor([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]]),
            "labels": torch.tensor([1, 2, 1, 3]),
        }
        prediction = {
            "boxes": torch.tensor([
                [40, 0, 50, 10], [0, 0, 10, 10], [20, 0, 30, 10], [20, 0, 24, 10],
                [60, 0, 64, 10], [80, 0, 90, 10], [0, 0, 6.5, 10],
            ]),
            "labels": torch.tensor([1, 1, 3, 2, 1, 3, 1]),
            "scores": torch.tensor([0.25, 0.85, 0.75, 0.70, 0.65, 0.60, 0.90]),
        }
        self.sweep = ThresholdSweep()
        self.sweep.add(target, prediction)

    def test_metrics_and_exclusive_false_positive_types(self) -> None:
        row = _row(self.sweep, 0.50)

        self.assertEqual((row.tp, row.fp, row.fn), (1, 5, 3))
        self.assertAlmostEqual(row.precision, 1 / 6)
        self.assertEqual(row.recall, 0.25)
        self.assertEqual(row.f1, 0.2)
        self.assertEqual(
            (row.fp_duplicate, row.fp_class_confusion, row.fp_localization,
             row.fp_class_and_localization, row.fp_background),
            (1, 1, 1, 1, 1),
        )
        self.assertEqual(self.sweep.confusions[0.5, 0.5, 2, 3], 1)
        self.assertEqual((row.fn_recoverable_at_floor, row.fn_unmatched_at_floor), (1, 2))
        self.assertEqual((_row(self.sweep, 0.50, name="patches").fp, _row(self.sweep, 0.50, name="inclusion").fn), (2, 1))

    def test_inclusive_cutoff_and_highest_cutoff_tie_break(self) -> None:
        with_cutoff = _row(self.sweep, 0.25)
        self.assertEqual((with_cutoff.tp, with_cutoff.fp, with_cutoff.fn), (2, 5, 2))
        self.assertEqual(_row(self.sweep, 0.30).tp, 1)
        self.assertEqual(best_operating_point([_row(self.sweep, 0.50), _row(self.sweep, 0.55)]).confidence, 0.55)

    def test_stricter_iou_rematches_the_lower_scoring_tighter_box(self) -> None:
        loose = _row(self.sweep, 0.50)
        tight = _row(self.sweep, 0.50, iou=0.75)

        self.assertEqual(loose.loose_matches, 1)
        self.assertAlmostEqual(loose.median_matched_iou, 0.65)
        self.assertEqual(tight.tp, 1)
        self.assertEqual(tight.median_matched_iou, 1.0)
        self.assertEqual(tight.fp_duplicate, 0)
        self.assertEqual(tight.fp_localization, 2)

    def test_empty_prediction_operating_point(self) -> None:
        row = _row(self.sweep, 0.95)

        self.assertEqual((row.tp, row.fp, row.fn), (0, 0, 4))
        self.assertEqual((row.precision, row.recall, row.f1), (0.0, 0.0, 0.0))
        self.assertIsNone(row.median_matched_iou)


class TinyDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100)
        self.images_seen = 0

    def forward(self, images: list[Tensor]) -> list[DetectionTarget]:
        if self.training or torch.is_grad_enabled():
            raise AssertionError("Threshold sweep requires inference mode")
        self.images_seen += len(images)
        return [
            {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
             "labels": torch.tensor([1]), "scores": torch.tensor([0.6])}
            for _ in images
        ]


class SweepRunTests(TestCase):
    def test_validation_only_single_inference_and_all_report_rows(self) -> None:
        if find_spec("matplotlib") is None:
            self.skipTest("Sweep plotting requires the train extra")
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
            output = root / "sweep"
            model = TinyDetector()
            config = SweepConfig(root / "best.pt", dataset, manifest, output, device="cpu")
            with (
                patch("steelsight.detection.sweep.load_checkpoint", return_value=(model, {"epoch": 10})),
                redirect_stdout(StringIO()),
            ):
                best = run_sweep(config)

            self.assertEqual(model.images_seen, 1)
            self.assertEqual((best.confidence, best.f1), (0.60, 1.0))
            with (output / "sweep.csv").open(encoding="utf-8", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 19 * 2 * 7)
            report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["images"]), ("validation", 1))
            self.assertTrue((output / "class-confusions.csv").is_file())
            for plot in ("precision-recall.png", "confidence-f1.png", "localization-errors.png"):
                with Image.open(output / plot) as image:
                    self.assertEqual(image.format, "PNG")

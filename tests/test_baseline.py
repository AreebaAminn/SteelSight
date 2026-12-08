"""Test COCO metrics and the baseline loop with synthetic CPU batches."""

import csv
import json
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self
from unittest import SkipTest, TestCase
from unittest.mock import patch

from PIL import Image

try:
    import torch
    from torch import Tensor, nn

    from steelsight.data.detection import DetectionTarget, NEUDETDetectionDataset
    from steelsight.detection.evaluation import CocoBoxEvaluator
    from steelsight.detection.train import TrainingConfig, main, run_training
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Baseline tests require the detection extra") from error

if find_spec("pycocotools") is None or find_spec("matplotlib") is None:
    raise SkipTest("Baseline tests require the train extra")


def _prediction(width: float) -> DetectionTarget:
    return {
        "boxes": torch.tensor([[0.0, 0.0, width, 10.0]]),
        "labels": torch.tensor([1]),
        "scores": torch.tensor([0.9]),
    }


class CocoEvaluatorTests(TestCase):
    def setUp(self) -> None:
        self.target = {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": torch.tensor([1])}

    def test_perfect_and_partial_overlap_use_distinct_coco_thresholds(self) -> None:
        for width, expected in ((10.0, 1.0), (7.8, 0.6)):
            with self.subTest(width=width):
                evaluator = CocoBoxEvaluator()
                evaluator.add((10, 10), self.target, _prediction(width))
                metrics = evaluator.compute()
                self.assertAlmostEqual(metrics.map_50, 1.0)
                self.assertAlmostEqual(metrics.map_50_95, expected)
                self.assertEqual(metrics.images, 1)

    def test_empty_detections_are_scored_as_zero_ap(self) -> None:
        evaluator = CocoBoxEvaluator()
        evaluator.add((10, 10), self.target, {key: value[:0] for key, value in _prediction(10).items()})

        metrics = evaluator.compute()

        self.assertEqual((metrics.map_50, metrics.map_50_95), (0.0, 0.0))

    def test_nonfinite_predictions_fail_validation(self) -> None:
        evaluator = CocoBoxEvaluator()

        with self.assertRaisesRegex(RuntimeError, "nonfinite boxes or scores"):
            evaluator.add((10, 10), self.target, _prediction(float("nan")))


class TinyDetector(nn.Module):
    """Record input images and expose predictable validation boxes on CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.train_shades: list[int] = []
        self.validation_shades: list[int] = []
        self.validation_pass = 0

    def train(self, mode: bool = True) -> Self:
        if not mode:
            self.validation_pass += 1
        return super().train(mode)

    def forward(
        self, images: list[Tensor], targets: list[DetectionTarget] | None = None
    ) -> dict[str, Tensor] | list[DetectionTarget]:
        shades = [round(float(image[0, 0, 0]) * 255) for image in images]
        if self.training:
            if targets is None:
                raise AssertionError("Training requires ground-truth targets")
            self.train_shades.extend(shades)
            return {"loss_classifier": self.weight.square()}
        if torch.is_grad_enabled() or targets is not None:
            raise AssertionError("Validation inference must run without gradients or model targets")
        self.validation_shades.extend(shades)
        widths = (7.8, 10.0, 6.0)
        return [_prediction(widths[self.validation_pass - 1]) for _ in images]


class BaselineTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        self.root = Path(temporary.name)
        self.dataset = self.root / "raw"
        self.manifest = self.root / "manifest.json"
        self.output = self.root / "run"
        (self.dataset / "IMAGES").mkdir(parents=True)
        (self.dataset / "ANNOTATIONS").mkdir()
        train = [self.write_pair(shade) for shade in (32, 48, 64)]
        validation = [self.write_pair(shade) for shade in (160, 176, 192)]
        self.manifest.write_text(
            json.dumps({"splits": {"train": train, "validation": validation, "test": ["absent.jpg"]}}),
            encoding="utf-8",
        )

    def write_pair(self, shade: int) -> str:
        filename = f"sample_{shade}.jpg"
        with Image.new("L", (10, 10), color=shade) as image:
            image.save(self.dataset / "IMAGES" / filename, quality=100)
        (self.dataset / "ANNOTATIONS" / f"sample_{shade}.xml").write_text(
            f"<annotation><filename>{filename}</filename>"
            "<size><width>10</width><height>10</height></size>"
            "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
            "<xmax>10</xmax><ymax>10</ymax></bndbox></object></annotation>",
            encoding="utf-8",
        )
        return filename

    def test_multi_epoch_run_saves_best_checkpoint_and_complete_history(self) -> None:
        model = TinyDetector()
        config = TrainingConfig(
            self.dataset, self.manifest, self.output, epochs=3, device="cpu", trainable_backbone_stages=2,
        )
        with (
            patch("steelsight.detection.train.build_detector", return_value=model) as factory,
            patch("torch.hub.set_dir"),
            redirect_stdout(StringIO()),
        ):
            history = run_training(config)

        factory.assert_called_once_with(trainable_backbone_stages=2)
        self.assertCountEqual(model.train_shades, [32, 48, 64] * 3)
        self.assertEqual(model.validation_shades, [160, 176, 192] * 3)
        self.assertGreater(history[0].train_loss, history[-1].train_loss)
        self.assertEqual([row.train_batches for row in history], [3, 3, 3])
        with (self.output / "history.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["epoch"] for row in rows], ["1", "2", "3"])
        self.assertEqual(rows[0]["peak_gpu_allocated_mib"], "")
        checkpoint = torch.load(self.output / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["epoch"], 2)
        self.assertAlmostEqual(checkpoint["best_score"], 1.0)
        self.assertEqual(checkpoint["selection_metric"], "val_map_50_95")
        self.assertEqual(checkpoint["metadata"]["configuration"]["seed"], 42)
        self.assertEqual(checkpoint["metadata"]["configuration"]["trainable_backbone_stages"], 2)
        self.assertEqual(checkpoint["metadata"]["trainable_backbone_layers"], 2)
        self.assertEqual(checkpoint["metadata"]["evaluation_split"], "validation")
        self.assertIn("optimizer_state_dict", checkpoint)
        self.assertIn("Saved best.pt (epoch 2", (self.output / "train.log").read_text(encoding="utf-8"))
        with Image.open(self.output / "curves.png") as plot:
            self.assertEqual(plot.format, "PNG")

    def test_dry_run_fetches_only_two_batches_per_split_in_one_epoch(self) -> None:
        original = NEUDETDetectionDataset.__getitem__
        files_opened: list[str] = []

        def track_sample(dataset: NEUDETDetectionDataset, index: int) -> tuple[Tensor, DetectionTarget]:
            files_opened.append(dataset.filenames[index])
            return original(dataset, index)

        config = TrainingConfig(self.dataset, self.manifest, self.output, epochs=8, device="cpu", dry_run=True)
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector()),
            patch.object(NEUDETDetectionDataset, "__getitem__", track_sample),
            patch("torch.hub.set_dir"),
            redirect_stdout(StringIO()),
        ):
            history = run_training(config)

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].train_batches, 2)
        self.assertEqual(history[0].validation_images, 2)
        self.assertEqual(len(files_opened), 4)
        self.assertEqual(files_opened[-2:], ["sample_160.jpg", "sample_176.jpg"])

    def test_validation_rejects_overlap_with_test_manifest_entries(self) -> None:
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        manifest["splits"]["test"] = ["sample_160.jpg"]
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "validation filename 'sample_160.jpg' also in test"):
            NEUDETDetectionDataset(self.dataset, self.manifest, split="validation")

    def test_cuda_oom_is_reported_without_retry(self) -> None:
        with (
            patch("steelsight.detection.train.run_training", side_effect=torch.cuda.OutOfMemoryError("fixture")) as run,
            redirect_stderr(StringIO()) as errors,
        ):
            status = main(["--dry-run"])

        self.assertEqual(status, 1)
        self.assertIn("CUDA out of memory at batch size 1", errors.getvalue())
        run.assert_called_once()

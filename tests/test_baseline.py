"""Test COCO metrics and the baseline loop with synthetic CPU batches."""

import csv
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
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
    from steelsight.detection.engine import DetectionBatch, train_batch
    from steelsight.detection.evaluation import CocoBoxEvaluator, ValidationMetrics
    from steelsight.detection.resume import capture_rng, read_resume_checkpoint
    from steelsight.detection.train import (
        TrainingConfig,
        _run_metadata,
        main,
        run_training,
    )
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

    def __init__(self, *, include_roi_loss: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.include_roi_loss = include_roi_loss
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
            losses = {"loss_classifier": self.weight.square()}
            if self.include_roi_loss:
                losses["loss_box_reg"] = self.weight.square()
            return losses
        if torch.is_grad_enabled() or targets is not None:
            raise AssertionError("Validation inference must run without gradients or model targets")
        self.validation_shades.extend(shades)
        widths = (7.8, 10.0, 6.0)
        return [_prediction(widths[self.validation_pass - 1]) for _ in images]


class RoiLossTests(TestCase):
    def test_only_roi_regression_is_scaled_in_the_total_and_gradients(self) -> None:
        raw = {"loss_classifier": 1.0, "loss_box_reg": 4.0, "loss_objectness": 9.0, "loss_rpn_box_reg": 16.0}

        class LossDetector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.terms = nn.ParameterDict({name: nn.Parameter(torch.tensor(value).sqrt()) for name, value in raw.items()})

            def forward(self, images: list[Tensor], targets: list[DetectionTarget]) -> dict[str, Tensor]:
                return {name: term.square() for name, term in self.terms.items()}

        for weight in (None, 1.0, 2.0):
            with self.subTest(weight=weight):
                model = LossDetector()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                multiplier = 1.0 if weight is None else weight
                options = {} if weight is None else {"roi_box_loss_weight": weight}
                losses, total = train_batch(
                    model, optimizer, ([torch.zeros((3, 10, 10))], [{}]), torch.device("cpu"), **options,
                )
                self.assertEqual({name: term.item() for name, term in losses.items()}, raw)
                self.assertFalse(total.requires_grad)
                self.assertTrue(all(not term.requires_grad for term in losses.values()))
                self.assertEqual(total.item(), 30.0 + (multiplier - 1.0) * raw["loss_box_reg"])
                for name, initial in raw.items():
                    gradient = multiplier if name == "loss_box_reg" else 1.0
                    observed = model.terms[name].grad
                    assert observed is not None
                    self.assertEqual(observed.item(), 2 * initial**0.5 * gradient)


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
        self.assertEqual(rows[0]["train_weighted_loss"], rows[0]["train_loss"])
        checkpoint = torch.load(self.output / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["epoch"], 2)
        self.assertAlmostEqual(checkpoint["best_score"], 1.0)
        self.assertEqual(checkpoint["selection_metric"], "val_map_50_95")
        self.assertEqual(checkpoint["metadata"]["configuration"]["seed"], 42)
        self.assertEqual(checkpoint["metadata"]["configuration"]["roi_box_loss_weight"], 1.0)
        self.assertEqual(checkpoint["metadata"]["configuration"]["crazing_roi_classification_weight"], 1.0)
        self.assertEqual(checkpoint["metadata"]["configuration"]["roi_focal_gamma"], 0.0)
        self.assertEqual(checkpoint["metadata"]["configuration"]["crazing_hard_negative_weight"], 1.0)
        self.assertEqual(checkpoint["metadata"]["configuration"]["crazing_hard_negative_fraction"], 0.25)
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

    def write_resume_source(
        self, *, scheduler_state: bool = False, roi_box_loss_weight: float | None = None,
        crazing_roi_classification_weight: float | None = None, roi_focal_gamma: float | None = None,
        crazing_hard_negative_weight: float | None = None,
    ) -> Path:
        config = TrainingConfig(self.dataset, self.manifest, self.root / "original", device="cpu", trainable_backbone_stages=2)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        metadata = _run_metadata(config, torch.device("cpu"), 10, None)
        settings = metadata["configuration"]
        assert isinstance(settings, dict)
        if roi_box_loss_weight is None:
            del settings["roi_box_loss_weight"]
        else:
            settings["roi_box_loss_weight"] = roi_box_loss_weight
        if crazing_roi_classification_weight is None:
            del settings["crazing_roi_classification_weight"]
        else:
            settings["crazing_roi_classification_weight"] = crazing_roi_classification_weight
        if roi_focal_gamma is None:
            del settings["roi_focal_gamma"]
        else:
            settings["roi_focal_gamma"] = roi_focal_gamma
        if crazing_hard_negative_weight is None:
            del settings["crazing_hard_negative_weight"]
            del settings["crazing_hard_negative_fraction"]
        else:
            settings["crazing_hard_negative_weight"] = crazing_hard_negative_weight
        source_model = TinyDetector()
        source_model.weight.data.fill_(0.4)
        optimizer = torch.optim.SGD(source_model.parameters(), lr=0.001, momentum=0.9)
        optimizer.state[source_model.weight]["momentum_buffer"] = torch.tensor(1.25)
        checkpoint = {
            "format_version": 1, "epoch": 10, "metadata": metadata,
            "model_state_dict": source_model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        }
        if scheduler_state:
            settings["lr_scheduler"] = "plateau"
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2, threshold=0.0, min_lr=1e-6,
            )
            for score in (0.8, 0.7, 0.7):
                scheduler.step(score)
            checkpoint["training_state"] = {
                "rng": capture_rng(torch.Generator().manual_seed(123), torch.device("cpu")),
                "scheduler": scheduler.state_dict(),
            }
        path = self.root / "source.pt"
        torch.save(checkpoint, path)
        return path

    def test_resume_restores_sgd_and_model_before_applying_new_lr(self) -> None:
        path = self.write_resume_source()
        original = path.read_bytes()
        model = TinyDetector()
        observed: list[tuple[float, float, float]] = []

        def observe(
            model: TinyDetector, optimizer: torch.optim.Optimizer, batch: DetectionBatch, device: torch.device,
            *, roi_box_loss_weight: float, crazing_roi_classification_weight: float, roi_focal_gamma: float,
            crazing_hard_negative_weight: float,
        ) -> tuple[dict[str, Tensor], Tensor]:
            if not observed:
                observed.append((model.weight.item(), optimizer.state[model.weight]["momentum_buffer"].item(),
                                 optimizer.param_groups[0]["lr"]))
            return train_batch(
                model, optimizer, batch, device, roi_box_loss_weight=roi_box_loss_weight,
                crazing_roi_classification_weight=crazing_roi_classification_weight,
                roi_focal_gamma=roi_focal_gamma,
                crazing_hard_negative_weight=crazing_hard_negative_weight,
            )

        config = TrainingConfig(self.dataset, self.manifest, self.output, epochs=20, device="cpu",
                                learning_rate=0.0003, dry_run=True, trainable_backbone_stages=2)
        with (
            patch("steelsight.detection.train.build_detector", return_value=model) as factory,
            patch("steelsight.detection.train.freeze_mobile_backbone") as freeze,
            patch("steelsight.detection.train.train_batch", side_effect=observe),
            redirect_stdout(StringIO()),
        ):
            parent = read_resume_checkpoint(path)
            self.assertEqual(parent.roi_box_loss_weight, 1.0)
            self.assertEqual(parent.crazing_roi_classification_weight, 1.0)
            self.assertEqual(parent.roi_focal_gamma, 0.0)
            self.assertEqual(parent.crazing_hard_negative_weight, 1.0)
            history = run_training(config, resume=parent)

        factory.assert_called_once_with(pretrained=False)
        freeze.assert_called_once_with(model, 2)
        self.assertAlmostEqual(observed[0][0], 0.4)
        self.assertEqual(observed[0][1:], (1.25, 0.0003))
        self.assertEqual([(row.epoch, row.train_batches) for row in history], [(11, 2)])
        latest = torch.load(self.output / "last.pt", weights_only=True)
        self.assertEqual(latest["epoch"], 11)
        self.assertEqual(latest["metadata"]["resume"]["previous_learning_rate"], 0.001)
        self.assertEqual(latest["metadata"]["resume"]["starting_learning_rate"], 0.0003)
        self.assertEqual(path.read_bytes(), original)

    def test_weight_override_is_logged_and_reported_separately_in_checkpoint_and_history(self) -> None:
        path = self.write_resume_source()
        original = path.read_bytes()
        parent = read_resume_checkpoint(path)
        config = TrainingConfig(self.dataset, self.manifest, self.output, epochs=11, device="cpu",
                                trainable_backbone_stages=2, roi_box_loss_weight=2.0)
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector(include_roi_loss=True)) as build,
            patch("steelsight.detection.train.freeze_mobile_backbone"),
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "roi_box_loss_weight"):
                run_training(config, resume=parent)
            build.assert_not_called()
            result, = run_training(config, resume=parent, allow_roi_box_loss_weight_change=True)
        assert result.train_weighted_loss is not None
        self.assertAlmostEqual(result.train_weighted_loss, result.train_loss * 1.5)
        latest = torch.load(self.output / "best.pt", weights_only=True)
        self.assertEqual(latest["metadata"]["configuration"]["roi_box_loss_weight"], 2.0)
        self.assertEqual(latest["metadata"]["resume"]["previous_roi_box_loss_weight"], 1.0)
        self.assertEqual(latest["epoch_metrics"]["train_loss"], result.train_loss)
        self.assertEqual(latest["epoch_metrics"]["train_weighted_loss"], result.train_weighted_loss)
        self.assertEqual(read_resume_checkpoint(self.output / "best.pt").roi_box_loss_weight, 2.0)
        self.assertIn("Explicit ROI box loss weight override: 1 -> 2", (self.output / "train.log").read_text())
        self.assertEqual(path.read_bytes(), original)

    def test_invalid_weights_fail_before_building_a_model(self) -> None:
        for weight in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(weight=weight):
                config = TrainingConfig(self.dataset, self.manifest, self.output, device="cpu", roi_box_loss_weight=weight)
                with patch("steelsight.detection.train.build_detector") as build:
                    with self.assertRaisesRegex(ValueError, "positive and finite"):
                        run_training(config)
                    build.assert_not_called()
                with self.assertRaisesRegex(ValueError, "positive and finite"):
                    read_resume_checkpoint(self.write_resume_source(roi_box_loss_weight=weight))

    def test_cli_inherits_loss_weight_and_only_allows_an_explicit_override(self) -> None:
        for recorded, flags, expected in ((None, [], 1.0), (2.0, [], 2.0), (None, ["--roi-box-loss-weight", "2.0"], 2.0)):
            with self.subTest(recorded=recorded, flags=flags):
                path = self.write_resume_source(roi_box_loss_weight=recorded)
                with patch("steelsight.detection.train.run_training") as run:
                    self.assertEqual(main(["--resume", str(path), "--epochs", "11", "--dry-run", *flags]), 0)
                self.assertEqual(run.call_args.args[0].roi_box_loss_weight, expected)
                self.assertEqual(run.call_args.kwargs["allow_roi_box_loss_weight_change"], bool(flags))

    def test_crazing_weight_override_requires_opt_in_and_records_both_settings(self) -> None:
        path = self.write_resume_source()
        original = path.read_bytes()
        parent = read_resume_checkpoint(path)
        config = TrainingConfig(
            self.dataset, self.manifest, self.output, epochs=11, device="cpu", trainable_backbone_stages=2,
            crazing_roi_classification_weight=1.5,
        )
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector()) as build,
            patch("steelsight.detection.train.freeze_mobile_backbone"),
            patch("steelsight.detection.train.train_batch", return_value=({"loss_classifier": torch.tensor(2.)}, torch.tensor(3.))) as batch,
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "crazing_roi_classification_weight"):
                run_training(config, resume=parent)
            build.assert_not_called()
            result, = run_training(config, resume=parent, allow_crazing_roi_classification_weight_change=True)
        self.assertEqual(batch.call_args.kwargs["crazing_roi_classification_weight"], 1.5)
        self.assertEqual((result.train_loss, result.train_weighted_loss), (2.0, 3.0))
        latest = read_resume_checkpoint(self.output / "best.pt")
        self.assertEqual(latest.crazing_roi_classification_weight, 1.5)
        self.assertEqual(latest.metadata["resume"]["previous_crazing_roi_classification_weight"], 1.0)
        self.assertTrue(latest.metadata["resume"]["crazing_roi_classification_weight_overridden"])
        self.assertIn("Explicit crazing ROI classification override: 1 -> 1.5", (self.output / "train.log").read_text())
        self.assertEqual(path.read_bytes(), original)

    def test_cli_inherits_crazing_weight_and_only_allows_an_explicit_override(self) -> None:
        for recorded, flags, expected in ((None, [], 1.0), (1.5, [], 1.5), (1.5, ["--crazing-roi-classification-weight", "1.0"], 1.0)):
            with self.subTest(recorded=recorded, flags=flags):
                path = self.write_resume_source(crazing_roi_classification_weight=recorded)
                with patch("steelsight.detection.train.run_training") as run:
                    self.assertEqual(main(["--resume", str(path), "--epochs", "11", "--dry-run", *flags]), 0)
                self.assertEqual(run.call_args.args[0].crazing_roi_classification_weight, expected)
                self.assertEqual(run.call_args.kwargs["allow_crazing_roi_classification_weight_change"], bool(flags))

    def test_invalid_crazing_weights_fail_before_model_build_and_on_checkpoint_load(self) -> None:
        for weight in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(weight=weight):
                config = TrainingConfig(self.dataset, self.manifest, self.output, crazing_roi_classification_weight=weight)
                with patch("steelsight.detection.train.build_detector") as build:
                    with self.assertRaisesRegex(ValueError, "positive and finite"):
                        run_training(config)
                    build.assert_not_called()
                with self.assertRaisesRegex(ValueError, "positive and finite"):
                    read_resume_checkpoint(self.write_resume_source(crazing_roi_classification_weight=weight))

    def test_focal_gamma_override_requires_opt_in_and_records_both_values(self) -> None:
        path = self.write_resume_source(roi_box_loss_weight=2.0)
        original = path.read_bytes()
        parent = read_resume_checkpoint(path)
        config = TrainingConfig(
            self.dataset, self.manifest, self.output, epochs=11, device="cpu", trainable_backbone_stages=2,
            roi_box_loss_weight=2.0, roi_focal_gamma=2.0,
        )
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector()) as build,
            patch("steelsight.detection.train.freeze_mobile_backbone"),
            patch("steelsight.detection.train.train_batch", return_value=({"loss_classifier": torch.tensor(2.)}, torch.tensor(1.))) as batch,
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "roi_focal_gamma"):
                run_training(config, resume=parent)
            build.assert_not_called()
            result, = run_training(config, resume=parent, allow_roi_focal_gamma_change=True)
        self.assertEqual(batch.call_args.kwargs["roi_focal_gamma"], 2.0)
        self.assertEqual((result.train_loss, result.train_weighted_loss), (2.0, 1.0))
        latest = read_resume_checkpoint(self.output / "best.pt")
        self.assertEqual((latest.roi_focal_gamma, latest.roi_box_loss_weight, latest.crazing_roi_classification_weight), (2.0, 2.0, 1.0))
        self.assertEqual(latest.metadata["resume"]["previous_roi_focal_gamma"], 0.0)
        self.assertTrue(latest.metadata["resume"]["roi_focal_gamma_overridden"])
        self.assertIn("Explicit ROI focal gamma override: 0 -> 2", (self.output / "train.log").read_text())
        self.assertEqual(path.read_bytes(), original)

    def test_cli_inherits_focal_gamma_and_accepts_an_explicit_zero(self) -> None:
        for recorded, flags, expected in ((None, [], 0.0), (2.0, [], 2.0), (2.0, ["--roi-focal-gamma", "0.0"], 0.0)):
            with self.subTest(recorded=recorded, flags=flags):
                path = self.write_resume_source(roi_focal_gamma=recorded)
                with patch("steelsight.detection.train.run_training") as run:
                    self.assertEqual(main(["--resume", str(path), "--epochs", "11", "--dry-run", *flags]), 0)
                self.assertEqual(run.call_args.args[0].roi_focal_gamma, expected)
                self.assertEqual(run.call_args.kwargs["allow_roi_focal_gamma_change"], bool(flags))

    def test_invalid_focal_gamma_fails_before_model_build_and_on_checkpoint_load(self) -> None:
        for gamma in (-1.0, float("nan"), float("inf"), True):
            with self.subTest(gamma=gamma):
                config = TrainingConfig(self.dataset, self.manifest, self.output, roi_focal_gamma=gamma)
                with patch("steelsight.detection.train.build_detector") as build:
                    with self.assertRaisesRegex(ValueError, "nonnegative and finite"):
                        run_training(config)
                    build.assert_not_called()
                with self.assertRaisesRegex(ValueError, "nonnegative and finite"):
                    read_resume_checkpoint(self.write_resume_source(roi_focal_gamma=gamma))

    def test_hard_negative_override_requires_opt_in_and_records_both_weights(self) -> None:
        path = self.write_resume_source(roi_box_loss_weight=2.0)
        original = path.read_bytes()
        parent = read_resume_checkpoint(path)
        config = TrainingConfig(
            self.dataset, self.manifest, self.output, epochs=11, device="cpu", trainable_backbone_stages=2,
            roi_box_loss_weight=2.0, crazing_hard_negative_weight=2.0,
        )
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector()) as build,
            patch("steelsight.detection.train.freeze_mobile_backbone"),
            patch("steelsight.detection.train.train_batch", return_value=({"loss_classifier": torch.tensor(2.)}, torch.tensor(3.))) as batch,
            redirect_stdout(StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "crazing_hard_negative_weight"):
                run_training(config, resume=parent)
            build.assert_not_called()
            result, = run_training(config, resume=parent, allow_crazing_hard_negative_weight_change=True)
        self.assertEqual(batch.call_args.kwargs["crazing_hard_negative_weight"], 2.0)
        self.assertEqual((result.train_loss, result.train_weighted_loss), (2.0, 3.0))
        latest = read_resume_checkpoint(self.output / "best.pt")
        self.assertEqual(latest.crazing_hard_negative_weight, 2.0)
        self.assertEqual(latest.metadata["configuration"]["crazing_hard_negative_fraction"], 0.25)
        self.assertEqual(latest.metadata["resume"]["previous_crazing_hard_negative_weight"], 1.0)
        self.assertTrue(latest.metadata["resume"]["crazing_hard_negative_weight_overridden"])
        self.assertIn("Explicit crazing hard-negative weight override: 1 -> 2", (self.output / "train.log").read_text())
        self.assertEqual(path.read_bytes(), original)

    def test_cli_inherits_hard_negative_weight_and_accepts_an_explicit_reset(self) -> None:
        for recorded, flags, expected in ((None, [], 1.0), (2.0, [], 2.0), (2.0, ["--crazing-hard-negative-weight", "1.0"], 1.0)):
            with self.subTest(recorded=recorded, flags=flags):
                path = self.write_resume_source(crazing_hard_negative_weight=recorded)
                with patch("steelsight.detection.train.run_training") as run:
                    self.assertEqual(main(["--resume", str(path), "--epochs", "11", "--dry-run", *flags]), 0)
                self.assertEqual(run.call_args.args[0].crazing_hard_negative_weight, expected)
                self.assertEqual(run.call_args.kwargs["allow_crazing_hard_negative_weight_change"], bool(flags))

    def test_invalid_hard_negative_weight_fails_before_model_build_and_on_checkpoint_load(self) -> None:
        for weight in (-1.0, 0.0, float("nan"), float("inf"), True):
            with self.subTest(weight=weight):
                config = TrainingConfig(self.dataset, self.manifest, self.output, crazing_hard_negative_weight=weight)
                with patch("steelsight.detection.train.build_detector") as build:
                    with self.assertRaisesRegex(ValueError, "hard-negative weight must be positive and finite"):
                        run_training(config)
                    build.assert_not_called()
                with self.assertRaisesRegex(ValueError, "hard-negative weight must be positive and finite"):
                    read_resume_checkpoint(self.write_resume_source(crazing_hard_negative_weight=weight))

    def test_cli_inherits_saved_resolution_and_accepts_an_explicit_override(self) -> None:
        path = self.write_resume_source()
        checkpoint = torch.load(path, weights_only=True)
        settings = checkpoint["metadata"]["configuration"]
        args = ["--resume", str(path), "--epochs", "11", "--dry-run"]
        for recorded, override, expected in ((None, [], 320), (640, [], 640), (320, ["--input-resolution", "640"], 640)):
            with self.subTest(recorded=recorded, override=override):
                if recorded is None:
                    settings.pop("input_resolution", None)
                else:
                    settings["input_resolution"] = recorded
                torch.save(checkpoint, path)
                with patch("steelsight.detection.train.run_training") as run:
                    self.assertEqual(main(args + override), 0)
                self.assertEqual(run.call_args.args[0].input_resolution, expected)

    def test_resume_rejects_changed_stage_or_manifest_before_model_build(self) -> None:
        parent = read_resume_checkpoint(self.write_resume_source())
        config = TrainingConfig(self.dataset, self.manifest, self.output, epochs=20, device="cpu", trainable_backbone_stages=2)
        with patch("steelsight.detection.train.build_detector") as factory:
            with self.assertRaisesRegex(ValueError, "trainable_backbone_layers"):
                run_training(replace(config, trainable_backbone_stages=1), resume=parent)
            self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "manifest_sha256"):
                run_training(config, resume=parent)
        factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_resumed_plateau_scheduler_restores_patience_and_rng(self) -> None:
        parent = read_resume_checkpoint(self.write_resume_source(scheduler_state=True))
        config = TrainingConfig(self.dataset, self.manifest, self.output, epochs=11, device="cpu",
                                trainable_backbone_stages=2, lr_scheduler="plateau")
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector()),
            patch("steelsight.detection.train.freeze_mobile_backbone"),
            patch("steelsight.detection.train.evaluate", return_value=ValidationMetrics(0.7, 0.7, 3)),
            redirect_stdout(StringIO()),
        ):
            row, = run_training(config, resume=parent)

        self.assertEqual((row.learning_rate, row.next_learning_rate), (0.001, 0.0005))
        latest = torch.load(self.output / "last.pt", weights_only=True)
        self.assertTrue(latest["metadata"]["rng_restored"])
        self.assertTrue(latest["metadata"]["scheduler_restored"])
        self.assertEqual(latest["optimizer_state_dict"]["param_groups"][0]["lr"], 0.0005)

    def test_early_stopping_keeps_best_and_last_epochs_distinct(self) -> None:
        config = TrainingConfig(self.dataset, self.manifest, self.output, epochs=6, device="cpu",
                                early_stopping_patience=2)
        with (
            patch("steelsight.detection.train.build_detector", return_value=TinyDetector()),
            patch("torch.hub.set_dir"),
            patch("steelsight.detection.train.evaluate", return_value=ValidationMetrics(0.5, 0.3, 3)),
            redirect_stdout(StringIO()),
        ):
            history = run_training(config)

        self.assertEqual([row.epoch for row in history], [1, 2, 3])
        self.assertEqual(torch.load(self.output / "best.pt", weights_only=True)["epoch"], 1)
        self.assertEqual(torch.load(self.output / "last.pt", weights_only=True)["epoch"], 3)

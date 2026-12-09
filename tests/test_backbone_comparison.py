"""Test controlled checkpoint comparisons with a tiny validation fixture."""

import csv
import json
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

from PIL import Image

try:
    import torch
    from torch import Tensor, nn

    from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
    from steelsight.detection.compare_backbones import read_training_run, run_comparison, validate_controls
    from steelsight.detection.compare_resolutions import WARMUP_PASSES, compare_resolutions, validate_resolution_pair
    from steelsight.detection.model import ARCHITECTURE
    from steelsight.detection.reporting import EpochResult, write_history
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Backbone comparison tests require the detection extra") from error


class TinyDetector(nn.Module):
    def __init__(self, width: float) -> None:
        super().__init__()
        self.width = width
        self.roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100)
        self.images_seen = 0

    def forward(self, images: list[Tensor]) -> list[DetectionTarget]:
        if self.training or torch.is_grad_enabled():
            raise AssertionError("Backbone comparison requires inference mode")
        self.images_seen += len(images)
        return [
            {"boxes": torch.tensor([[0.0, 0.0, self.width, 10.0]]),
             "labels": torch.tensor([1]), "scores": torch.tensor([0.9])}
            for _ in images
        ]


class BackboneComparisonTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"splits": {
            "train": ["absent-train.jpg"], "validation": ["validation.jpg"], "test": ["absent-test.jpg"],
        }}), encoding="utf-8")

    def write_run(
        self, name: str, stages: int, *, seed: int = 42, dry_run: bool = False,
        resolution: int | None = None, parent_hash: str = "same-parent",
    ) -> Path:
        directory = self.root / name
        directory.mkdir()
        settings = {
            "dataset_dir": str(self.dataset), "epochs": 2, "batch_size": 1, "learning_rate": 0.001,
            "seed": seed, "device": "cpu", "dry_run": dry_run,
        }
        if stages == 2:
            settings["trainable_backbone_stages"] = stages
        history = [EpochResult(1, 1, 1, 1.0, 0.3, 0.2, 3.0, None, None)]
        if not dry_run:
            history.append(EpochResult(2, 1, 1, 0.8, 0.5, 0.4, 5.0, None, None))
        resume_metadata = {}
        if resolution is not None:
            settings.update(input_resolution=resolution, epochs=21, lr_scheduler="none", early_stopping_patience=0)
            resume_metadata = {"start_epoch": 20, "rng_restored": True,
                               "resume": {"sha256": parent_hash, "completed_epoch": 19}}
            history = [replace(row, epoch=row.epoch + 19, learning_rate=0.001, next_learning_rate=0.001,
                               training_duration_seconds=2.0) for row in history]
        best = history[-1]
        write_history(directory / "history.csv", history)
        torch.save({
            "format_version": 1, "epoch": best.epoch, "best_score": best.val_map_50_95,
            "selection_metric": "val_map_50_95",
            "metadata": {
                **resume_metadata,
                "configuration": settings, "effective_epochs": len(history),
                "max_batches_per_split_per_epoch": 2 if dry_run else None,
                "manifest_sha256": sha256(self.manifest.read_bytes()).hexdigest(),
                "architecture": ARCHITECTURE, "initial_weights": "COCO_V1", "optimizer": "SGD",
                "precision": "float32", "class_to_id": {"background": 0, **CLASS_TO_ID},
                "train_split": "train", "evaluation_split": "validation", "determinism": "warn_only",
                "cublas_workspace_config": ":4096:8", "device": "cpu", "cuda_runtime": None,
                "python": "fixture", "torch": "fixture", "torchvision": "fixture", "pillow": "fixture",
                "numpy": "fixture", "pycocotools": "fixture", "trainable_backbone_layers": stages,
            },
        }, directory / "best.pt")
        return directory

    def test_rejects_changed_seed_and_mixed_dry_run_modes(self) -> None:
        baseline = read_training_run(self.write_run("baseline", 1), expected_stages=1)
        for name, settings, error in (
            ("different-seed", {"seed": 41}, "seed"),
            ("dry-run", {"dry_run": True}, "dry_run"),
        ):
            with self.subTest(name=name):
                experiment = read_training_run(self.write_run(name, 2, **settings), expected_stages=2)
                with self.assertRaisesRegex(ValueError, error):
                    validate_controls(baseline, experiment)

    def test_refuses_incomplete_history(self) -> None:
        directory = self.write_run("experiment", 2)
        write_history(directory / "history.csv", [EpochResult(1, 1, 1, 1.0, 0.3, 0.2, 3.0, None, None)])

        with self.assertRaisesRegex(ValueError, "complete history"):
            read_training_run(directory, expected_stages=2)

    def write_validation(self) -> None:
        images = self.dataset / "IMAGES"
        annotations = self.dataset / "ANNOTATIONS"
        images.mkdir(parents=True)
        annotations.mkdir()
        with Image.new("L", (10, 10), 64) as image:
            image.save(images / "validation.jpg")
        (annotations / "validation.xml").write_text(
            "<annotation><filename>validation.jpg</filename><size><width>10</width><height>10</height></size>"
            "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax>"
            "<ymax>10</ymax></bndbox></object></annotation>", encoding="utf-8",
        )

    def test_reports_ap75_improvement_and_history_costs_on_validation_only(self) -> None:
        if find_spec("pycocotools") is None or find_spec("matplotlib") is None:
            self.skipTest("Backbone report requires the train extra")
        self.write_validation()
        baseline = self.write_run("baseline", 1)
        experiment = self.write_run("experiment", 2)
        original_checkpoints = [(run / "best.pt").read_bytes() for run in (baseline, experiment)]
        reference_model, experiment_model = TinyDetector(7.3), TinyDetector(10.0)
        output = self.root / "comparison"
        with patch("steelsight.detection.compare_backbones.load_checkpoint", side_effect=[
            (reference_model, {"epoch": 2}), (experiment_model, {"epoch": 2}),
        ]):
            rows = run_comparison(baseline, experiment, self.dataset, self.manifest, output, torch.device("cpu"))

        self.assertEqual((reference_model.images_seen, experiment_model.images_seen), (1, 1))
        self.assertEqual(len(rows), 7)
        self.assertAlmostEqual(rows[0]["delta_ap_75"], 1.0)
        self.assertAlmostEqual(rows[1]["delta_ap_50_95"], 0.5)
        self.assertIsNone(rows[2]["delta_ap_75"])
        self.assertEqual([(run / "best.pt").read_bytes() for run in (baseline, experiment)], original_checkpoints)
        report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scope"], "full_validation")
        self.assertEqual(report["postprocessing"]["score_threshold"], 0.05)
        with (output / "resources.csv").open(newline="", encoding="utf-8") as file:
            resources = {row["metric"]: row for row in csv.DictReader(file)}
        self.assertEqual(resources["median_epoch_seconds"]["one_stage"], "4.0")
        self.assertEqual(resources["total_epoch_seconds"]["two_stages"], "8.0")
        self.assertTrue((output / "comparison.csv").is_file())
        with Image.open(output / "comparison.png") as plot:
            self.assertEqual(plot.format, "PNG")

    def test_resolution_pair_rejects_mismatched_parent_and_backbone_comparison_rejects_resize(self) -> None:
        reference = read_training_run(self.write_run("ref", 2, resolution=320), expected_stages=2)
        candidate = read_training_run(self.write_run("candidate", 2, resolution=640, parent_hash="other"), expected_stages=2)
        with self.assertRaisesRegex(ValueError, "same parent checkpoint"):
            validate_resolution_pair(reference, candidate)
        with self.assertRaisesRegex(ValueError, "input_resolution"):
            validate_controls(reference, candidate)

    def test_resolution_report_measures_both_arms_and_reuses_validation_only(self) -> None:
        if find_spec("pycocotools") is None:
            self.skipTest("Resolution report requires the train extra")
        self.write_validation()
        reference = self.write_run("ref", 2, resolution=320, dry_run=True)
        candidate = self.write_run("candidate", 2, resolution=640, dry_run=True)
        left, right = TinyDetector(7.3).eval(), TinyDetector(10.0).eval()
        output = self.root / "resolution-report"
        with patch("steelsight.detection.compare_resolutions.load_checkpoint", side_effect=[
            (left, {"epoch": 20, "input_resolution": 320}), (right, {"epoch": 20, "input_resolution": 640}),
        ]):
            compare_resolutions(reference, candidate, self.dataset, self.manifest, output, torch.device("cpu"))

        self.assertEqual((left.images_seen, right.images_seen), (WARMUP_PASSES + 1,) * 2)
        report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scope"], "bounded_dry_run")
        self.assertEqual(report["epochs"], [20])
        self.assertEqual(report["parent"]["completed_epoch"], 19)
        self.assertEqual(len(report["ap"]), 7)
        self.assertAlmostEqual(report["ap"][1]["delta_ap_75"], 1.0)
        self.assertIsNone(report["ap"][2]["delta_ap_75"])
        resources = report["candidate"]["resources"]
        self.assertEqual(resources["median_training_images_per_second"], 0.5)
        self.assertEqual(resources["inference_images_timed"], 1)
        self.assertGreater(resources["median_inference_ms"], 0)
        self.assertTrue((output / "comparison.csv").is_file())

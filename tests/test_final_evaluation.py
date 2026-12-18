"""CPU-only verification of final-evaluation gates, matching and reports."""

import hashlib
import json
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest import SkipTest, TestCase
from unittest.mock import MagicMock, patch

from PIL import Image

try:
    import torch
    from torch import Tensor, nn

    from steelsight.data.detection import (
        DetectionTarget,
        NEUDETDetectionDataset,
        TrainingSplit,
    )
    from steelsight.data.heldout import NEUDETHeldOutDataset
    from steelsight.detection import final_evaluation
    from steelsight.detection.frozen_release import (
        SELECTION_REVISION,
        git_provenance,
        load_frozen_specification,
        verify_artifacts,
        verify_detector,
    )
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy", "pycocotools"}:
        raise
    raise SkipTest("Final evaluation tests require the detection and train extras") from error

SPEC_PATH = Path(__file__).resolve().parents[1] / "docs/release-candidate.json"


def fixture_spec() -> dict[str, object]:
    spec: dict[str, object] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    return spec


class FixedDetector(nn.Module):
    """Emit two correct native detections, one below the application cutoff."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.forwards = 0

    def forward(self, images: list[Tensor]) -> list[DetectionTarget]:
        if self.training or not torch.is_inference_mode_enabled():
            raise AssertionError("Expected inference-only evaluation")
        self.forwards += 1
        return [{
            "boxes": torch.tensor([[0., 0., 8., 4.], [0., 4., 4., 8.]]),
            "labels": torch.tensor([1, 1]),
            "scores": torch.tensor([0.8, 0.2]),
        } for _ in images]


class FinalEvaluationTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"splits": {
            "train": ["train.jpg"], "validation": ["validation.jpg"], "test": ["fixture.jpg"],
        }}), encoding="utf-8")

    def test_only_authorized_test_loader_can_access_heldout_membership(self) -> None:
        with patch("pathlib.Path.open") as open_file:
            with self.assertRaisesRegex(ValueError, "explicit final-test authorization"):
                NEUDETHeldOutDataset(self.root, self.manifest)
            with self.assertRaisesRegex(ValueError, "only train and validation"):
                NEUDETDetectionDataset(self.root, self.manifest, cast(TrainingSplit, "test"))
            open_file.assert_not_called()
        dataset = NEUDETHeldOutDataset(self.root, self.manifest, run_final_test=True)
        self.assertEqual(dataset.filenames, ("fixture.jpg",))

    def test_heldout_overlap_is_rejected(self) -> None:
        self.manifest.write_text(json.dumps({"splits": {
            "train": ["FIXTURE.jpg"], "validation": ["validation.jpg"], "test": ["fixture.jpg"],
        }}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "also in train"):
            NEUDETHeldOutDataset(self.root, self.manifest, run_final_test=True)

    def test_cli_requires_authorization_before_accessing_configuration_or_data(self) -> None:
        with (
            patch.object(final_evaluation, "load_frozen_specification") as spec,
            patch.object(final_evaluation, "NEUDETHeldOutDataset") as dataset,
            redirect_stderr(StringIO()) as errors,
        ):
            self.assertEqual(final_evaluation.main(["--output-dir", str(self.root / "reports")]), 1)
        self.assertIn("--run-final-test", errors.getvalue())
        spec.assert_not_called()
        dataset.assert_not_called()

    def test_existing_report_rejected_before_loading_configuration(self) -> None:
        output = self.root / "artifacts" / "reports"
        output.mkdir(parents=True)
        existing = output / "summary.json"
        existing.write_text("previous report", encoding="utf-8")
        with (
            patch.object(final_evaluation, "load_frozen_specification") as spec,
            self.assertRaisesRegex(FileExistsError, "already exists"),
        ):
            final_evaluation.run_final_evaluation(output, run_final_test=True, root=self.root)
        spec.assert_not_called()
        self.assertEqual(existing.read_text(encoding="utf-8"), "previous report")

    def test_configuration_rejects_unfrozen_status_and_modified_settings(self) -> None:
        path = self.root / "release.json"
        original = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        path.write_text(json.dumps(original), encoding="utf-8")
        self.assertEqual(load_frozen_specification(path)[0], original)
        for field, value, message in (
            ("status", "proposed_for_review", "frozen_for_test"),
            ("status", "completed", "frozen_for_test"),
            ("architecture", "other", "architecture"),
            ("class_to_id", {"background": 0, "crazing": 2}, "class mapping"),
            ("inference", {**original["inference"], "application_confidence": 0.40}, "differs"),
            ("inference", {}, "differs"),
            ("freeze", {}, "selection revision"),
        ):
            with self.subTest(field=field, value=value):
                changed = {**original, field: value}
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_frozen_specification(path)

    def test_checkpoint_and_manifest_hash_mismatches(self) -> None:
        checkpoint = self.root / "fixture.pt"
        checkpoint.write_bytes(b"synthetic checkpoint content")
        def digest(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        spec = {
            "checkpoint": {"path": checkpoint.name, "sha256": digest(checkpoint)},
            "dataset": {"manifest": self.manifest.name, "manifest_sha256": digest(self.manifest)},
        }
        self.assertEqual(verify_artifacts(spec, self.root), (checkpoint, self.manifest))
        for section, key, error in (("checkpoint", "sha256", "Checkpoint SHA-256"), ("dataset", "manifest_sha256", "Manifest SHA-256")):
            modified = deepcopy(spec)
            modified[section][key] = "0" * 64
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, error):
                verify_artifacts(modified, self.root)

    def test_verification_failure_prevents_test_dataset_construction(self) -> None:
        output = self.root / "artifacts" / "new"
        with (
            patch.object(final_evaluation, "load_frozen_specification", return_value=({}, "fake")),
            patch.object(final_evaluation, "verify_artifacts", side_effect=ValueError("Checkpoint SHA-256 mismatch")),
            patch.object(final_evaluation, "NEUDETHeldOutDataset") as dataset,
            patch.object(final_evaluation, "load_checkpoint") as load_checkpoint,
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            final_evaluation.run_final_evaluation(output, run_final_test=True, root=self.root)
        dataset.assert_not_called()
        load_checkpoint.assert_not_called()
        self.assertFalse(output.exists())

    def test_restored_detector_rejects_wrong_preprocessing_and_native_postprocessing(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        inference = spec["inference"]
        provenance = {
            "sha256": spec["checkpoint"]["sha256"], "epoch": spec["checkpoint"]["selected_epoch"],
            "architecture": spec["architecture"], "input_resolution": 640, "max_input_size": 640, "dry_run": False,
        }
        model = SimpleNamespace(
            roi_heads=SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100),
            rpn=SimpleNamespace(nms_thresh=0.7),
            transform=SimpleNamespace(min_size=(320,), max_size=640, image_mean=inference["image_mean"],
                                      image_std=inference["image_std"], size_divisible=32),
        )
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            verify_detector(model, provenance, spec)
        model.transform.min_size = (640,)
        model.roi_heads.score_thresh = 0.30
        with self.assertRaisesRegex(ValueError, "postprocessing"):
            verify_detector(model, provenance, spec)

    def test_authorized_entry_point_builds_test_loader_after_verification(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        output = self.root / "artifacts" / "synthetic-run"
        checkpoint = self.root / "fixture.pt"
        model = object()
        dataset = MagicMock()
        dataset.__len__.return_value = 270
        scored = object()
        with (
            patch.object(final_evaluation, "load_frozen_specification", return_value=(spec, "synthetic-hash")),
            patch.object(final_evaluation, "verify_artifacts", return_value=(checkpoint, self.manifest)),
            patch.object(final_evaluation, "verify_environment", return_value={}),
            patch("torch.cuda.is_available", return_value=True),
            patch.object(final_evaluation, "load_checkpoint", return_value=(model, {})),
            patch.object(final_evaluation, "verify_detector") as verify,
            patch.object(final_evaluation, "git_provenance", return_value={}),
            patch.object(final_evaluation, "NEUDETHeldOutDataset") as construct,
            patch.object(final_evaluation, "score_dataset", return_value=scored) as score,
            patch.object(final_evaluation, "save_report") as save,
        ):
            def construct_fixture(*args: object, **kwargs: object) -> MagicMock:
                verify.assert_called_once()
                self.assertTrue(output.is_dir())
                return dataset

            construct.side_effect = construct_fixture
            final_evaluation.run_final_evaluation(output, run_final_test=True, root=self.root)
        construct.assert_called_once_with(self.root / spec["dataset"]["root"], self.manifest, run_final_test=True)
        score.assert_called_once_with(model, dataset, torch.device("cuda:0"), confidence=0.30,
                                      native_score_floor=0.05, native_nms=0.50, detection_cap=100)
        self.assertEqual(save.call_args.args[2]["split"], "test")
        self.assertEqual(json.loads((output / "run-status.json").read_text())["status"], "completed")

    def test_git_provenance_identifies_committed_freeze(self) -> None:
        spec = fixture_spec()
        with patch("steelsight.detection.frozen_release.check_output", side_effect=["head", "", "freeze", json.dumps(spec)]):
            provenance = git_provenance(self.root, spec)
        self.assertEqual(provenance["selection_git_revision"], SELECTION_REVISION)
        self.assertEqual(provenance["configuration_freeze_git_revision"], "freeze")
        with patch("steelsight.detection.frozen_release.check_output", side_effect=["head", " M docs/release-candidate.json", "old", "{}"]):
            self.assertIsNone(git_provenance(self.root, spec)["configuration_freeze_git_revision"])

    def test_native_ap_fixed_operating_point_coordinates_and_serialization(self) -> None:
        (self.root / "IMAGES").mkdir()
        (self.root / "ANNOTATIONS").mkdir()
        Image.new("L", (10, 10), color=64).save(self.root / "IMAGES/fixture.jpg", quality=100)
        (self.root / "ANNOTATIONS/fixture.xml").write_text(
            "<annotation><filename>fixture</filename><size><width>10</width><height>10</height></size>"
            "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>8</xmax><ymax>4</ymax></bndbox></object>"
            "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>5</ymin><xmax>4</xmax><ymax>8</ymax></bndbox></object></annotation>",
            encoding="utf-8",
        )
        dataset = NEUDETHeldOutDataset(self.root, self.manifest, run_final_test=True)
        image, target = dataset[0]
        torch.testing.assert_close(image, torch.full((3, 10, 10), 64 / 255))
        torch.testing.assert_close(target["boxes"], torch.tensor([[0., 0., 8., 4.], [0., 4., 4., 8.]]))
        model = FixedDetector()
        original_weight = model.weight.detach().clone()
        result = final_evaluation.score_dataset(
            model, dataset, torch.device("cpu"), confidence=0.30, native_score_floor=0.05,
            native_nms=0.50, detection_cap=100,
        )
        self.assertEqual(model.forwards, final_evaluation.WARMUP_PASSES + 1)
        self.assertTrue(torch.equal(original_weight, model.weight))
        self.assertIsNone(model.weight.grad)
        self.assertAlmostEqual(result.metrics.overall.map_50, 1.0)
        self.assertAlmostEqual(result.metrics.map_75, 1.0)
        self.assertAlmostEqual(result.metrics.overall.map_50_95, 1.0)
        self.assertEqual({row["confidence"] for row in result.operating_points}, {0.30})
        for row in result.operating_points:
            if row["class_name"] == "crazing":
                self.assertEqual((row["tp"], row["fp"], row["fn"], row["recall"]), (1, 0, 1, 0.5))
        for row in result.crazing_shapes:
            if row["shape"] == "wide":
                self.assertEqual(row["recall"], 1.0)
            elif row["shape"] == "non-wide":
                self.assertEqual(row["recall"], 0.0)
        self.assertEqual(result.reviews[0].predictions["scores"].numel(), 1)
        output = self.root / "synthetic-report"
        output.mkdir()
        final_evaluation.save_report(output, result, {"split": "synthetic"}, self.root)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["split"], "synthetic")
        self.assertEqual(len(summary["per_class"]), 6)
        self.assertEqual(len(summary["operating_points"]), 14)
        self.assertEqual(len(summary["crazing_shapes"]), 6)
        self.assertEqual(summary["resources"]["timed_images"], 1)
        self.assertIsNone(summary["resources"]["peak_gpu_allocated_mib"])
        self.assertEqual(summary["visual_review"]["score_threshold"], 0.30)
        self.assertTrue((output / "class-confusions.csv").is_file())
        with self.assertRaises(FileExistsError):
            final_evaluation.save_report(output, result, {"split": "synthetic"}, self.root)

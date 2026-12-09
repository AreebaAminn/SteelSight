"""CPU regression tests for the YOLO data and COCO adapters."""

import json
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase, skipUnless
from unittest.mock import patch

from PIL import Image

try:
    import torch

    from steelsight.data.detection import CLASS_TO_ID, NEUDETDetectionDataset
    from steelsight.detection.evaluate import comparison_rows
    from steelsight.detection.evaluation import CocoBoxEvaluator, DetailedMetrics, ValidationMetrics
    from steelsight.yolo.data import (
        CLASS_NAMES, MANIFEST_SHA256, export_dataset, fixed_membership, smoke_filenames, validate_membership, yolo_label,
    )
    from steelsight.yolo.evaluate import WARMUP_PASSES, evaluate_yolo, main, prediction_to_coco, run_evaluation, score_validation
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("YOLO adapter tests require the existing detection extra") from error


class YoloDataTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "raw"
        self.manifest = self.root / "manifest.json"
        self.membership = {"train": ["train.jpg"], "validation": ["val.jpg"], "test": ["never-open.jpg"]}
        self.counts = dict.fromkeys(self.membership, 1)
        self.manifest.write_text(json.dumps({"splits": self.membership}), encoding="utf-8")
        (self.dataset / "IMAGES").mkdir(parents=True)
        (self.dataset / "ANNOTATIONS").mkdir()
        for filename in ("train", "val"):
            with Image.new("L", (20, 10)) as image:
                image.save(self.dataset / "IMAGES" / f"{filename}.jpg")
            (self.dataset / "ANNOTATIONS" / f"{filename}.xml").write_text(
                f"<annotation><filename>{filename}.jpg</filename><size><width>20</width><height>10</height></size>"
                "<object><name>scratches</name><bndbox><xmin>1</xmin><ymin>3</ymin><xmax>4</xmax>"
                "<ymax>10</ymax></bndbox></object></annotation>", encoding="utf-8",
            )

    def test_export_reuses_pixel_edge_conversion_and_leaves_held_out_files_unread(self) -> None:
        originals = {path: path.read_bytes() for path in self.dataset.glob("*/*")}
        manifest_bytes = self.manifest.read_bytes()
        with (
            patch("steelsight.yolo.data.MANIFEST_SHA256", sha256(manifest_bytes).hexdigest()),
            patch("steelsight.yolo.data.SPLIT_COUNTS", self.counts),
        ):
            yaml = export_dataset(self.dataset, self.manifest, self.root / "yolo")
            self.assertEqual(json.loads(yaml.read_text())["names"], list(CLASS_NAMES))
            self.assertNotIn("test", json.loads(yaml.read_text()))
            self.assertFalse((yaml.parent / "images" / "test").exists())
            self.assertEqual((yaml.parent / "labels" / "train" / "train.txt").read_text().split(),
                             ["5", "0.1000000000", "0.6000000000", "0.2000000000", "0.8000000000"])
            self.assertEqual((yaml.parent / "images" / "val" / "val.jpg").read_bytes(),
                             originals[self.dataset / "IMAGES" / "val.jpg"])
            self.assertEqual(self.manifest.read_bytes(), manifest_bytes)
            self.assertEqual({path: path.read_bytes() for path in self.dataset.glob("*/*")}, originals)
            self.manifest.write_bytes(manifest_bytes + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fixed_membership(self.manifest)

    def test_rejects_overlaps_paths_and_incorrect_split_counts(self) -> None:
        self.assertEqual(validate_membership(self.membership, self.counts)["test"], ("never-open.jpg",))
        for holdout in (["TRAIN.JPG"], ["..\\train.jpg"], []):
            with self.subTest(holdout=holdout), self.assertRaises(ValueError):
                validate_membership({**self.membership, "test": holdout}, self.counts)

    def test_class_order_and_smoke_sampling(self) -> None:
        self.assertEqual(CLASS_NAMES, ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"))
        self.assertEqual(tuple(CLASS_TO_ID.values()), (1, 2, 3, 4, 5, 6))
        self.assertEqual(smoke_filenames([f"{name}_123.jpg" for name in reversed(CLASS_NAMES)]),
                         tuple(f"{name}_123.jpg" for name in CLASS_NAMES))
        self.assertEqual(yolo_label([0, 0, 20, 10], 1, 20, 10), "0 0.5000000000 0.5000000000 1.0000000000 1.0000000000")

    def test_rejects_invalid_boxes_and_background_id(self) -> None:
        for box, label in (([0, 0, 0, 5], 1), ([-1, 0, 1, 5], 1), ([0, 0, 21, 5], 1), ([0, 0, 1, 5], 0)):
            with self.subTest(box=box, label=label), self.assertRaises(ValueError):
                yolo_label(box, label, 20, 10)

    @skipUnless(find_spec("pycocotools") is not None, "requires the train extra")
    def test_common_coco_scoring_preserves_coordinates_and_image_scope(self) -> None:
        dataset = NEUDETDetectionDataset(self.dataset, self.manifest, "validation")
        image, truth = dataset[0]
        seen = []

        def predict(sample: torch.Tensor) -> dict[str, torch.Tensor]:
            seen.append(tuple(sample.shape))
            return prediction_to_coco(truth["boxes"], torch.tensor([5.0]), torch.tensor([0.9]), width=20, height=10)

        adapted = predict(image)
        torch.testing.assert_close(adapted["boxes"], torch.tensor([[0.0, 2.0, 4.0, 10.0]]))
        self.assertEqual(adapted["labels"].tolist(), [6])
        from_yolo, stats = score_validation(predict, dataset, [0], torch.device("cpu"))
        reference = CocoBoxEvaluator()
        reference.add((20, 10), truth, {**truth, "scores": torch.tensor([0.9])})
        comparison = comparison_rows(reference.compute_details(), from_yolo)
        self.assertEqual(len(seen), WARMUP_PASSES + 2)
        self.assertEqual(stats["timed_images"], 1)
        self.assertEqual(stats["detections_scored"], 1)
        self.assertEqual(stats["detections_by_class"], dict.fromkeys(CLASS_NAMES[:-1], 0) | {"scratches": 1})
        self.assertAlmostEqual(from_yolo.map_75, 1.0)
        self.assertEqual(comparison[-1]["delta_ap_50_95"], 0.0)

    def test_prediction_adapter_rejects_wrong_ids_and_wrong_pixel_bounds(self) -> None:
        for boxes, class_id in (([[0, 0, 22, 10]], 0), ([[0, 0, 20, 10]], 6), ([[0, 0, 20, 10]], 2.5)):
            with self.subTest(boxes=boxes, class_id=class_id), self.assertRaises(ValueError):
                prediction_to_coco(torch.tensor(boxes), torch.tensor([class_id]), torch.tensor([0.9]), width=20, height=10)
        empty = prediction_to_coco(torch.empty((0, 4)), torch.empty(0), torch.empty(0), width=20, height=10)
        self.assertEqual(tuple(empty["boxes"].shape), (0, 4))

    def test_cli_keeps_default_confidence_and_accepts_an_override(self) -> None:
        metrics = SimpleNamespace(overall=SimpleNamespace(images=1))
        with patch("steelsight.yolo.evaluate.run_evaluation", return_value=metrics) as run, redirect_stdout(StringIO()):
            for options, expected in (([], 0.05), (["--confidence", "0.001"], 0.001)):
                self.assertEqual(main(["--run", "fixture", "--output-dir", "report", *options]), 0)
                self.assertEqual(run.call_args.kwargs["confidence"], expected)

    def test_invalid_confidence_is_rejected_before_loading_the_model(self) -> None:
        dataset = NEUDETDetectionDataset(self.dataset, self.manifest, "validation")
        with patch("steelsight.yolo.evaluate.load_yolo") as load:
            for cutoff in (-0.01, 1.01, float("nan"), float("inf")):
                with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "confidence"):
                    evaluate_yolo(self.root / "missing.pt", 320, dataset, [0], torch.device("cpu"), confidence=cutoff)
            load.assert_not_called()

    def test_yolo_comparison_scores_both_checkpoints_with_identical_images_and_confidence(self) -> None:
        candidate, reference = self.root / "candidate", self.root / "reference"
        for run in (candidate, reference):
            weights = run / "ultralytics" / "weights"
            weights.mkdir(parents=True)
            state = run.name.encode()
            (weights / "best.pt").write_bytes(state)
            (run / "training.json").write_text(json.dumps({
                "manifest_sha256": MANIFEST_SHA256, "class_names": list(CLASS_NAMES),
                "dataset_dir": str(self.dataset.resolve()), "training_settings": {"imgsz": 320},
                "scope": "full_training", "checkpoint": {"sha256": sha256(state).hexdigest()},
            }), encoding="utf-8")
        metrics = DetailedMetrics(overall=ValidationMetrics(0.3, 0.2, 1), map_75=0.2, objects=1, per_class=())
        report_dir = self.root / "comparison"
        with (
            patch("steelsight.yolo.evaluate.device_info", return_value={}),
            patch("steelsight.yolo.evaluate.fixed_membership", return_value={"validation": ("val.jpg",)}),
            patch("steelsight.yolo.evaluate.evaluate_yolo", return_value=(metrics, {"score_threshold": 0.001})) as score,
        ):
            run_evaluation(candidate, self.dataset, self.manifest, report_dir, torch.device("cpu"), [],
                           smoke=False, confidence=0.001, compare_yolo_run=reference)
        candidate_call, reference_call = score.call_args_list
        self.assertEqual(candidate_call.args[0], candidate / "ultralytics" / "weights" / "best.pt")
        self.assertEqual(reference_call.args[0], reference / "ultralytics" / "weights" / "best.pt")
        self.assertEqual(candidate_call.args[1:], reference_call.args[1:])
        self.assertEqual(candidate_call.kwargs, reference_call.kwargs)
        self.assertEqual(reference_call.kwargs["confidence"], 0.001)
        self.assertTrue((report_dir / "comparison-yolo.csv").is_file())
        result = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(result["yolo26n_comparison"]["checkpoint_path"], str(reference_call.args[0].resolve()))
        self.assertEqual(result["yolo26n_comparison"]["rows"][0]["delta_ap_50_95"], 0.0)

    def test_evaluation_passes_cutoff_to_predict_and_records_it(self) -> None:
        dataset = NEUDETDetectionDataset(self.dataset, self.manifest, "validation")
        fake_cv2 = SimpleNamespace(cvtColor=lambda array, _: array, COLOR_RGB2BGR=0)
        model = SimpleNamespace(names=dict(enumerate(CLASS_NAMES)), predictor=SimpleNamespace(model=SimpleNamespace(end2end=False)))
        received = []

        def infer(image: object, *, conf: float, **settings: object) -> list[object]:
            received.append((conf, settings["iou"], settings["max_det"]))
            boxes = SimpleNamespace(xyxy=torch.tensor([[0.0, 2.0, 4.0, 10.0]]), cls=torch.tensor([5]), conf=torch.tensor([0.009]))
            return [SimpleNamespace(orig_shape=(10, 20), boxes=boxes)]

        def record(predict, samples, indices, device):
            return predict(samples[indices[0]][0]), {}

        model.predict = infer
        with (
            patch.dict("sys.modules", {"cv2": fake_cv2}),
            patch("steelsight.yolo.evaluate.load_yolo", return_value=model),
            patch("steelsight.yolo.evaluate.score_validation", side_effect=record),
        ):
            _, report = evaluate_yolo(self.root / "fixture.pt", 320, dataset, [0], torch.device("cpu"), confidence=0.001)
        self.assertEqual(received, [(0.001, 0.5, 100)])
        self.assertEqual(report["score_threshold"], 0.001)

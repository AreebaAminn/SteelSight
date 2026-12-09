"""CPU tests for detection inputs, predictor configuration, and CUDA OOM reporting."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

from PIL import Image

try:
    import torch
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    from steelsight.data.detection import CLASS_TO_ID, NEUDETTrainingDataset
    from steelsight.detection.model import build_detector, configure_input_resolution
    from steelsight.detection.smoke import main
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision"}:
        raise
    raise SkipTest("The detection tests require PyTorch and TorchVision") from error


class DetectionDatasetTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / "IMAGES"
        self.annotations = self.root / "ANNOTATIONS"
        self.images.mkdir()
        self.annotations.mkdir()
        self.manifest = self.root / "seed-42.json"
        self.write_manifest()

    def write_manifest(self, validation: str = "held_out.jpg") -> None:
        self.manifest.write_text(
            json.dumps({
                "splits": {
                    "train": ["sample.jpg", "another_train.jpg"],
                    "validation": [validation],
                    "test": ["test_image.jpg"],
                }
            }),
            encoding="utf-8",
        )

    def write_sample(self, objects: str = "", xml_width: int = 5) -> None:
        with Image.new("L", (5, 4), color=64) as image:
            image.save(self.images / "sample.jpg", quality=100)
        (self.annotations / "sample.xml").write_text(
            "<annotation><filename>sample</filename>"
            f"<size><width>{xml_width}</width><height>4</height></size>"
            f"{objects}</annotation>",
            encoding="utf-8",
        )

    def test_class_ids_reserve_zero_for_background(self) -> None:
        self.assertEqual(CLASS_TO_ID, {
            "crazing": 1,
            "inclusion": 2,
            "patches": 3,
            "pitted_surface": 4,
            "rolled-in_scale": 5,
            "scratches": 6,
        })

    def test_reads_only_requested_train_pair_and_preserves_pixel_extents(self) -> None:
        self.write_sample(
            "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
            "<xmax>5</xmax><ymax>4</ymax></bndbox></object>"
            "<object><name>scratches</name><bndbox><xmin>5</xmin><ymin>4</ymin>"
            "<xmax>5</xmax><ymax>4</ymax></bndbox></object>"
        )
        original = self.manifest.read_bytes()
        dataset = NEUDETTrainingDataset(self.root, self.manifest)

        image, target = dataset[0]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.filenames, ("sample.jpg", "another_train.jpg"))
        torch.testing.assert_close(image, torch.full((3, 4, 5), 64 / 255, dtype=torch.float32))
        torch.testing.assert_close(
            target["boxes"], torch.tensor([[0, 0, 5, 4], [4, 3, 5, 4]], dtype=torch.float32)
        )
        torch.testing.assert_close(target["labels"], torch.tensor([1, 6], dtype=torch.int64))
        self.assertEqual(self.manifest.read_bytes(), original)

    def test_zero_objects_produce_correctly_shaped_empty_targets(self) -> None:
        self.write_sample()

        _, target = NEUDETTrainingDataset(self.root, self.manifest)[0]

        torch.testing.assert_close(target["boxes"], torch.empty((0, 4), dtype=torch.float32))
        torch.testing.assert_close(target["labels"], torch.empty(0, dtype=torch.int64))

    def test_reuses_annotation_dimension_validation(self) -> None:
        self.write_sample(xml_width=4)
        dataset = NEUDETTrainingDataset(self.root, self.manifest)

        with self.assertRaisesRegex(ValueError, "XML size 4x4 differs from image 5x4"):
            dataset[0]

    def test_rejects_unknown_defect_class(self) -> None:
        self.write_sample(
            "<object><name>other</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
            "<xmax>5</xmax><ymax>4</ymax></bndbox></object>"
        )

        with self.assertRaisesRegex(ValueError, "unknown NEU-DET class 'other'"):
            NEUDETTrainingDataset(self.root, self.manifest)[0]

    def test_rejects_train_and_validation_overlap(self) -> None:
        self.write_manifest(validation="SAMPLE.JPG")

        with self.assertRaisesRegex(ValueError, "training filename 'sample.jpg' also in validation"):
            NEUDETTrainingDataset(self.root, self.manifest)

    def test_cuda_oom_exits_once_and_reports_the_failure(self) -> None:
        self.write_sample()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_name", return_value="test GPU"),
            patch("torch.manual_seed"),
            patch("torch.hub.set_dir"),
            patch(
                "steelsight.detection.smoke.build_detector",
                side_effect=torch.cuda.OutOfMemoryError("test CUDA allocation failure"),
            ) as build,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()) as errors,
        ):
            status = main(["--dataset-dir", str(self.root), "--manifest", str(self.manifest)])

        self.assertEqual(status, 1)
        self.assertIn("CUDA out of memory during the single-image step", errors.getvalue())
        build.assert_called_once()


class DetectorTests(TestCase):
    def test_input_resize_scales_images_and_boxes_and_maps_predictions_back(self) -> None:
        model = build_detector(pretrained=False).eval()
        image = torch.zeros((3, 200, 200))
        boxes = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        self.assertEqual((model.transform.min_size, model.transform.max_size), ((320,), 640))

        for resolution in (320, 640):
            with self.subTest(resolution=resolution):
                if resolution == 640:
                    configure_input_resolution(model, resolution)
                images, targets = model.transform([image], [{"boxes": boxes}])
                self.assertEqual(images.image_sizes, [(resolution, resolution)])
                self.assertEqual(tuple(images.tensors.shape), (1, 3, resolution, resolution))
                assert targets is not None
                torch.testing.assert_close(targets[0]["boxes"], boxes * (resolution / 200))
                restored = model.transform.postprocess(targets, images.image_sizes, [(200, 200)])
                torch.testing.assert_close(restored[0]["boxes"], boxes)

    def test_loads_coco_weights_and_replaces_the_predictor(self) -> None:
        old_predictor = FastRCNNPredictor(16, 91)
        original = SimpleNamespace(roi_heads=SimpleNamespace(box_predictor=old_predictor))

        with patch(
            "steelsight.detection.model.fasterrcnn_mobilenet_v3_large_320_fpn", return_value=original
        ) as factory:
            model = build_detector()

        factory.assert_called_once_with(
            weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1,
            trainable_backbone_layers=1,
        )
        predictor = model.roi_heads.box_predictor
        self.assertIsInstance(predictor, FastRCNNPredictor)
        self.assertEqual(predictor.cls_score.in_features, 16)
        self.assertEqual(predictor.cls_score.out_features, 7)
        self.assertEqual(predictor.bbox_pred.out_features, 7 * 4)

    def test_two_stages_keep_the_same_pretrained_detector_and_head_size(self) -> None:
        original = SimpleNamespace(roi_heads=SimpleNamespace(box_predictor=FastRCNNPredictor(16, 91)))
        with patch(
            "steelsight.detection.model.fasterrcnn_mobilenet_v3_large_320_fpn", return_value=original
        ) as factory:
            model = build_detector(trainable_backbone_stages=2)

        factory.assert_called_once_with(
            weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1,
            trainable_backbone_layers=2,
        )
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, 7)

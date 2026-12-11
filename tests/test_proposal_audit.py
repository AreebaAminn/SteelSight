"""Exercise the validation-only proposal audit with small CPU fixtures."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

from PIL import Image

try:
    import torch
    from torch import Tensor, nn
    from torchvision.models.detection.transform import GeneralizedRCNNTransform  # type: ignore[import-untyped]

    from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
    from steelsight.detection.proposal_audit import (
        AuditConfig,
        audit_boxes,
        audit_image,
        run_audit,
        summarize,
    )
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Proposal audit tests require the detection extra") from error

CRAZING = CLASS_TO_ID["crazing"]
PATCHES = CLASS_TO_ID["patches"]


class ProposalModule(nn.Module):
    nms_thresh = 0.7
    score_thresh = 0.05

    def pre_nms_top_n(self) -> int:
        return 150

    def post_nms_top_n(self) -> int:
        return 150

    def forward(self, images: object, features: object, targets: list[DetectionTarget]) -> tuple[list[Tensor], dict[str, Tensor]]:
        if self.training or not torch.is_inference_mode_enabled():
            raise AssertionError("Expected inference mode with evaluation settings")
        return [torch.tensor([[10.0, 5.0, 25.0, 15.0]])], {}


class TransformDetector(nn.Module):
    """Use TorchVision's real resize and postprocess with fixed single-image outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.transform = GeneralizedRCNNTransform(21, 50, [0.0] * 3, [1.0] * 3)
        self.rpn = ProposalModule()
        self.roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100)

    def forward(self, images: list[Tensor], targets: list[DetectionTarget]) -> list[DetectionTarget]:
        original_size = [(image.shape[-2], image.shape[-1]) for image in images]
        transformed, resized_targets = self.transform(images, targets)
        proposals, _ = self.rpn(transformed, {}, resized_targets)
        prediction = {"boxes": proposals[0], "labels": torch.tensor([CRAZING]), "scores": torch.tensor([0.30])}
        restored: list[DetectionTarget] = self.transform.postprocess([prediction], transformed.image_sizes, original_size)
        return restored


class ProposalAuditTests(TestCase):
    def test_uses_transformed_targets_for_rpn_and_original_coordinates_for_shape_and_final(self) -> None:
        model = TransformDetector().eval()
        # Resize 40×20 to 42×21. The proposal is fixed in the transformed coordinate system.
        image = torch.zeros((3, 20, 40))
        original = torch.tensor([[10.0, 5.0, 25.0, 15.0]]) / (21 / 20)
        target = {"boxes": original.clone(), "labels": torch.tensor([CRAZING])}
        result, = audit_image(model, "image.jpg", image, target, torch.device("cpu"))

        self.assertAlmostEqual(result.max_proposal_iou, 1.0, places=5)
        assert result.final_match_iou_75 is not None
        self.assertAlmostEqual(result.final_match_iou_75, 1.0, places=5)
        self.assertEqual(result.xmin, original[0, 0].item())
        torch.testing.assert_close(target["boxes"], original)

    def test_empty_proposals_and_empty_predictions_produce_zero_recall(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 15.0, 10.0]])
        targets = {"boxes": boxes, "labels": torch.tensor([CRAZING])}
        empty = {"boxes": boxes[:0], "labels": torch.empty(0, dtype=torch.int64), "scores": torch.empty(0)}
        results = audit_boxes("empty.jpg", targets, boxes * 2, boxes[:0], empty)
        self.assertEqual(results[0].max_proposal_iou, 0.0)
        self.assertEqual(results[0].shape, "wide")
        wide, _, non_wide, _ = summarize(results)
        self.assertEqual((wide.gt_count, wide.rpn_matched, wide.final_matched, wide.final_missed_without_proposal), (1, 0, 0, 1))
        self.assertIsNone(non_wide.rpn_recall_pct)

    def test_oracle_is_class_agnostic_and_final_matching_uses_both_shape_groups_once(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 15.0, 10.0], [0.0, 0.0, 13.0, 10.0], [20.0, 0.0, 25.0, 10.0]])
        labels = torch.tensor([CRAZING, CRAZING, PATCHES])
        resized = boxes * torch.tensor([2.0, 3.0, 2.0, 3.0])
        # Identical proposals overlap both crazing targets and should recall each target only once.
        proposals = resized[[0, 0, 2]]
        prediction = {
            "boxes": boxes[[0, 1, 1]], "labels": torch.tensor([CRAZING, PATCHES, CRAZING]),
            "scores": torch.tensor([0.30, 0.99, 0.29]),
        }
        results = audit_boxes("mixed.jpg", {"boxes": boxes, "labels": labels}, resized, proposals, prediction)
        self.assertEqual([(row.gt_index, row.shape) for row in results], [(0, "wide"), (1, "non-wide")])
        self.assertAlmostEqual(results[1].max_proposal_iou, 13 / 15)
        wide, _, non_wide, non_wide_tight = summarize(results)
        self.assertEqual((wide.rpn_matched, wide.final_matched), (1, 1))
        self.assertEqual((non_wide.rpn_matched, non_wide.final_matched, non_wide.final_missed_with_proposal), (1, 0, 1))
        self.assertEqual(non_wide_tight.rpn_matched, 1)

    def test_tighter_final_match_restarts_same_score_order(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        target = {"boxes": boxes, "labels": torch.tensor([CRAZING])}
        prediction = {
            "boxes": torch.tensor([[0.0, 0.0, 6.0, 10.0], [0.0, 0.0, 10.0, 10.0]]),
            "labels": torch.tensor([CRAZING, CRAZING]), "scores": torch.tensor([0.80, 0.80]),
        }
        result, = audit_boxes("ties.jpg", target, boxes, boxes[:0], prediction)
        assert result.final_match_iou_50 is not None
        self.assertAlmostEqual(result.final_match_iou_50, 0.6)
        self.assertEqual(result.final_match_iou_75, 1.0)
        self.assertEqual(summarize([result])[-1].final_matched_without_proposal, 1)

    def test_report_uses_only_validation_and_passes_manifest_hash_to_checkpoint_loader(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            (raw / "IMAGES").mkdir(parents=True)
            (raw / "ANNOTATIONS").mkdir()
            Image.new("L", (40, 20)).save(raw / "IMAGES" / "validation.jpg")
            (raw / "ANNOTATIONS" / "validation.xml").write_text(
                "<annotation><filename>validation.jpg</filename><size><width>40</width><height>20</height></size>"
                "<object><name>crazing</name><bndbox><xmin>11</xmin><ymin>6</ymin><xmax>25</xmax>"
                "<ymax>15</ymax></bndbox></object></annotation>", encoding="utf-8",
            )
            manifest = root / "split.json"
            manifest.write_text(json.dumps({"splits": {
                "train": ["absent-train.jpg"], "validation": ["validation.jpg"], "test": ["absent-test.jpg"],
            }}), encoding="utf-8")
            output = root / "report"
            checkpoint = root / "best.pt"
            model = TransformDetector().eval()
            with patch("steelsight.detection.proposal_audit.load_checkpoint", return_value=(model, {"epoch": 1, "dry_run": False})) as load:
                run_audit(AuditConfig(checkpoint, raw, manifest, output, "cpu"))
            load.assert_called_once_with(checkpoint, sha256(manifest.read_bytes()).hexdigest(), torch.device("cpu"))
            report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["images"]), ("validation", 1))
            self.assertEqual([record["image"] for record in report["ground_truth"]], ["validation.jpg"])
            with (output / "per-ground-truth.csv").open(encoding="utf-8", newline="") as file:
                records = list(csv.DictReader(file))
            self.assertEqual([record["image"] for record in records], ["validation.jpg"])
            self.assertTrue((output / "summary.csv").is_file())

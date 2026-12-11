"""Verify coordinate handling, candidate filters, and matched ROI audit outcomes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch

from PIL import Image

try:
    import torch

    from steelsight.detection.proposal_audit import CLASS_ID, AuditConfig
    from steelsight.detection.roi_audit import (
        analyze_image,
        final_matches,
        run_audit,
        shape_group,
        summarize,
        trace_filters,
    )
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("ROI audit tests require the detection extra") from error


class RoiAuditTests(TestCase):
    def test_shape_thresholds_and_original_geometry(self) -> None:
        self.assertEqual([shape_group(ratio) for ratio in (2 / 3, 1.0, 1.5)], ["tall", "balanced", "wide"])
        original = torch.tensor([[1.0, 2.0, 7.0, 6.0]])
        resize = torch.tensor([2.0, 3.0, 2.0, 3.0])
        resized = original * resize
        trace = trace_filters(resized[:, None].expand(1, 3, 4), torch.tensor([[0.15, 0.8, 0.05]]),
                              (40, 40), score_floor=0.05, nms_iou=0.5, cap=10)
        final = {**trace.final_resized, "boxes": trace.final_resized["boxes"] / resize}
        rows = analyze_image("sample.jpg", {"boxes": original, "labels": torch.tensor([CLASS_ID])}, resized, resized, trace, final)
        first = rows[0]
        self.assertEqual((first["shape"], first["area_px2"], first["max_proposal_iou"]), ("wide", 24.0, 1.0))
        self.assertEqual((first["final_match_iou"], first["final_match_proposal_index"]), (1.0, 0))
        self.assertTrue(first["from_qualifying_proposal_final_matched"])

    def test_empty_proposals_and_empty_final_detections(self) -> None:
        gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        trace = trace_filters(torch.empty((0, 3, 4)), torch.empty((0, 3)), (20, 20), score_floor=0.05, nms_iou=0.5, cap=10)
        rows = analyze_image("empty.jpg", {"boxes": gt, "labels": torch.tensor([CLASS_ID])}, gt, gt[:0], trace, trace.final_resized)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["max_proposal_iou"], 0.0)
        self.assertEqual(rows[0]["outcome"], "no_qualifying_proposal")
        self.assertEqual(summarize(rows)[-1]["final_matched"], 0)

    def test_native_score_size_nms_and_cap_preserve_class_indices(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [15.0, 0.0, 15.0, 5.0]])
        scores = torch.tensor([[0.0, 0.8, 0.4], [0.0, 0.5, 0.05], [0.0, 0.9, 0.0]])
        trace = trace_filters(boxes[:, None].expand(3, 3, 4), scores, (20, 20), score_floor=0.05, nms_iou=0.5, cap=1)
        self.assertEqual(trace.after_size_filter.tolist(), [[False, True, True], [False, True, False], [False, False, False]])
        self.assertEqual(trace.after_nms.tolist(), [[False, True, True], [False, False, False], [False, False, False]])
        self.assertEqual(trace.final_indices.tolist(), [1])

    def test_final_matching_is_same_class_inclusive_and_one_to_one(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 8.0, 10.0]])
        prediction = {"boxes": boxes[[0, 1, 1]], "scores": torch.tensor([0.30, 0.29, 0.99]), "labels": torch.tensor([1, 1, 2])}
        self.assertEqual(final_matches(boxes, prediction, 0.5), {0: (1.0, 0)})

    def test_outcomes_require_agreement_between_geometry_and_scores(self) -> None:
        gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        localized = [0.0, 0.0, 10.0, 10.0]
        misplaced = [12.0, 12.0, 19.0, 19.0]
        for box, score, alternate, cap, expected in (
            (localized, 0.29, 0.10, 10, "low_confidence"),
            (localized, 0.29, 0.50, 10, "classification_confusion"),
            (misplaced, 0.40, 0.10, 10, "roi_localization_failure"),
            (misplaced, 0.40, 0.50, 10, "ambiguous"),
            (localized, 0.30, 0.50, 0, "nms_or_filtering"),
        ):
            with self.subTest(expected=expected):
                trace = trace_filters(torch.tensor([[localized, box, localized]]), torch.tensor([[0.0, score, alternate]]),
                                      (20, 20), score_floor=0.05, nms_iou=0.5, cap=cap)
                result = analyze_image("sample.jpg", {"boxes": gt, "labels": torch.tensor([CLASS_ID])}, gt, gt, trace, trace.final_resized)[0]
                self.assertEqual(result["outcome"], expected)

    def test_audit_reads_validation_only(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw/IMAGES").mkdir(parents=True)
            (root / "raw/ANNOTATIONS").mkdir()
            Image.new("L", (20, 20)).save(root / "raw/IMAGES/val.jpg")
            (root / "raw/ANNOTATIONS/val.xml").write_text(
                "<annotation><filename>val.jpg</filename><size><width>20</width><height>20</height></size>"
                "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax>"
                "<ymax>10</ymax></bndbox></object></annotation>", encoding="utf-8",
            )
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"splits": {"train": ["missing-train.jpg"], "validation": ["val.jpg"],
                                                       "test": ["missing-test.jpg"]}}), encoding="utf-8")
            gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
            trace = trace_filters(gt[:, None].expand(1, 3, 4), torch.tensor([[0.1, 0.8, 0.1]]),
                                  (20, 20), score_floor=0.05, nms_iou=0.5, cap=10)
            model = Mock(return_value=[trace.final_resized])
            model.roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=10)
            model.rpn = SimpleNamespace(pre_nms_top_n=lambda: 150, post_nms_top_n=lambda: 150, nms_thresh=0.7, score_thresh=0.05)
            with (
                patch("steelsight.detection.roi_audit.load_checkpoint", return_value=(model, {"epoch": 28, "dry_run": False})),
                patch("steelsight.detection.roi_audit.observe", return_value=(gt, gt, trace, trace.final_resized, (20, 20))) as observe,
            ):
                run_audit(AuditConfig(root / "best.pt", root / "raw", manifest, root / "out", "cpu"))
            observe.assert_called_once()
            report = json.loads((root / "out/summary.json").read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["images"]), ("validation", 1))
            self.assertEqual(list(json.loads((root / "out/image-evidence.json").read_text(encoding="utf-8"))), ["val.jpg"])

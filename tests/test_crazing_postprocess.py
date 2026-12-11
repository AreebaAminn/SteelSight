"""Test class-specific postprocessing and operating-point matching."""

from unittest import SkipTest, TestCase

try:
    import torch

    from steelsight.detection.crazing_postprocess import (
        PostprocessingConfig,
        match_counts,
        operating_rows,
        postprocess_candidates,
    )
    from steelsight.detection.model import build_detector
    from steelsight.detection.roi_audit import trace_filters
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Crazing postprocessing tests require the detection extra") from error


class CrazingPostprocessingTests(TestCase):
    def test_native_roi_parity_with_class_specific_decoding_and_clipping(self) -> None:
        roi = build_detector(pretrained=False).eval().roi_heads
        proposals = [torch.tensor([[-2.0, 0.0, 10.0, 10.0], [2.0, 0.0, 12.0, 10.0], [20.0, 20.0, 21.0, 21.0]])]
        logits = torch.tensor([[1.0, 3.0, 2.0], [0.0, 2.5, 2.0], [0.0, 1.0, 1.0]])
        regression = torch.zeros((3, 12))
        regression[1, 8] = 3.0
        size = (20, 20)
        boxes, scores, labels = roi.postprocess_detections(logits, regression, proposals, [size])
        decoded = roi.box_coder.decode(regression, proposals)
        trace = trace_filters(decoded, logits.softmax(-1), size, score_floor=roi.score_thresh,
                              nms_iou=roi.nms_thresh, cap=roi.detections_per_img)
        actual = postprocess_candidates(trace, PostprocessingConfig(roi.nms_thresh), native_nms_iou=roi.nms_thresh,
                                        cap=roi.detections_per_img)
        self.assertEqual(trace.boxes[0, 1, 0].item(), 0.0)
        self.assertNotEqual(trace.boxes[1, 1].tolist(), trace.boxes[1, 2].tolist())
        for name, expected in (("boxes", boxes[0]), ("scores", scores[0]), ("labels", labels[0])):
            torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)

    def test_relaxing_nms_recovers_a_previously_suppressed_crazing_candidate_only(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [2.0, 0.0, 12.0, 10.0]])
        scores = torch.tensor([[0.1, 0.6, 0.3], [0.3, 0.5, 0.2]])
        trace = trace_filters(boxes[:, None].expand(2, 3, 4), scores, (20, 20), score_floor=0.05, nms_iou=0.5, cap=100)
        self.assertTrue(trace.after_size_filter[1, 1])
        self.assertFalse(trace.after_nms[1, 1])
        relaxed = postprocess_candidates(trace, PostprocessingConfig(0.7), native_nms_iou=0.5, cap=100)
        self.assertEqual(relaxed["labels"].tolist(), [1, 1, 2])
        torch.testing.assert_close(relaxed["boxes"][1], boxes[1])

    def test_operating_cutoff_is_inclusive_and_keeps_other_classes(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [11.0, 0.0, 19.0, 10.0]])
        scores = torch.tensor([[0.60, 0.30, 0.10], [0.70, 0.29, 0.01]])
        trace = trace_filters(boxes[:, None].expand(2, 3, 4), scores, (20, 20), score_floor=0.05, nms_iou=0.5, cap=3)
        kept = postprocess_candidates(trace, PostprocessingConfig(0.7, 0.30), native_nms_iou=0.5, cap=3)
        self.assertEqual(kept["labels"].tolist(), [1, 2])
        torch.testing.assert_close(kept["scores"], torch.tensor([0.30, 0.10]))

    def test_variant_merge_breaks_score_ties_by_candidate_order_and_applies_cap(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [12.0, 0.0, 19.0, 10.0]])
        scores = torch.tensor([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5]])
        trace = trace_filters(boxes[:, None].expand(2, 3, 4), scores, (20, 20), score_floor=0.05, nms_iou=0.5, cap=100)
        for _ in range(2):
            kept = postprocess_candidates(trace, PostprocessingConfig(0.8), native_nms_iou=0.5, cap=3)
            self.assertEqual(kept["labels"].tolist(), [1, 2, 1])
            torch.testing.assert_close(kept["boxes"], boxes[[0, 0, 1]])

    def test_matching_shares_detections_across_shapes_and_counts_false_positives(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 15.0, 10.0], [0.0, 0.0, 12.0, 10.0], [20.0, 0.0, 26.0, 10.0]])
        target = {"boxes": boxes[:2], "labels": torch.tensor([1, 1])}
        detections = {"boxes": boxes[[0, 2, 1]], "labels": torch.tensor([1, 1, 2]), "scores": torch.tensor([0.8, 0.5, 0.9])}
        counts = match_counts(target, detections)
        self.assertEqual(counts[0.50, "overall"], {"gt": 2, "tp": 1, "fp": 1})
        self.assertEqual(counts[0.75, "wide"], {"gt": 1, "tp": 1, "fp": 0})
        self.assertEqual(counts[0.75, "non-wide"], {"gt": 1, "tp": 0, "fp": 1})
        row, = operating_rows({(0.5, 0.3, 0.5, "overall"): counts[0.50, "overall"]})
        self.assertEqual((row["precision"], row["recall"], row["f1"]), (0.5, 0.5, 0.5))

    def test_empty_roi_candidates_produce_no_predictions(self) -> None:
        trace = trace_filters(torch.empty((0, 3, 4)), torch.empty((0, 3)), (20, 20), score_floor=0.05, nms_iou=0.5, cap=100)
        kept = postprocess_candidates(trace, PostprocessingConfig(0.8), native_nms_iou=0.5, cap=100)
        self.assertEqual(tuple(kept["boxes"].shape), (0, 4))

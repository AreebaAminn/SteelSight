"""Test native-score crazing curves and recall target selection on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase
from unittest.mock import patch

try:
    import torch

    from steelsight.data.detection import CLASS_TO_ID, DetectionTarget
    from steelsight.detection.matched_recall import (
        ANCHOR,
        CRAZING,
        CrazingSweep,
        highest_threshold,
        run_comparison,
    )
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("Matched-recall tests require the detection extra") from error

Box = tuple[float, float, float, float]
FIRST: Box = (0, 0, 10, 10)
SECOND: Box = (5, 0, 15, 10)
WIDE: Box = (30, 0, 45, 10)
FAR: Box = (60, 0, 70, 10)


def target(boxes: list[Box], labels: list[int] | None = None) -> DetectionTarget:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float64).reshape(-1, 4),
        "labels": torch.tensor([CRAZING] * len(boxes) if labels is None else labels, dtype=torch.long),
    }


def prediction(boxes: list[Box], scores: list[float], labels: list[int] | None = None) -> DetectionTarget:
    return {**target(boxes, labels), "scores": torch.tensor(scores, dtype=torch.float64)}


class MatchedRecallTests(TestCase):
    def test_unsorted_scores_and_prediction_and_ground_truth_ties(self) -> None:
        shared: Box = (2.5, 0, 12.5, 10)
        for tied, expected in (((shared, FIRST), 1), ((FIRST, shared), 2)):
            with self.subTest(tied=tied):
                sweep = CrazingSweep()
                sweep.add(target([FIRST, SECOND]), prediction([SECOND, *tied], [0.4, 0.8, 0.8]))
                curve = sweep.curve(0.50)
                high, = [point for point in curve if point.confidence == 0.8]
                self.assertEqual((high.tp, high.fp, high.fn), (expected, 2 - expected, 2 - expected))
                self.assertEqual(curve[-1].tp, 2)

    def test_duplicates_and_cross_image_predictions_cannot_reuse_ground_truth(self) -> None:
        sweep = CrazingSweep()
        sweep.add(target([WIDE]), prediction([WIDE, WIDE, WIDE], [0.8, 0.7, 0.99], [CRAZING, CRAZING, CLASS_TO_ID["patches"]]))
        sweep.add(target([]), prediction([WIDE], [0.9]))
        row = sweep.curve(0.75)[-1]
        self.assertEqual((row.tp, row.fp, row.fn, row.wide_tp, row.non_wide_tp), (1, 2, 0, 1, 0))
        self.assertEqual(row.wide_recall, 1.0)
        self.assertIsNone(row.non_wide_recall)

    def test_inclusive_confidence_and_iou_boundaries_and_shapes(self) -> None:
        sweep = CrazingSweep()
        loose: Box = (0, 0, 5, 10)
        sweep.add(target([FIRST, WIDE]), prediction([loose, WIDE], [ANCHOR, ANCHOR - 1e-8]))
        lo, hi = (next(p for p in sweep.curve(iou) if p.confidence == ANCHOR) for iou in (0.50, 0.75))
        self.assertEqual((lo.tp, lo.fp, lo.fn, lo.wide_recall, lo.non_wide_recall), (1, 0, 1, 0.0, 1.0))
        self.assertEqual((hi.tp, hi.fp, hi.fn), (0, 1, 2))
        self.assertEqual(sweep.curve(0.75)[-1].wide_recall, 1.0)

    def test_highest_threshold_and_global_score_tie_can_overshoot_target(self) -> None:
        sweep = CrazingSweep()
        sweep.add(target([FIRST, WIDE]), prediction([FIRST, WIDE, FAR], [0.6, 0.6, 0.5]))
        point = highest_threshold(sweep.curve(0.50), 1)
        self.assertEqual((point.confidence, point.tp, point.fp, point.recall), (0.6, 2, 0, 1.0))

    def test_unreachable_target_uses_highest_threshold_at_maximum_recall(self) -> None:
        sweep = CrazingSweep()
        sweep.add(target([FIRST, WIDE]), prediction([FIRST, FAR], [0.6, 0.5]))
        point = highest_threshold(sweep.curve(0.50), 2)
        self.assertEqual((point.confidence, point.tp, point.fp, point.recall), (0.6, 1, 0, 0.5))

    def test_zero_predictions(self) -> None:
        sweep = CrazingSweep()
        sweep.add(target([FIRST]), prediction([], []))
        self.assertEqual([p.confidence for p in sweep.curve(0.50)], [1.0, ANCHOR])
        point = highest_threshold(sweep.curve(0.50), 1)
        self.assertEqual((point.confidence, point.tp, point.fp, point.fn), (1.0, 0, 0, 1))
        self.assertEqual((point.precision, point.recall, point.f1), (0.0, 0.0, 0.0))

    def test_comparison_loads_and_infers_each_checkpoint_once_on_validation(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            output = root / "reports"
            control, candidate = root / "control.pt", root / "candidate.pt"
            with (
                patch("steelsight.detection.matched_recall.NEUDETDetectionDataset", return_value=[None]) as dataset,
                patch("steelsight.detection.matched_recall.load_checkpoint", side_effect=[(object(), {"epoch": 32}), (object(), {"epoch": 33})]) as load,
                patch("steelsight.detection.matched_recall.detector_postprocessing", return_value={"score_floor": 0.05}),
                patch("steelsight.detection.matched_recall.infer_detections", side_effect=[
                    iter([(None, target([FIRST]), prediction([FIRST], [0.5]))]),
                    iter([(None, target([FIRST]), prediction([], []))]),
                ]) as infer,
                patch("steelsight.detection.matched_recall._plot"),
            ):
                run_comparison(control, candidate, dataset_dir=root / "raw", manifest=manifest, output=output, device_name="cpu")
            self.assertEqual(dataset.call_args.kwargs["split"], "validation")
            self.assertEqual([call.args[0] for call in load.call_args_list], [control, candidate])
            self.assertEqual(infer.call_count, 2)
            self.assertTrue((output / "matched-recall.csv").is_file())

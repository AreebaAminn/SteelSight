"""Verify ROI target weighting against the native TorchVision objective."""

from unittest import SkipTest, TestCase
from unittest.mock import patch

try:
    import torch
    from torch.nn import functional as F

    from steelsight.data.detection import CLASS_TO_ID, NUM_CLASSES
    from steelsight.detection.engine import train_batch
    from steelsight.detection.model import build_detector
    from steelsight.detection.roi_classification import (
        CRAZING_ID,
        crazing_weighted_cross_entropy,
        forward_with_crazing_weight,
    )
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision"}:
        raise
    raise SkipTest("ROI classification tests require the detection extra") from error


class CrazingClassificationTests(TestCase):
    def test_weight_one_is_exactly_native_in_loss_and_gradient(self) -> None:
        logits = torch.arange(3 * NUM_CLASSES, dtype=torch.float32).reshape(3, NUM_CLASSES).requires_grad_()
        labels = torch.tensor([0, CRAZING_ID, CLASS_TO_ID["patches"]])
        original = F.cross_entropy(logits, labels)
        actual = crazing_weighted_cross_entropy(logits, labels, 1.0)
        self.assertTrue(torch.equal(actual, original))
        self.assertTrue(torch.equal(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(original, logits)[0]))

    def test_candidate_changes_only_crazing_target_contributions_and_gradients(self) -> None:
        logits = torch.arange(4 * NUM_CLASSES, dtype=torch.float64).reshape(4, NUM_CLASSES).requires_grad_()
        labels = torch.tensor([0, CRAZING_ID, CLASS_TO_ID["patches"], CRAZING_ID])
        actual = crazing_weighted_cross_entropy(logits, labels, 1.5)
        raw_terms = F.cross_entropy(logits, labels, reduction="none")
        expected = (raw_terms.sum() + 0.5 * raw_terms[labels == CRAZING_ID].sum()) / labels.numel()
        torch.testing.assert_close(actual, expected)
        raw_gradient, = torch.autograd.grad(raw_terms.mean(), logits)
        weighted_gradient, = torch.autograd.grad(actual, logits)
        for index, multiplier in enumerate((1.0, 1.5, 1.0, 1.5)):
            torch.testing.assert_close(weighted_gradient[index], raw_gradient[index] * multiplier)

    def test_real_detector_replaces_only_classifier_and_restores_roi_methods(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = build_detector(pretrained=False)
            model.train()
            model.transform.min_size = (64,)
            images = [torch.rand(3, 64, 64)]
            targets = [{"boxes": torch.tensor([[8., 10., 32., 40.]]), "labels": torch.tensor([CRAZING_ID])}]
            rng = torch.get_rng_state()
            original = model(images, targets)
            torch.set_rng_state(rng)
            observed, classifier = forward_with_crazing_weight(model, images, targets, 1.5)
            self.assertEqual(set(original), {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"})
            for name, loss in original.items():
                torch.testing.assert_close(observed[name], loss, rtol=0, atol=0)
            self.assertGreater(classifier.item(), original["loss_classifier"].item())

            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            torch.set_rng_state(rng)
            raw, total = train_batch(
                model, optimizer, (images, targets), torch.device("cpu"), roi_box_loss_weight=2.0,
                crazing_roi_classification_weight=1.5,
            )
            for name, loss in original.items():
                torch.testing.assert_close(raw[name], loss.detach(), rtol=0, atol=0)
            expected = classifier + 2 * original["loss_box_reg"] + original["loss_objectness"] + original["loss_rpn_box_reg"]
            torch.testing.assert_close(total, expected.detach())

            with (
                patch.object(model, "forward", side_effect=RuntimeError("failed forward")),
                self.assertRaisesRegex(RuntimeError, "failed forward"),
            ):
                forward_with_crazing_weight(model, images, targets, 1.5)
            self.assertNotIn("select_training_samples", vars(model.roi_heads))
            self.assertFalse(model.roi_heads.box_predictor._forward_hooks)

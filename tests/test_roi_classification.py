"""Verify ROI classification objectives against the native TorchVision losses."""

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
        forward_with_roi_classification_loss,
        roi_classification_loss,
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
        actual = roi_classification_loss(logits, labels, gamma=0.0)
        self.assertTrue(torch.equal(actual, original))
        self.assertTrue(torch.equal(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(original, logits)[0]))

    def test_candidate_changes_only_crazing_target_contributions_and_gradients(self) -> None:
        logits = torch.arange(4 * NUM_CLASSES, dtype=torch.float64).reshape(4, NUM_CLASSES).requires_grad_()
        labels = torch.tensor([0, CRAZING_ID, CLASS_TO_ID["patches"], CRAZING_ID])
        actual = roi_classification_loss(logits, labels, 1.5)
        raw_terms = F.cross_entropy(logits, labels, reduction="none")
        expected = (raw_terms.sum() + 0.5 * raw_terms[labels == CRAZING_ID].sum()) / labels.numel()
        torch.testing.assert_close(actual, expected)
        raw_gradient, = torch.autograd.grad(raw_terms.mean(), logits)
        weighted_gradient, = torch.autograd.grad(actual, logits)
        for index, multiplier in enumerate((1.0, 1.5, 1.0, 1.5)):
            torch.testing.assert_close(weighted_gradient[index], raw_gradient[index] * multiplier)

    def test_focal_loss_and_gradients_match_the_formula(self) -> None:
        logits = torch.arange(4 * NUM_CLASSES, dtype=torch.float64).reshape(4, NUM_CLASSES).div(4).requires_grad_()
        labels = torch.tensor([0, CRAZING_ID, CLASS_TO_ID["patches"], CRAZING_ID])
        ce = F.cross_entropy(logits, labels, reduction="none")
        probabilities = logits.softmax(dim=1)[torch.arange(labels.numel()), labels]
        terms = (1 - probabilities).square() * ce
        for weight in (1.0, 1.5):
            with self.subTest(weight=weight):
                expected = (terms * logits.new_tensor([1.0, weight, 1.0, weight])).mean()
                actual = roi_classification_loss(logits, labels, weight, gamma=2.0)
                torch.testing.assert_close(actual, expected)
                expected_gradient, = torch.autograd.grad(expected, logits, retain_graph=True)
                actual_gradient, = torch.autograd.grad(actual, logits)
                torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_focal_backward_is_finite_at_saturated_probabilities(self) -> None:
        logits = torch.tensor([[0., -1000., -1000.], [-80., 0., -80.], [0., -1000., -1000.]], requires_grad=True)
        labels = torch.tensor([1, 0, 0])
        for gamma in (0.5, 2.0):
            with self.subTest(gamma=gamma):
                loss = roi_classification_loss(logits, labels, gamma=gamma)
                gradient, = torch.autograd.grad(loss, logits)
                self.assertTrue(torch.isfinite(loss).item())
                self.assertTrue(torch.isfinite(gradient).all().item())
                torch.testing.assert_close(loss, logits.new_tensor((1000.0 + 80.0) / 3))
                torch.testing.assert_close(gradient[2], torch.zeros_like(gradient[2]), rtol=0, atol=0)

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
            self.assertEqual(set(original), {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"})
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            classifier_weight = model.roi_heads.box_predictor.cls_score.weight
            original_gradient, = torch.autograd.grad(original["loss_classifier"], classifier_weight, retain_graph=True)
            torch.set_rng_state(rng)
            raw, _ = train_batch(model, optimizer, (images, targets), torch.device("cpu"), roi_focal_gamma=0.0)
            torch.testing.assert_close(raw["loss_classifier"], original["loss_classifier"].detach(), rtol=0, atol=0)
            torch.testing.assert_close(classifier_weight.grad, original_gradient, rtol=0, atol=0)
            for gamma, weight in ((0.0, 1.5), (2.0, 1.0)):
                with self.subTest(gamma=gamma, weight=weight):
                    torch.set_rng_state(rng)
                    observed, classifier = forward_with_roi_classification_loss(model, images, targets, weight, gamma=gamma)
                    self.assertNotIn("select_training_samples", vars(model.roi_heads))
                    self.assertFalse(model.roi_heads.box_predictor._forward_hooks)
                    for name, loss in original.items():
                        torch.testing.assert_close(observed[name], loss, rtol=0, atol=0)
                    if gamma == 0.0:
                        self.assertGreater(classifier.item(), original["loss_classifier"].item())
                    else:
                        self.assertLess(classifier.item(), original["loss_classifier"].item())
                    torch.set_rng_state(rng)
                    raw, total = train_batch(
                        model, optimizer, (images, targets), torch.device("cpu"), roi_box_loss_weight=2.0,
                        crazing_roi_classification_weight=weight, roi_focal_gamma=gamma,
                    )
                    for name, loss in original.items():
                        torch.testing.assert_close(raw[name], loss.detach(), rtol=0, atol=0)
                    expected = classifier + 2 * original["loss_box_reg"] + original["loss_objectness"] + original["loss_rpn_box_reg"]
                    torch.testing.assert_close(total, expected.detach())

            with (
                patch.object(model, "forward", side_effect=RuntimeError("failed forward")),
                self.assertRaisesRegex(RuntimeError, "failed forward"),
            ):
                forward_with_roi_classification_loss(model, images, targets, 1.0, gamma=2.0)
            self.assertNotIn("select_training_samples", vars(model.roi_heads))
            self.assertFalse(model.roi_heads.box_predictor._forward_hooks)

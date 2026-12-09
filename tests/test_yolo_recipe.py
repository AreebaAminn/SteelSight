"""Regression tests for the YOLO26n training recipes and cosine schedule."""

import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase, skipUnless
from unittest.mock import patch

try:
    import torch

    from steelsight.yolo.train import AUGMENTATION, BASELINE, COSINE_40, train_yolo, training_settings
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy"}:
        raise
    raise SkipTest("YOLO recipe tests require the existing detection extra") from error


class YoloRecipeTests(TestCase):
    def test_baseline_preserves_the_original_defaults_and_allows_existing_overrides(self) -> None:
        settings = training_settings(BASELINE, size=320)
        self.assertEqual((settings["epochs"], settings["lr0"], settings["lrf"], settings["warmup_epochs"]), (10, 0.001, 1, 0))
        self.assertFalse(settings["cos_lr"])
        self.assertFalse(settings["plots"])
        self.assertEqual({key: settings[key] for key in AUGMENTATION}, dict.fromkeys(AUGMENTATION, 0.0))
        alternative = training_settings(BASELINE, size=640, epochs=5)
        self.assertEqual((alternative["imgsz"], alternative["epochs"]), (640, 5))

    def test_cosine_recipe_resolves_fixed_reproducible_training_settings(self) -> None:
        settings = training_settings(COSINE_40, size=320)
        expected = {
            "imgsz": 320, "epochs": 40, "batch": 1, "amp": False, "seed": 42, "workers": 0,
            "optimizer": "SGD", "lr0": 0.001, "cos_lr": True, "lrf": 0.1, "warmup_epochs": 1,
            "warmup_bias_lr": 0, "deterministic": True, "resume": False, "pretrained": True,
            "plots": True, "split": "val",
        }
        self.assertEqual({key: settings[key] for key in expected}, expected)
        self.assertEqual(settings, training_settings(COSINE_40, size=320, epochs=40))
        settings["augmentations"].append("fixture")
        self.assertEqual(training_settings(COSINE_40, size=320)["augmentations"], [])
        with self.assertRaisesRegex(ValueError, "320-pixel inputs and 40 epochs"):
            training_settings(COSINE_40, size=320, epochs=10)

    def test_cosine_recipe_enables_only_the_requested_grayscale_augmentations(self) -> None:
        settings = training_settings(COSINE_40, size=320)
        expected = dict.fromkeys(AUGMENTATION, 0.0)
        expected.update(fliplr=0.5, translate=0.05, scale=0.10, hsv_v=0.05)
        self.assertEqual({key: settings[key] for key in AUGMENTATION}, expected)

    def test_recipe_rejects_relabelled_weights_before_loading_or_exporting(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "yolo26n.pt"
            weights.write_bytes(b"different checkpoint")
            output = root / "run"
            with patch("steelsight.yolo.train.load_yolo") as load, self.assertRaisesRegex(ValueError, "original.*SHA-256"):
                train_yolo(root / "raw", root / "manifest.json", weights, output, size=320, epochs=None,
                           device=torch.device("cpu"), smoke=True, recipe=COSINE_40)
            load.assert_not_called()
            self.assertFalse(output.exists())

    @skipUnless(find_spec("ultralytics") is not None, "requires the isolated Ultralytics runtime")
    def test_native_scheduler_uses_cosine_decay_and_one_epoch_of_warmup(self) -> None:
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {
            "YOLO_CONFIG_DIR": temporary, "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
        }):
            from ultralytics.engine.trainer import BaseTrainer

            settings = training_settings(COSINE_40, size=320)
            optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=settings["lr0"])
            trainer = SimpleNamespace(args=SimpleNamespace(**settings), epochs=settings["epochs"], optimizer=optimizer)
            BaseTrainer._setup_scheduler(trainer)
            self.assertAlmostEqual(trainer.lf(0) * settings["lr0"], 0.001)
            self.assertAlmostEqual(trainer.lf(20) * settings["lr0"], 0.00055)
            self.assertAlmostEqual(trainer.lf(40) * settings["lr0"], 0.0001)
            self.assertEqual(BaseTrainer._get_warmup_iterations(trainer, 1260), 1260)
            trainer.epochs = 2
            self.assertEqual(BaseTrainer._get_warmup_iterations(trainer, 6), 6)

"""Verify the frozen audit CLI without performing model inference."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase
from unittest.mock import patch

try:
    from scripts import milestone_18_audit
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "numpy", "pycocotools", "PIL"}:
        raise
    raise SkipTest("Milestone 18 audit tests require the detection and train extras") from error


class Milestone18AuditTests(TestCase):
    def test_existing_output_is_rejected_before_loading_data_or_model(self) -> None:
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            sentinel = output / "summary.json"
            sentinel.write_text("existing evidence", encoding="utf-8")
            with (
                patch.object(milestone_18_audit, "NEUDETDetectionDataset") as dataset,
                patch.object(milestone_18_audit, "load_checkpoint") as load_checkpoint,
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit) as stopped,
            ):
                milestone_18_audit.main(["--output-dir", str(output)])
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("Choose a fresh --output-dir", errors.getvalue())
            dataset.assert_not_called()
            load_checkpoint.assert_not_called()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing evidence")

    def test_cli_dispatches_a_fresh_output_path(self) -> None:
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "new-report"
            with patch.object(milestone_18_audit, "run_audit") as run:
                self.assertEqual(milestone_18_audit.main(["--output-dir", str(output)]), 0)
            run.assert_called_once_with(output)
            self.assertFalse(output.exists())

    def test_dataset_is_explicitly_validation(self) -> None:
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "new-report"
            with (
                patch("pathlib.Path.open"),
                patch.object(milestone_18_audit, "file_digest") as digest,
                patch.object(milestone_18_audit, "NEUDETDetectionDataset", return_value=[]) as dataset,
                patch.object(milestone_18_audit, "load_checkpoint") as load_checkpoint,
            ):
                digest.return_value.hexdigest.return_value = "27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4"
                with self.assertRaisesRegex(ValueError, "Expected 270 validation images"):
                    milestone_18_audit.run_audit(output)
            self.assertEqual(dataset.call_args.kwargs["split"], "validation")
            load_checkpoint.assert_not_called()
            self.assertFalse(output.exists())

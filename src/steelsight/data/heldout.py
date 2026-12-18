"""Explicit, evaluation-only access to the held-out NEU-DET split."""

from pathlib import Path

from torch.utils.data import Dataset

from steelsight.data.detection import (
    DetectionSample,
    _read_detection_sample,
    _split_filenames,
)


class NEUDETHeldOutDataset(Dataset[DetectionSample]):
    """Load only the test manifest entries after explicit final-test authorization."""

    def __init__(self, dataset_dir: Path, manifest_path: Path, *, run_final_test: bool = False) -> None:
        if run_final_test is not True:
            raise ValueError("Held-out data requires explicit final-test authorization")
        self.dataset_dir = dataset_dir
        self.filenames = _split_filenames(manifest_path, "test")

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> DetectionSample:
        return _read_detection_sample(self.dataset_dir, self.filenames[index])

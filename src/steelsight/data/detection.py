"""Load NEU-DET training and validation images as TorchVision detection samples."""

import json
from pathlib import Path, PureWindowsPath
from typing import Literal

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from steelsight.data.explore import read_voc_annotation
from steelsight.data.split import NEU_DET_CATEGORIES

CLASS_TO_ID = {name: index for index, name in enumerate(NEU_DET_CATEGORIES, start=1)}
NUM_CLASSES = len(CLASS_TO_ID) + 1
DetectionTarget = dict[str, Tensor]
DetectionSample = tuple[Tensor, DetectionTarget]
TrainingSplit = Literal["train", "validation"]
DetectionSplit = Literal["train", "validation", "test"]


def _split_filenames(manifest_path: Path, split: DetectionSplit) -> tuple[str, ...]:
    with manifest_path.open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    splits = manifest.get("splits") if isinstance(manifest, dict) else None
    filenames = splits.get(split) if isinstance(splits, dict) else None
    if not isinstance(filenames, list) or not filenames:
        raise ValueError(f"{manifest_path}: expected a nonempty splits.{split} filename list")

    selected_files: list[str] = []
    split_name = "training" if split == "train" else split
    seen: set[str] = set()
    for filename in filenames:
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or PureWindowsPath(filename).name != filename
            or Path(filename).suffix.lower() not in {".jpg", ".jpeg"}
        ):
            raise ValueError(f"{manifest_path}: expected a JPEG filename, got {filename!r}")
        key = filename.casefold()
        if key in seen:
            raise ValueError(f"{manifest_path}: duplicate {split_name} filename {filename!r}")
        seen.add(key)
        selected_files.append(filename)

    # Compare manifest entries only. Image and XML files are opened lazily by __getitem__.
    for other_split in ("train", "validation", "test"):
        if other_split == split:
            continue
        other_files = splits.get(other_split, [])
        if not isinstance(other_files, list) or any(not isinstance(name, str) for name in other_files):
            raise ValueError(f"{manifest_path}: expected a filename list for splits.{other_split}")
        overlap = seen.intersection(name.casefold() for name in other_files)
        if overlap:
            raise ValueError(f"{manifest_path}: {split_name} filename {min(overlap)!r} also in {other_split}")
    return tuple(selected_files)


def _read_detection_sample(dataset_dir: Path, filename: str) -> DetectionSample:
    """Decode RGB float32 CHW pixels and original-image XYXY targets."""
    image_path = dataset_dir / "IMAGES" / filename
    xml_path = dataset_dir / "ANNOTATIONS" / f"{image_path.stem}.xml"
    try:
        with Image.open(image_path) as image, image.convert("RGB") as rgb:
            pixels = pil_to_tensor(rgb).to(dtype=torch.float32).div_(255)
            size = rgb.size
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{image_path}: cannot decode image: {error}") from error

    record = read_voc_annotation(image_path, xml_path, size)
    boxes: list[tuple[int, int, int, int]] = []
    labels: list[int] = []
    for defect in record.objects:
        if defect.label not in CLASS_TO_ID:
            raise ValueError(f"{xml_path}: unknown NEU-DET class {defect.label!r}")
        xmin, ymin, xmax, ymax = defect.box
        # Subtract one from the starting pixel. The inclusive VOC maxima
        # already equal the right and bottom edges in zero-based space.
        boxes.append((xmin - 1, ymin - 1, xmax, ymax))
        labels.append(CLASS_TO_ID[defect.label])

    return pixels, {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


class NEUDETDetectionDataset(Dataset[DetectionSample]):
    """Decode paired JPEG/XML records from the training or validation list on demand."""

    def __init__(self, dataset_dir: Path, manifest_path: Path, split: TrainingSplit) -> None:
        if split not in ("train", "validation"):
            raise ValueError("The baseline dataset accepts only train and validation splits")
        self.dataset_dir = dataset_dir
        self.filenames = _split_filenames(manifest_path, split)

    def __len__(self) -> int:
        """Return the number of filenames in the selected split."""
        return len(self.filenames)

    def __getitem__(self, index: int) -> DetectionSample:
        """Return an RGB float32 CHW image and TorchVision boxes and labels."""
        return _read_detection_sample(self.dataset_dir, self.filenames[index])


class NEUDETTrainingDataset(NEUDETDetectionDataset):
    """Training-only dataset used by the single-image smoke command."""

    def __init__(self, dataset_dir: Path, manifest_path: Path) -> None:
        super().__init__(dataset_dir, manifest_path, split="train")

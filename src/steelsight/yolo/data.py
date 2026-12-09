"""Export validated NEU-DET train and validation records as YOLO detection data."""

import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from shutil import copyfile
from tempfile import TemporaryDirectory

from steelsight.data.detection import CLASS_TO_ID, NEUDETDetectionDataset

DATASET = Path("data/raw/NEU-DET")
MANIFEST = Path("data/processed/NEU-DET/splits/seed-42.json")
MANIFEST_SHA256 = "27b3800096f8e821b2a22fcba55054a90f8d268d3a2ccce84945ca549fccbdc4"
SPLIT_COUNTS = {"train": 1260, "validation": 270, "test": 270}
CLASS_NAMES = tuple(CLASS_TO_ID)


def validate_membership(entries: object, counts: dict[str, int]) -> dict[str, tuple[str, ...]]:
    """Check split sizes, valid filenames and globally unique image/annotation stems."""
    if not isinstance(entries, dict) or entries.keys() != counts.keys():
        raise ValueError("Expected exactly train, validation, and test manifest lists")
    seen: set[str] = set()
    membership = {}
    for split, count in counts.items():
        names = entries[split]
        if not isinstance(names, list) or len(names) != count:
            raise ValueError(f"Expected {count} image filenames in the {split} split")
        for name in names:
            if (
                not isinstance(name, str) or PureWindowsPath(name).name != name
                or Path(name).name != name or Path(name).suffix.lower() != ".jpg"
            ):
                raise ValueError(f"Invalid JPEG filename in {split}: {name!r}")
            stem = Path(name).stem.casefold()
            if stem in seen:
                raise ValueError(f"Duplicate image or annotation stem across manifest entries: {name}")
            seen.add(stem)
        membership[split] = tuple(names)
    return membership


def fixed_membership(manifest: Path) -> dict[str, tuple[str, ...]]:
    """Load the exact existing seed-42 manifest, including holdout filenames only."""
    contents = manifest.read_bytes()
    if sha256(contents).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"{manifest}: SHA-256 differs from the original NEU-DET seed-42 manifest")
    document = json.loads(contents)
    return validate_membership(document["splits"], SPLIT_COUNTS)


def yolo_label(box: Sequence[float], class_id: int, width: int, height: int) -> str:
    """Convert an original-image XYXY pixel-edge box and SteelSight ID to a YOLO row."""
    if type(class_id) is not int or not 1 <= class_id <= len(CLASS_NAMES):
        raise ValueError(f"Invalid SteelSight foreground class ID: {class_id}")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid XYXY box {tuple(box)} for {width} × {height} image")
    normalized = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
    return f"{class_id - 1} " + " ".join(f"{value:.10f}" for value in normalized)


def smoke_filenames(names: Sequence[str]) -> tuple[str, ...]:
    """Choose the first manifest image with each of the six filename prefixes."""
    chosen = []
    for category in CLASS_NAMES:
        name = next((name for name in names if name.startswith(f"{category}_")), None)
        if name is None:
            raise ValueError(f"Cannot build a smoke subset without a {category} image")
        chosen.append(name)
    return tuple(chosen)


def export_dataset(dataset_dir: Path, manifest: Path, output: Path, *, smoke: bool = False) -> Path:
    """Stage new copies and labels, atomically publishing a train/val-only dataset."""
    membership = fixed_membership(manifest)
    output = output.resolve()
    if output.exists() or output.is_relative_to(dataset_dir.resolve()):
        raise ValueError("Choose a new YOLO export directory outside the raw dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        selections = {}
        for split in ("train", "validation"):
            source = NEUDETDetectionDataset(dataset_dir, manifest, split=split)
            names = smoke_filenames(membership[split]) if smoke else membership[split]
            selections[split] = names
            index = {name: position for position, name in enumerate(source.filenames)}
            folder = "train" if split == "train" else "val"
            images_dir, labels_dir = staging / "images" / folder, staging / "labels" / folder
            images_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            for name in names:
                image, target = source[index[name]]
                height, width = image.shape[-2:]
                rows = [yolo_label(box, class_id, width, height) for box, class_id in zip(
                    target["boxes"].tolist(), target["labels"].tolist(), strict=True,
                )]
                copyfile(dataset_dir / "IMAGES" / name, images_dir / name)
                (labels_dir / f"{Path(name).stem}.txt").write_text("".join(f"{row}\n" for row in rows), encoding="ascii")
        # JSON is a subset of YAML and safely quotes Windows paths and class names.
        (staging / "dataset.yaml").write_text(json.dumps({
            "path": str(output), "train": "images/train", "val": "images/val", "names": list(CLASS_NAMES),
        }, indent=2) + "\n", encoding="utf-8")
        (staging / "export.json").write_text(json.dumps({
            "manifest_sha256": MANIFEST_SHA256, "manifest_counts": SPLIT_COUNTS, "smoke": smoke,
            "exported": selections,
        }, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return output / "dataset.yaml"

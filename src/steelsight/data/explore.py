"""Validate a NEU-DET dataset and draw a sample's Pascal VOC annotations."""

import argparse
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Defect:
    """Class label and original 1-based, inclusive (xmin, ymin, xmax, ymax) box."""

    label: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class AnnotatedImage:
    """Image path, decoded (width, height), and validated annotations."""

    path: Path
    size: tuple[int, int]
    objects: tuple[Defect, ...]


def _index_files(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem in files:
                raise ValueError(f"Duplicate stem in {directory}: {path.stem!r}")
            files[path.stem] = path
    return files


def _required_text(element: ElementTree.Element, tag: str) -> str:
    value = element.findtext(tag, default="").strip()
    if not value:
        raise ValueError(f"missing or empty <{tag}>")
    return value


def read_annotated_image(image_path: Path, xml_path: Path) -> AnnotatedImage:
    """Decode an image and validate the corresponding Pascal VOC annotation."""
    try:
        with Image.open(image_path) as image:
            image.load()
            size = image.size
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{image_path}: cannot decode image: {error}") from error

    return read_voc_annotation(image_path, xml_path, size)


def read_voc_annotation(
    image_path: Path, xml_path: Path, image_size: tuple[int, int]
) -> AnnotatedImage:
    """Validate a Pascal VOC annotation against an already decoded image."""
    width, height = image_size
    try:
        annotation = ElementTree.parse(xml_path).getroot()
        if annotation.tag != "annotation":
            raise ValueError("expected an <annotation> root element")

        filename = _required_text(annotation, "filename")
        # Some NEU-DET annotations omit the extension in <filename>.
        if filename not in {image_path.name, image_path.stem}:
            raise ValueError(f"XML filename {filename!r} does not match {image_path.name!r}")

        xml_width = int(_required_text(annotation, "size/width"))
        xml_height = int(_required_text(annotation, "size/height"))
        if (xml_width, xml_height) != (width, height):
            raise ValueError(f"XML size {xml_width}x{xml_height} differs from image {width}x{height}")

        defects: list[Defect] = []
        for obj in annotation.findall("object"):
            label = _required_text(obj, "name")
            xmin, ymin, xmax, ymax = (
                int(_required_text(obj, f"bndbox/{tag}"))
                for tag in ("xmin", "ymin", "xmax", "ymax")
            )
            box = xmin, ymin, xmax, ymax
            if not (1 <= xmin <= xmax <= width and 1 <= ymin <= ymax <= height):
                raise ValueError(f"invalid {label!r} box {box} for a {width}x{height} image")
            defects.append(Defect(label, box))
    except (ElementTree.ParseError, OSError, ValueError) as error:
        raise ValueError(f"{xml_path}: {error}") from error

    return AnnotatedImage(image_path, (width, height), tuple(defects))


def load_dataset(dataset_dir: Path) -> list[AnnotatedImage]:
    """Pair JPEGs and XML files by stem and validate every pair."""
    images = _index_files(dataset_dir / "IMAGES", {".jpg", ".jpeg"})
    annotations = _index_files(dataset_dir / "ANNOTATIONS", {".xml"})
    missing_xml = images.keys() - annotations.keys()
    missing_images = annotations.keys() - images.keys()

    problems: list[str] = []
    if missing_xml:
        problems.append(f"{len(missing_xml)} image(s) missing XML (e.g. {min(missing_xml)!r})")
    if missing_images:
        problems.append(
            f"{len(missing_images)} XML file(s) missing images (e.g. {min(missing_images)!r})"
        )
    if problems:
        raise ValueError(f"{dataset_dir}: {', '.join(problems)}")
    if not images:
        raise ValueError(f"{dataset_dir}: no JPEG images found in IMAGES")

    return [read_annotated_image(image, annotations[stem]) for stem, image in images.items()]


def count_categories(records: Iterable[AnnotatedImage]) -> tuple[Counter[str], Counter[str]]:
    """Return image counts and object counts by class, in that order."""
    image_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    for record in records:
        labels = [defect.label for defect in record.objects]
        image_counts.update(set(labels))
        object_counts.update(labels)
    return image_counts, object_counts


def save_visualization(record: AnnotatedImage, output_dir: Path) -> Path:
    """Draw every labeled defect and save a PNG at the original resolution."""
    with Image.open(record.path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    color = "#34eba8"
    padding = 2
    for defect in record.objects:
        # Pillow counts from zero and includes both endpoints of a rectangle.
        left, top, right, bottom = (coordinate - 1 for coordinate in defect.box)
        line_width = min(2, right - left + 1, bottom - top + 1)
        draw.rectangle((left, top, right, bottom), outline=color, width=line_width)

        text_left, text_top, text_right, text_bottom = draw.textbbox((0, 0), defect.label)
        label_width = text_right - text_left + 2 * padding
        label_height = text_bottom - text_top + 2 * padding
        label_x = max(0, min(left + padding, image.width - label_width))
        label_top = top - label_height if top >= label_height else top + padding
        label_y = max(0, min(label_top, image.height - label_height))
        draw.rectangle(
            (label_x, label_y, label_x + label_width - 1, label_y + label_height - 1),
            fill=color,
        )
        draw.text(
            (label_x + padding - text_left, label_y + padding - text_top),
            defect.label,
            fill="black",
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{record.path.stem}_annotated.png"
    # Replace the preview only after Pillow has written a complete PNG.
    with NamedTemporaryFile(dir=output_dir, suffix=".png", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        image.save(temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    """Print the validated dataset counts and save a labeled example."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="NEU-DET dataset root"
    )
    parser.add_argument("--image", default="crazing_1.jpg", help="JPEG filename to visualize")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/visualizations"), help="PNG output directory"
    )
    args = parser.parse_args(argv)

    try:
        records = load_dataset(args.dataset_dir)
        sample = next((record for record in records if record.path.name == args.image), None)
        if sample is None:
            raise ValueError(f"Sample {args.image!r} was not found in {args.dataset_dir / 'IMAGES'}")
        destination = save_visualization(sample, args.output_dir)
    except (OSError, ValueError) as error:
        print(f"Dataset exploration failed: {error}", file=sys.stderr)
        return 1

    image_counts, object_counts = count_categories(records)
    print(f"Validated images: {len(records)}")
    print(f"Annotated objects: {object_counts.total()}")
    print(f"\n{'Category':<20} {'Images':>7} {'Objects':>7}")
    for label in sorted(object_counts):
        print(f"{label:<20} {image_counts[label]:>7} {object_counts[label]:>7}")
    width, height = sample.size
    print(f"\nSaved {sample.path.name} ({width}x{height}) to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

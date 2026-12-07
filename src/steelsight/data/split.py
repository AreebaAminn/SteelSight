"""Create reproducible, class-balanced NEU-DET train/validation/test manifests."""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from PIL import Image

from steelsight.data.explore import AnnotatedImage, count_categories, load_dataset

SEED = 42
SPLIT_PERCENTAGES = {"train": 70, "validation": 15, "test": 15}
NEU_DET_CATEGORIES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)


def _split_sizes(total: int) -> dict[str, int]:
    sizes = {name: total * percent // 100 for name, percent in SPLIT_PERCENTAGES.items()}
    # Round down first, then give spare slots to the largest fractional remainders.
    remainders = sorted(sizes, key=lambda name: total * SPLIT_PERCENTAGES[name] % 100, reverse=True)
    spare_slots = total - sum(sizes.values())
    for name in remainders[:spare_slots]:
        sizes[name] += 1
    return sizes


def _group_identical_images(records: Sequence[AnnotatedImage]) -> list[list[AnnotatedImage]]:
    groups: dict[tuple[tuple[int, int], bytes], list[AnnotatedImage]] = {}
    for record in sorted(records, key=lambda record: record.path.name):
        with Image.open(record.path) as image:
            with image.convert("RGB") as rgb:
                key = (rgb.size, sha256(rgb.tobytes()).digest())
        groups.setdefault(key, []).append(record)
    return list(groups.values())


def split_dataset(records: Sequence[AnnotatedImage]) -> dict[str, list[AnnotatedImage]]:
    """Assign each validated record once, keeping duplicate pixels in the same split."""
    total = len(records)
    if not total:
        raise ValueError("Cannot split an empty dataset")
    if len({record.path.name.casefold() for record in records}) != total:
        raise ValueError("Image filenames must be unique")

    sizes = _split_sizes(total)
    splits: dict[str, list[AnnotatedImage]] = {name: [] for name in sizes}
    assigned_counts: dict[str, Counter[str]] = {name: Counter() for name in sizes}
    dataset_counts, _ = count_categories(records)

    groups = [(group, count_categories(group)[0]) for group in _group_identical_images(records)]
    Random(SEED).shuffle(groups)

    def priority(entry: tuple[list[AnnotatedImage], Counter[str]]) -> tuple[int, int, int]:
        group, counts = entry
        rarest_count = min((dataset_counts[label] for label in counts), default=total + 1)
        return -len(group), -len(counts), rarest_count

    # Sort is stable, so equal-priority groups keep their seeded shuffle order.
    groups.sort(key=priority)
    for group, counts in groups:
        scores: dict[str, tuple[float, int]] = {}
        for name, size in sizes.items():
            remaining = size - len(splits[name])
            if remaining < len(group):
                continue
            # Compare class shortfalls relative to the size of each split.
            shortfall = sum(
                count * (dataset_counts[label] * size - assigned_counts[name][label] * total)
                for label, count in counts.items()
            )
            scores[name] = (shortfall / size, remaining)

        if not scores:
            raise ValueError(
                f"Cannot keep {len(group)} identical images including {group[0].path.name!r} "
                "together within the 70/15/15 split sizes"
            )
        destination = max(scores, key=scores.__getitem__)
        splits[destination].extend(group)
        assigned_counts[destination].update(counts)

    return splits


def write_manifests(splits: Mapping[str, Sequence[AnnotatedImage]], output: Path) -> None:
    """Save the three filename lists and their settings together in one JSON file."""
    manifest = {
        "seed": SEED,
        "percentages": SPLIT_PERCENTAGES,
        "splits": {name: sorted(record.path.name for record in records) for name, records in splits.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".json.tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def _print_report(splits: Mapping[str, Sequence[AnnotatedImage]]) -> None:
    report = {name: count_categories(records) for name, records in splits.items()}
    categories = set(NEU_DET_CATEGORIES)
    for _, object_counts in report.values():
        categories.update(object_counts)

    for name, (image_counts, object_counts) in report.items():
        print(f"\n{name} ({len(splits[name])} images, {object_counts.total()} objects)")
        print(f"{'Category':<20} {'Images':>7} {'Objects':>7}")
        for label in sorted(categories):
            print(f"{label:<20} {image_counts[label]:>7} {object_counts[label]:>7}")


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the raw dataset, write manifests, and print class counts."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="NEU-DET dataset root"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/NEU-DET/splits/seed-42.json"),
        help="Destination for the JSON manifests",
    )
    args = parser.parse_args(argv)

    try:
        if args.output.resolve().is_relative_to(args.dataset_dir.resolve()):
            raise ValueError("Manifest output must be outside the raw dataset directory")
        records = load_dataset(args.dataset_dir)
        splits = split_dataset(records)
        write_manifests(splits, args.output)
    except (OSError, ValueError) as error:
        print(f"Dataset splitting failed: {error}", file=sys.stderr)
        return 1

    _print_report(splits)
    print(f"\nSaved manifests for {len(records)} images to {args.output} (seed {SEED})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

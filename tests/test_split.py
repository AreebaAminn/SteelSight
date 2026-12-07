"""Tests for NEU-DET split assignment and manifests using small local fixtures."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from steelsight.data.explore import AnnotatedImage, Defect, count_categories
from steelsight.data.split import main, split_dataset


class SplitTests(TestCase):
    def setUp(self) -> None:
        temporary_dir = TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.root = Path(temporary_dir.name)
        self.dataset = self.root / "raw"
        self.images = self.dataset / "IMAGES"
        self.annotations = self.dataset / "ANNOTATIONS"
        self.images.mkdir(parents=True)
        self.annotations.mkdir()

    def write_record(
        self, index: int, labels: tuple[str, ...], *, shade: int | None = None
    ) -> AnnotatedImage:
        path = self.images / f"sample_{index:02}.jpg"
        with Image.new("L", (12, 10), color=index * 4 if shade is None else shade) as image:
            image.save(path, quality=100)
        objects = tuple(Defect(label, (1, 1, 12, 10)) for label in labels)
        return AnnotatedImage(path, (12, 10), objects)

    def test_rounds_sizes_and_assigns_every_record_once_reproducibly(self) -> None:
        records = [self.write_record(index, ("crazing",)) for index in range(22)]
        records.append(self.write_record(22, ()))

        splits = split_dataset(records)

        self.assertEqual(splits, split_dataset(list(reversed(records))))
        self.assertEqual({name: len(rows) for name, rows in splits.items()}, {
            "train": 16, "validation": 4, "test": 3,
        })
        self.assertCountEqual([row for rows in splits.values() for row in rows], records)

    def test_balances_overlapping_categories_at_the_image_level(self) -> None:
        records = [self.write_record(index, ("crazing", "crazing", "patches")) for index in range(20)]
        records.extend(self.write_record(index, ("crazing",)) for index in range(20, 40))
        records.extend(self.write_record(index, ("patches",)) for index in range(40, 60))

        splits = split_dataset(records)

        for name, expected in {"train": 28, "validation": 6, "test": 6}.items():
            with self.subTest(split=name):
                images, objects = count_categories(splits[name])
                self.assertEqual(images, {"crazing": expected, "patches": expected})
                self.assertGreater(objects["crazing"], images["crazing"])

    def test_groups_identical_pixels_even_when_jpeg_file_bytes_differ(self) -> None:
        records = [self.write_record(index, ("patches",)) for index in range(19)]
        duplicate = self.write_record(19, ("crazing",), shade=0)
        with duplicate.path.open("ab") as image:
            image.write(b"trailing data outside the JPEG image")
        self.assertNotEqual(records[0].path.read_bytes(), duplicate.path.read_bytes())

        splits = split_dataset([*records, duplicate])

        self.assertEqual({name: len(rows) for name, rows in splits.items()}, {
            "train": 14, "validation": 3, "test": 3,
        })
        for rows in splits.values():
            self.assertEqual(records[0] in rows, duplicate in rows)

    def test_reports_a_group_that_cannot_fit_wholly_in_a_split(self) -> None:
        records = [self.write_record(index, ("crazing",), shade=0) for index in range(5)]

        with self.assertRaisesRegex(ValueError, "Cannot keep 5 identical images"):
            split_dataset(records)

    def test_rejects_duplicate_filename(self) -> None:
        record = self.write_record(0, ("crazing",))

        with self.assertRaisesRegex(ValueError, "filenames must be unique"):
            split_dataset([record, record])

    def test_cli_writes_filename_manifests_and_leaves_raw_pairs_intact(self) -> None:
        records = [self.write_record(index, ("crazing",)) for index in range(20)]
        for record in records:
            (self.annotations / f"{record.path.stem}.xml").write_text(
                f"<annotation><filename>{record.path.name}</filename>"
                "<size><width>12</width><height>10</height></size>"
                "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
                "<xmax>12</xmax><ymax>10</ymax></bndbox></object></annotation>",
                encoding="utf-8",
            )
        raw_files = {path: path.read_bytes() for path in self.dataset.rglob("*") if path.is_file()}
        output = self.root / "processed" / "seed-42.json"
        args = ["--dataset-dir", str(self.dataset), "--output", str(output)]

        with redirect_stdout(StringIO()) as report:
            status = main(args)

        self.assertEqual(status, 0)
        original = output.read_bytes()
        manifest = json.loads(original)
        self.assertEqual(manifest["seed"], 42)
        self.assertEqual(manifest["percentages"], {"train": 70, "validation": 15, "test": 15})
        self.assertCountEqual(
            [filename for names in manifest["splits"].values() for filename in names],
            [record.path.name for record in records],
        )
        for names in manifest["splits"].values():
            self.assertEqual(names, sorted(names))
        self.assertIn("train (14 images, 14 objects)", report.getvalue())
        self.assertIn("validation (3 images, 3 objects)", report.getvalue())
        self.assertIn("test (3 images, 3 objects)", report.getvalue())
        for category in ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"):
            self.assertEqual(report.getvalue().count(f"\n{category} "), 3)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(args), 0)
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(
            {path: path.read_bytes() for path in self.dataset.rglob("*") if path.is_file()},
            raw_files,
        )

    def test_cli_refuses_to_write_inside_raw_dataset(self) -> None:
        output = self.dataset / "splits.json"

        with redirect_stderr(StringIO()) as errors:
            status = main(["--dataset-dir", str(self.dataset), "--output", str(output)])

        self.assertEqual(status, 1)
        self.assertIn("outside the raw dataset directory", errors.getvalue())
        self.assertFalse(output.exists())

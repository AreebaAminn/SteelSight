"""Tests for NEU-DET validation, counts, and drawing using small local fixtures."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree

from PIL import Image, ImageColor

from steelsight.data.explore import Defect, count_categories, load_dataset, main, save_visualization


class ExploreTests(TestCase):
    def setUp(self) -> None:
        temporary_dir = TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.root = Path(temporary_dir.name)
        self.images = self.root / "IMAGES"
        self.annotations = self.root / "ANNOTATIONS"
        self.images.mkdir()
        self.annotations.mkdir()

    def write_pair(
        self,
        stem: str,
        objects: tuple[Defect, ...] = (),
        *,
        xml_filename: str | None = None,
        xml_size: tuple[int, int] = (64, 48),
    ) -> Path:
        with Image.new("L", (64, 48), color=96) as image:
            image.save(self.images / f"{stem}.jpg")
        annotation = ElementTree.Element("annotation")
        ElementTree.SubElement(annotation, "filename").text = (
            f"{stem}.jpg" if xml_filename is None else xml_filename
        )
        size = ElementTree.SubElement(annotation, "size")
        ElementTree.SubElement(size, "width").text = str(xml_size[0])
        ElementTree.SubElement(size, "height").text = str(xml_size[1])
        for defect in objects:
            obj = ElementTree.SubElement(annotation, "object")
            ElementTree.SubElement(obj, "name").text = defect.label
            box = ElementTree.SubElement(obj, "bndbox")
            for tag, coordinate in zip(("xmin", "ymin", "xmax", "ymax"), defect.box, strict=True):
                ElementTree.SubElement(box, tag).text = str(coordinate)
        xml_path = self.annotations / f"{stem}.xml"
        ElementTree.ElementTree(annotation).write(xml_path, encoding="utf-8")
        return xml_path

    def test_extracts_actual_dimensions_and_original_boxes(self) -> None:
        defects = (Defect("crazing", (1, 1, 64, 48)), Defect("scratches", (64, 48, 64, 48)))
        self.write_pair("sample", defects, xml_filename="sample")

        (record,) = load_dataset(self.root)

        self.assertEqual(record.path, self.images / "sample.jpg")
        self.assertEqual(record.size, (64, 48))
        self.assertEqual(record.objects, defects)

    def test_counts_distinct_images_and_all_objects_per_class(self) -> None:
        crazing = Defect("crazing", (1, 1, 20, 20))
        scratches = Defect("scratches", (24, 12, 50, 34))
        self.write_pair("first", (crazing, crazing, scratches))
        self.write_pair("second", (scratches,))
        self.write_pair("empty")

        image_counts, object_counts = count_categories(load_dataset(self.root))

        self.assertEqual(image_counts, {"crazing": 1, "scratches": 2})
        self.assertEqual(object_counts, {"crazing": 2, "scratches": 2})

    def test_rejects_unmatched_images_and_annotations(self) -> None:
        annotation = self.write_pair("only_image")
        annotation.rename(self.annotations / "only_xml.xml")

        with self.assertRaisesRegex(ValueError, r"image\(s\) missing XML.*XML file\(s\) missing images"):
            load_dataset(self.root)

    def test_rejects_duplicate_stems(self) -> None:
        self.write_pair("sample")
        (self.images / "sample.jpeg").touch()

        with self.assertRaisesRegex(ValueError, "Duplicate stem.*sample"):
            load_dataset(self.root)

    def test_rejects_incorrect_xml_filename(self) -> None:
        self.write_pair("sample", xml_filename="other.jpg")

        with self.assertRaisesRegex(ValueError, "sample.xml.*filename.*other.jpg"):
            load_dataset(self.root)

    def test_rejects_incorrect_xml_dimensions(self) -> None:
        self.write_pair("sample", xml_size=(48, 64))

        with self.assertRaisesRegex(ValueError, "XML size 48x64 differs from image 64x48"):
            load_dataset(self.root)

    def test_rejects_boxes_outside_image_or_inverted(self) -> None:
        for box in ((0, 1, 20, 20), (1, 1, 65, 20), (1, 2, 20, 1), (1, 1, 20, 49)):
            with self.subTest(box=box):
                self.write_pair("sample", (Defect("crazing", box),))
                with self.assertRaisesRegex(ValueError, "sample.xml.*invalid 'crazing' box"):
                    load_dataset(self.root)

    def test_rejects_empty_labels_and_non_integer_coordinates(self) -> None:
        xml_path = self.write_pair("sample", (Defect(" ", (1, 1, 20, 20)),))
        with self.assertRaisesRegex(ValueError, "missing or empty <name>"):
            load_dataset(self.root)

        self.write_pair("sample", (Defect("crazing", (1, 1, 20, 20)),))
        xml_path.write_text(
            xml_path.read_text(encoding="utf-8").replace("<xmin>1</xmin>", "<xmin>1.5</xmin>"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "sample.xml.*invalid literal for int"):
            load_dataset(self.root)

    def test_cli_reports_malformed_xml_and_leaves_no_output(self) -> None:
        annotation = self.write_pair("sample")
        annotation.write_text("<annotation>", encoding="utf-8")
        output_dir = self.root / "visualizations"

        with redirect_stderr(StringIO()) as errors:
            status = main(["--dataset-dir", str(self.root), "--output-dir", str(output_dir)])

        self.assertEqual(status, 1)
        self.assertIn("sample.xml", errors.getvalue())
        self.assertFalse(output_dir.exists())

    def test_rejects_corrupt_image(self) -> None:
        self.write_pair("sample")
        (self.images / "sample.jpg").write_bytes(b"invalid JPEG")

        with self.assertRaisesRegex(ValueError, "sample.jpg.*cannot decode image"):
            load_dataset(self.root)

    def test_cli_prints_counts_and_draws_actual_box_and_label(self) -> None:
        self.write_pair("sample", (Defect("crazing", (5, 7, 61, 43)),))
        output_dir = self.root / "outputs" / "visualizations"

        with redirect_stdout(StringIO()) as report:
            status = main(
                ["--dataset-dir", str(self.root), "--image", "sample.jpg", "--output-dir", str(output_dir)]
            )

        self.assertEqual(status, 0)
        self.assertIn("Validated images: 1", report.getvalue())
        self.assertIn("Annotated objects: 1", report.getvalue())
        with Image.open(output_dir / "sample_annotated.png") as annotated:
            self.assertEqual(annotated.size, (64, 48))
            box_color = ImageColor.getrgb("#34eba8")
            self.assertEqual(annotated.getpixel((4, 6)), box_color)
            self.assertEqual(annotated.getpixel((60, 42)), box_color)
            self.assertEqual(annotated.getpixel((3, 5)), (96, 96, 96))
            self.assertEqual(annotated.getpixel((61, 43)), (96, 96, 96))
            with annotated.crop((6, 8, 50, 24)) as label_region:
                histogram = label_region.convert("L").histogram()
                # Anti-aliased black text adds dark pixels to the gray and green region.
                self.assertGreater(sum(histogram[:48]), 0)

    def test_failed_save_preserves_previous_visualization(self) -> None:
        self.write_pair("sample")
        (record,) = load_dataset(self.root)
        output_dir = self.root / "visualizations"
        output = save_visualization(record, output_dir)
        previous_preview = output.read_bytes()

        with patch.object(Image.Image, "save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                save_visualization(record, output_dir)

        self.assertEqual(output.read_bytes(), previous_preview)
        self.assertEqual(list(output_dir.iterdir()), [output])

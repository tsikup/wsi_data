"""Counts of MultiResWholeSlideDataSet on two synthetic slides, and names that were removed."""
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wholeslidedata.data.files import WholeSlideAnnotationFile
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser

import wsi_data.utils
from test_wholeslideimage import SyntheticBackend
from wsi_data.wholeslidedata.dataset import MultiResWholeSlideDataSet
from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile
from wsi_data.wholeslidedata.utils import associate_files
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage

LABELS = {"tissue": 1, "tumor": 2}
# Label, width and height of the rectangles of each slide. s2 comes first, to see that slides are sorted.
RECTANGLES = {
    "s2": [("tissue", 30, 10)],
    "s1": [("tumor", 10, 10), ("tissue", 20, 10), ("tumor", 40, 10)],
}


def feature(label, width, height) -> dict:
    corners = [[0, 0], [width, 0], [width, height], [0, height], [0, 0]]
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [corners]},
        "properties": {"classification": {"name": label}},
    }


class TestMultiResWholeSlideDataSet(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        root = Path(tmpdir.name)
        slides, annotations = [], []
        for name, rectangles in RECTANGLES.items():
            path = root / f"{name}.geojson"
            path.write_text(json.dumps([feature(*rectangle) for rectangle in rectangles]))
            slides.append(MultiResWholeSlideImageFile("default", root / f"{name}.tif", image_backend=SyntheticBackend))
            parser = QuPathAnnotationParser(labels=LABELS)
            annotations.append(WholeSlideAnnotationFile("default", path, annotation_parser=parser))
        self.associations = associate_files(slides, annotations, exact_match=True)

    def dataset(self, *args, **kwargs) -> MultiResWholeSlideDataSet:
        return MultiResWholeSlideDataSet("default", self.associations, list(LABELS), *args, **kwargs)

    def test_counts(self) -> None:
        dataset = self.dataset()
        expected = {
            "annotation_counts": 4,
            "annotation_counts_per_label": {"tissue": 2, "tumor": 2},
            "annotation_counts_per_key": {"s1": 3, "s2": 1},
            "annotation_counts_per_label_per_key": {"s1": {"tissue": 1, "tumor": 2}, "s2": {"tissue": 1, "tumor": 0}},
            "pixels": 1000,
            "pixels_per_label": {"tissue": 500, "tumor": 500},
            "pixels_per_key": {"s1": 700, "s2": 300},
            "pixels_per_label_per_key": {"s1": {"tissue": 200, "tumor": 500}, "s2": {"tissue": 300, "tumor": 0}},
        }
        for name, value in expected.items():
            with self.subTest(name):
                self.assertEqual(getattr(dataset, name), value)

    def test_labels_and_samples(self) -> None:
        dataset = self.dataset()
        self.assertEqual({label.name for label in dataset.labels}, {"tissue", "tumor"})
        references = {
            label: [(r.file_index, r.file_key, r.wsa_index, r.annotation_index) for r in samples]
            for label, samples in dataset.sample_references.items()
        }
        self.assertEqual(
            references,
            {"tumor": [(0, "s1", 0, 0), (0, "s1", 0, 2)], "tissue": [(0, "s1", 0, 1), (1, "s2", 0, 0)]},
        )

    def test_slides_are_opened(self) -> None:
        dataset = self.dataset()
        self.assertEqual(list(dataset), ["s1", "s2"])
        for values in dataset.values():
            self.assertIsInstance(values[dataset.IMAGES_KEY][0], MultiResWholeSlideImage)

    def test_removed_arguments(self) -> None:
        for name, value in (("load_images", True), ("copy_path", None)):
            with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                self.dataset(**{name: value})
        with self.assertRaises(TypeError):
            self.dataset(True)

    def test_removed_names(self) -> None:
        for name in (
            "annotations_per_label",
            "annotations_per_key",
            "annotations_per_label_per_key",
            "pixels_count",
            "close_images",
        ):
            with self.subTest(name):
                self.assertFalse(hasattr(MultiResWholeSlideDataSet, name))
        self.assertFalse(hasattr(wsi_data.utils, "setall"))
        self.assertIsNone(importlib.util.find_spec("wsi_data.samplers.weak"))


if __name__ == "__main__":
    unittest.main()

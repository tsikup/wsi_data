"""Outlines that QuPath saved without closing them (LineString), through every place that reads QuPath files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import warnings

import numpy as np
from shapely import geometry

from test_wholeslideimage import SyntheticBackend
from wsi_data.wholeslidedata import utils
from wsi_data.wholeslidedata.parser import QuPathAnnotationParser
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage

SQUARE = [[100, 100], [300, 100], [300, 300], [100, 300]]
OPEN = [[400, 100], [600, 100], [600, 300], [400, 300]]
HOLE = [[150, 150], [250, 150], [250, 250], [150, 250]]
CROSSING = [[400, 100], [600, 300], [600, 100], [400, 300]]  # an hourglass on its side when closed
LABELS = {"one": 1, "two": 2}
WARNING = "2 unclosed outlines were closed, 1 without an area were left out"


def feature(kind, coordinates, name="one"):
    properties = {} if name is None else {"classification": {"name": name}}
    return {"type": "Feature", "geometry": {"type": kind, "coordinates": coordinates}, "properties": properties}


def polygon(*rings, name="one"):
    return feature("Polygon", [[*ring, ring[0]] for ring in rings], name)


def line(points, name="one"):
    return feature("LineString", points, name)


class TestUnclosedOutlines(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)
        self.path = self.root / "s1.geojson"
        (self.root / "s1.ndpi").touch()

    def parse(self, *features, labels=LABELS, collection=False):
        """The areas of a file and the texts of the warnings."""
        self.path.write_text(json.dumps({"type": "FeatureCollection", "features": features} if collection else features))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            annotations = QuPathAnnotationParser(labels=labels).parse(self.path)
        return annotations, [str(warning.message) for warning in caught]

    def assert_shapes(self, annotations, *shapes):
        self.assertEqual(len(annotations), len(shapes))
        for annotation, shape in zip(annotations, shapes):
            self.assertTrue(annotation.geometry.is_valid)
            self.assertTrue(annotation.geometry.equals(shape), annotation.geometry)

    def test_outline_is_closed_with_a_warning(self) -> None:
        for collection in (False, True):
            with self.subTest(collection=collection):
                annotations, texts = self.parse(
                    polygon(SQUARE, HOLE), line(OPEN, "Two"), line([*SQUARE, SQUARE[0]]), collection=collection
                )
                self.assertEqual([a.label.name for a in annotations], ["one", "two", "one"])
                self.assert_shapes(
                    annotations, geometry.Polygon(SQUARE, [HOLE]), geometry.Polygon(OPEN), geometry.Polygon(SQUARE)
                )
                self.assertEqual(len(texts), 1)
                self.assertIn("2 unclosed outlines were closed, 0 without an area", texts[0])

    def test_outline_without_area_is_left_out_with_a_warning(self) -> None:
        for points in ([[1, 1], [90, 90]], [[1, 1], [90, 90], [1, 1], [90, 90]], [[0, 0], [50, 50], [90, 90]], [[0, 0], [0.5, 0], [0, 0.5]], []):
            with self.subTest(points=points):
                annotations, texts = self.parse(line(points), polygon(SQUARE))
                self.assert_shapes(annotations, geometry.Polygon(SQUARE))
                self.assertEqual(len(texts), 1)
                self.assertIn("0 unclosed outlines were closed, 1 without an area", texts[0])

    def test_crossing_outline_gives_valid_areas(self) -> None:
        annotations, texts = self.parse(line(CROSSING))
        self.assertEqual([a.geometry.area for a in annotations], [10000, 10000])
        self.assertTrue(all(a.geometry.is_valid for a in annotations))
        self.assertIn("1 unclosed outlines were closed, 0 without an area", texts[0])

    def test_area_drawn_over_twice_is_kept(self) -> None:
        """The line goes on past its start, so it goes around some places twice."""
        angles = np.linspace(0, 2.5 * np.pi, 200)
        radius = np.linspace(100, 90, 200)
        points = np.column_stack([300 + radius * np.cos(angles), 300 + radius * np.sin(angles)]).tolist()
        annotations, _ = self.parse(line(points))
        full = geometry.Polygon(points[:160])
        self.assertEqual(len(annotations), 1)
        self.assertFalse(annotations[0].geometry.interiors)
        self.assertGreater(annotations[0].geometry.intersection(full).area, 0.97 * full.area)

    def test_unusual_classes_are_skipped_as_before(self) -> None:
        unusual = []
        for shape in (polygon(SQUARE), line(OPEN)):
            for classification in ("x", ["x"], None, {}, {"name": None}, {"name": 5}):
                unusual.append({**shape, "properties": {"classification": classification}})
        annotations, texts = self.parse(*unusual, polygon(SQUARE))
        self.assert_shapes(annotations, geometry.Polygon(SQUARE))
        self.assertEqual(texts, [])

    def test_other_labels_and_closed_files_give_no_warning(self) -> None:
        annotations, texts = self.parse(polygon(SQUARE), line(OPEN, "other"), line(OPEN, None))
        self.assert_shapes(annotations, geometry.Polygon(SQUARE))
        self.assertEqual(texts, [])

    def test_all_labels_of_the_file(self) -> None:
        annotations, texts = self.parse(line(OPEN, "two"), line(OPEN, None), labels=None)
        self.assert_shapes(annotations, geometry.Polygon(OPEN))
        self.assertEqual(len(texts), 1)

    def test_a_file_without_classes_has_one_label(self) -> None:
        shapes = [polygon(SQUARE, name=None), line(OPEN, None), {**polygon(CROSSING[:3]), "properties": None}]
        annotations, texts = self.parse(*shapes, feature("Point", [1, 1], None), labels=None)
        self.assertEqual([(a.label.name, a.label.value) for a in annotations], [("annotation", 1)] * 3)
        self.assertIn("1 unclosed outlines were closed, 0 without an area", texts[0])
        self.assertEqual(self.parse(*shapes)[0], [])

    def test_points_are_still_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "point"):
            self.parse(feature("Point", [1, 1]))

    def test_every_place_that_reads_qupath_files(self) -> None:
        """One normal outline, one unclosed, one with a crossing and one of two points."""
        moved = [[x, y + 300] for x, y in CROSSING]
        self.path.write_text(json.dumps([polygon(SQUARE), line(OPEN), line(moved), line(OPEN[:2])]))
        settings = dict(tile_size=50, labels=LABELS, intersection_percentage=0.9)
        with self.subTest("slide"), self.assertWarnsRegex(UserWarning, WARNING):
            slide = MultiResWholeSlideImage(self.root / "s1.ndpi", SyntheticBackend, annotation_path=str(self.path))
            self.assertEqual([a.geometry.area for a in slide.annotation.annotations], [40000, 40000, 10000, 10000])

        with self.subTest("get_files"), self.assertWarnsRegex(UserWarning, WARNING):
            files = utils.get_files(annotations_dir=self.root, **settings)[1]
            tiles = [tuple(tile.bounds) for tile in files[0].open().annotations]
            self.assertEqual(len(tiles), len(set(tiles)))
            for shape, number in ((SQUARE, 16), (OPEN, 16)):
                inside = geometry.Polygon(shape)
                self.assertEqual(sum(inside.contains(geometry.box(*tile)) for tile in tiles), number)
            self.assertGreater(len(tiles), 32)

        with self.subTest("create_batch_sampler"), self.assertWarnsRegex(UserWarning, WARNING):
            factory = utils.whole_slide_files_from_folder_factory

            def synthetic(*args, **kwargs):
                if "image_backend" in kwargs:
                    kwargs["image_backend"] = SyntheticBackend
                return factory(*args, **kwargs)

            with mock.patch.object(utils, "whole_slide_files_from_folder_factory", synthetic):
                _, references, _ = utils.create_batch_sampler(self.root, self.root, **settings)
            found = 0
            while references.batch():
                found += 1
            self.assertEqual(found, len(tiles))


if __name__ == "__main__":
    unittest.main()

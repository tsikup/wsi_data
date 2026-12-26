"""Numbers of the labels: given, or taken from the QuPath classes of the file."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np
from wholeslidedata.data.files import WholeSlideAnnotationFile
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser as OriginalParser

from test_wholeslideimage import SyntheticBackend
from wsi_data.wholeslidedata import utils
from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile, MyWholeSlideImageFile
from wsi_data.wholeslidedata.parser import QuPathAnnotationParser
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

NAMES = ("tumor", "Stroma", "healthy", "Tumor", None)
FILES = {"mrwsi": MultiResWholeSlideImageFile, "wsi": MyWholeSlideImageFile}


def outline(number, name) -> dict:
    """A square of 100 pixels; square number n starts at x = 200 n."""
    x = 200 * number
    corners = [[x, 100], [x + 100, 100], [x + 100, 200], [x, 200], [x, 100]]
    properties = {} if name is None else {"classification": {"name": name}}
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [corners]}, "properties": properties}


def numbers(annotations) -> list:
    return [(annotation.label.name, annotation.label.value) for annotation in annotations]


class TestLabelNumbers(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.path = Path(tmpdir.name) / "s1.geojson"
        self.write(*NAMES)

    def write(self, *names) -> None:
        self.path.write_text(json.dumps([outline(number, name) for number, name in enumerate(names)]))

    def slide(self, labels=None, cls=MultiResWholeSlideImage):
        return cls(self.path.with_suffix(".tif"), SyntheticBackend, annotation_path=str(self.path), labels=labels)

    def test_a_slide_uses_the_given_labels(self) -> None:
        for cls in (MultiResWholeSlideImage, MyWholeSlideImage):
            for labels, expected in (
                ({"tumor": 7}, [("tumor", 7)] * 2),
                ({"TUMOR": 7, "stroma": 3}, [("tumor", 7), ("stroma", 3), ("tumor", 7)]),
                (["stroma", "tumor"], [("tumor", 2), ("stroma", 1), ("tumor", 2)]),
            ):
                with self.subTest(cls.__name__, labels=labels):
                    slide = self.slide(labels, cls)
                    self.assertEqual(numbers(slide.annotation.annotations), expected)
                    _, mask = slide.get_data(50, 150, 40, 40, 0.25, with_mask=True)
                    mask = mask["target"] if cls is MultiResWholeSlideImage else mask
                    np.testing.assert_array_equal(mask, np.full((40, 40), dict(expected)["tumor"]))

    def test_classes_of_the_file_in_alphabetical_order(self) -> None:
        expected = [("tumor", 3), ("stroma", 2), ("healthy", 1), ("tumor", 3)]
        self.assertEqual(numbers(self.slide().annotation.annotations), expected)
        code = (
            "import json, sys; from wsi_data.wholeslidedata.parser import QuPathAnnotationParser as Parser; "
            "print(json.dumps([(a.label.name, a.label.value) for a in Parser().parse(sys.argv[1])]))"
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        runs = [
            subprocess.Popen([sys.executable, "-B", "-c", code, str(self.path)],
                             env={**env, "PYTHONHASHSEED": seed}, stdout=subprocess.PIPE, text=True)
            for seed in ("1", "2", "3")
        ]
        for run in runs:
            output, _ = run.communicate()
            self.assertEqual(run.returncode, 0)
            self.assertEqual([tuple(pair) for pair in json.loads(output)], expected)

    def test_a_file_without_classes(self) -> None:
        self.write(None, None)
        self.assertEqual(numbers(self.slide().annotation.annotations), [("annotation", 1)] * 2)

    def test_nothing_found_is_a_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, r"s1\.geojson has no annotations with the labels \['other'\]"):
            self.slide({"other": 1})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # wholeslidedata warns about an empty file
            for text in ("[]", ""):
                self.path.write_text(text)
                with self.subTest(text), self.assertRaisesRegex(ValueError, r"s1\.geojson has no annotations$"):
                    self.slide()

    def test_a_slide_without_an_annotation_file(self) -> None:
        for labels in (None, {"tumor": 7}):
            slide = MultiResWholeSlideImage(self.path.with_suffix(".tif"), SyntheticBackend, labels=labels)
            self.assertIsNone(slide.annotation)
            self.assertEqual(slide.get_data(50, 150, 40, 40, 0.25)["target"].shape, (40, 40, 3))

    def test_batch_sampler(self) -> None:
        self.write("tissue", "tumor")
        own = QuPathAnnotationParser(labels={"tissue": 8, "tumor": 9})
        for file_type, cls in FILES.items():
            for parser, labels, expected in (
                (None, {"tumor": 5, "tissue": 3}, [3, 5]),
                (OriginalParser, {"tumor": 5, "tissue": 3}, [3, 5]),
                (QuPathAnnotationParser, {"tumor": 5, "tissue": 3}, [3, 5]),
                (None, None, [1, 2]),
                (QuPathAnnotationParser, None, [1, 2]),
                (own, {"tumor": 5, "tissue": 3}, [8, 9]),
                (own, None, [8, 9]),
            ):
                with self.subTest(file_type, parser=parser, labels=labels):
                    batches, references, _ = utils.create_batch_sampler(
                        image_files=[cls("default", self.path.with_suffix(".tif"), image_backend=SyntheticBackend)],
                        annotation_files=[WholeSlideAnnotationFile("default", self.path, annotation_parser=parser)],
                        file_type=file_type,
                        tile_size=40,
                        labels=labels,
                        spacing={"target": 0.25} if file_type == "mrwsi" else 0.25,
                    )
                    found = []
                    while chosen := references.batch():
                        _, (sample,) = batches.batch(chosen)
                        found += [np.unique(mask).tolist() for sizes in sample.values() for mask in sizes.values()]
                    self.assertEqual(found, [[number] for number in expected])


if __name__ == "__main__":
    unittest.main()

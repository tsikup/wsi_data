"""Which slide and annotation files are found, and in which order. The files are empty; none is opened."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from wholeslidedata.data.files import WholeSlideAnnotationFile, WholeSlideImageFile
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser

from test_wholeslideimage import SyntheticBackend
from wsi_data.wholeslidedata import utils
from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile, MyWholeSlideImageFile

# By extension in the order of EXTENSIONS, then in natural order.
SLIDES = ["s1.tif", "s02.tif", "s2.tif", "s10.tif", "s3.svs", "s1.ndpi", "s2.ndpi", "s10.ndpi"]
NDPI = ["s1", "s2", "s10"]
LABELS = {"tissue": 1}
CLASSES = {"mrwsi": MultiResWholeSlideImageFile, "wsi": MyWholeSlideImageFile, "wsa": WholeSlideAnnotationFile}


class Stop(Exception):
    """Carries the associations out of create_batch_sampler before it opens a file."""


def associations(slides, annotations, **settings) -> list:
    associate = utils.associate_files

    def stop(*args, **kwargs):
        raise Stop(associate(*args, **kwargs))

    with mock.patch.object(utils, "associate_files", stop):
        try:
            utils.create_batch_sampler(slides, annotations, **settings)
        except Stop as stopped:
            return [
                [key, *(file.path.name for kind in ("wsi", "wsa") for file in files[kind])]
                for key, files in stopped.args[0].items()
            ]


def names(files) -> list:
    return [file.path.name for file in files]


def found(slides, annotations) -> dict:
    """Everything whose order matters, as names."""
    images, tiles = utils.get_files(slides, annotations)
    return {
        "slides": names(utils.whole_slide_files_from_folder_factory(slides, "mrwsi")),
        "get_files": [names(images), names(tiles)],
        "associations": associations(slides, annotations),
    }


class SlideFolder(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)
        self.slides, self.annotations = self.folders("data")

    def folders(self, name, order=1) -> tuple[Path, Path]:
        slides, annotations = self.root / name / "slides", self.root / name / "annotations"
        for folder, files in ((slides, SLIDES), (annotations, [f"{name}.geojson" for name in NDPI])):
            folder.mkdir(parents=True)
            for file in files[::order]:
                (folder / file).touch()
        return slides, annotations


class TestOrder(SlideFolder):
    expected = {
        "slides": SLIDES,
        "get_files": [[f"{name}.ndpi" for name in NDPI], [f"{name}.geojson" for name in NDPI]],
        "associations": [[name, f"{name}.ndpi", f"{name}.geojson"] for name in NDPI],
    }

    def test_order_under_different_hash_seeds(self) -> None:
        code = "import json, sys, test_slide_files as t; print(json.dumps(t.found(*sys.argv[1:])))"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        runs = [
            subprocess.Popen([sys.executable, "-B", "-c", code, str(self.slides), str(self.annotations)],
                             env={**env, "PYTHONHASHSEED": seed}, stdout=subprocess.PIPE, text=True)
            for seed in ("1", "2")
        ]
        for run in runs:
            output, _ = run.communicate()
            self.assertEqual(run.returncode, 0)
            self.assertEqual(json.loads(output), self.expected)

    def test_order_does_not_depend_on_the_file_system(self) -> None:
        self.assertEqual(found(*self.folders("reversed", order=-1)), self.expected)
        glob = Path.glob
        for order in (sorted, lambda paths: sorted(paths, reverse=True)):
            with mock.patch.object(Path, "glob", lambda folder, pattern: order(glob(folder, pattern))):
                self.assertEqual(found(self.slides, self.annotations), self.expected)

    def test_given_paths_keep_their_order_without_repeats(self) -> None:
        paths = [self.slides / name for name in ("s10.tif", "s1.tif", "s2.tif", "s1.tif")]
        files = utils.factory_sources_from_paths(MultiResWholeSlideImageFile, "default", paths, [], [])
        self.assertEqual(names(files), ["s10.tif", "s1.tif", "s2.tif"])


class TestFolderNames(SlideFolder):
    def test_only_file_names_are_matched(self) -> None:
        # The first name would exclude every slide, the second every annotation; the third would match any filter.
        for folder in ("masks", "tif", "all.ndpi.geojson"):
            with self.subTest(folder=folder):
                slides, annotations = self.folders(folder)
                (slides / "s1_mask.ndpi").touch()
                self.assertEqual(found(slides, annotations)["get_files"], TestOrder.expected["get_files"])
                self.assertEqual(associations(slides, annotations), TestOrder.expected["associations"])

    def test_a_folder_name_does_not_satisfy_a_filter(self) -> None:
        slides, _ = self.folders("case_a")
        with self.assertRaises(utils.NoSourceFilesInFolderError):
            utils.whole_slide_files_from_folder_factory(slides, "wsi", filters=["case_a"])

    def test_recursive(self) -> None:
        files = utils.whole_slide_files_from_folder_factory(
            self.root, "wsi", filters=[".ndpi"], excludes=["slides"], recursive=True
        )
        self.assertEqual(names(files), [f"{name}.ndpi" for name in NDPI])


class TestFileTypes(SlideFolder):
    def test_class_and_name_give_the_same_files(self) -> None:
        for name, file_class in CLASSES.items():
            with self.subTest(name):
                folder = self.annotations if name == "wsa" else self.slides
                by_name = utils.whole_slide_files_from_folder_factory(folder, name)
                by_class = utils.whole_slide_files_from_folder_factory(folder, file_class)
                self.assertEqual([(type(f), f.path) for f in by_class], [(type(f), f.path) for f in by_name])
                self.assertEqual({type(f) for f in by_class}, {file_class})

    def test_other_file_types_are_rejected(self) -> None:
        for file_type in ("invalid", None, str, 1, []):
            with self.subTest(file_type=file_type), self.assertRaisesRegex(ValueError, "file_type"):
                utils.whole_slide_files_from_folder_factory(self.slides, file_type)

    def test_batch_sampler_and_get_files_take_names_only(self) -> None:
        for file_type in ("invalid", "wsa", MultiResWholeSlideImageFile, WholeSlideImageFile):
            with self.subTest(file_type=file_type):
                with self.assertRaisesRegex(ValueError, "file_type"):
                    utils.create_batch_sampler(self.slides, self.annotations, file_type=file_type)
                with self.assertRaisesRegex(ValueError, "file_type"):
                    utils.create_batch_sampler(image_files=[], annotation_files=[], file_type=file_type)
                with self.assertRaisesRegex(ValueError, "file_type"):
                    utils.get_files(self.slides, file_type=file_type)
        self.assertEqual(
            associations(self.slides, self.annotations, file_type="wsi", spacing=0.5),
            TestOrder.expected["associations"],
        )


class TestDefaultSpacing(SlideFolder):
    def first_batch(self, file_type, **settings):
        """Read one batch of a slide with levels at 0.25, 0.5, 1 and 2, and one square without its lower right corner."""
        corners = [[200, 200], [800, 200], [800, 260], [260, 800], [200, 800], [200, 200]]
        annotation = {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [corners]},
            "properties": {"classification": {"name": "tissue"}},
        }
        path = self.root / "s1.geojson"
        path.write_text(json.dumps([annotation]))
        batches, references, shape = utils.create_batch_sampler(
            image_files=[CLASSES[file_type]("default", self.root / "s1.tif", image_backend=SyntheticBackend)],
            annotation_files=[WholeSlideAnnotationFile("default", path, annotation_parser=QuPathAnnotationParser(labels=LABELS))],
            file_type=file_type,
            tile_size=64,
            labels=LABELS,
            **settings,
        )
        SyntheticBackend.reads = []
        batch = batches.batch(references.batch())
        asked = settings.get("spacing", {"target": 0.5, "context": 2.0} if file_type == "mrwsi" else 0.5)
        keys = list(asked.items()) if file_type == "mrwsi" else [asked]
        for samples in batch:
            self.assertEqual([list(sample) for sample in samples], [keys])
        images_and_masks = [
            tile
            for samples in batch
            for sample in samples
            for by_size in sample.values()
            for tile in by_size.values()
        ]
        return images_and_masks, SyntheticBackend.reads, shape.spacing

    def test_default_is_the_documented_spacing(self) -> None:
        image, mask = (64, 64, 3), (64, 64)
        for file_type, spacing, shapes in (
            ("wsi", 0.5, [image, mask]),
            ("mrwsi", {"target": 0.5, "context": 2.0}, [image, image, mask, mask]),
        ):
            with self.subTest(file_type):
                default, given = self.first_batch(file_type), self.first_batch(file_type, spacing=spacing)
                self.assertEqual(len(default[1]), len(shapes) // 2)
                self.assertEqual([tile.shape for tile in default[0]], shapes)
                self.assertTrue(all(tile.any() for tile in default[0]))
                self.assertEqual(default[1:], given[1:])
                for tile, other in zip(default[0], given[0], strict=True):
                    np.testing.assert_array_equal(tile, other)

    def test_other_spacing_names_are_read_like_context(self) -> None:
        for name in ("10x", "details", "graph"):
            with self.subTest(name):
                tiles, reads, _ = self.first_batch("mrwsi", spacing={"target": 0.5, name: 1.0})
                self.assertEqual([tile.shape for tile in tiles], [(64, 64, 3)] * 2 + [(64, 64)] * 2)
                as_context, _, _ = self.first_batch("mrwsi", spacing={"target": 0.5, "context": 1.0})
                for tile, expected in zip(tiles, as_context):
                    np.testing.assert_array_equal(tile, expected)

    def test_one_resolution_rejects_slides_that_cannot_resize(self) -> None:
        with mock.patch.dict(CLASSES, wsi=WholeSlideImageFile), self.assertRaisesRegex(TypeError, "MyWholeSlideImageFile"):
            self.first_batch("wsi")
        with mock.patch.dict(CLASSES, wsi=MultiResWholeSlideImageFile):
            self.first_batch("wsi", spacing=0.75)

    def test_one_resolution_gives_the_target_tile_of_several(self) -> None:
        for spacing, read in ((0.5, 64), (0.75, 96), (1.5, 96), (2.0, 64)):
            with self.subTest(spacing):
                (image, mask), reads, _ = self.first_batch("wsi", spacing=spacing)
                self.assertEqual([size[2:4] for size in reads], [(read, read)])
                self.assertEqual((image.shape, mask.shape), ((64, 64, 3), (64, 64)))
                both, _, _ = self.first_batch("mrwsi", spacing={"target": spacing, "context": 2.0})
                np.testing.assert_array_equal(image, both[0])
                np.testing.assert_array_equal(mask, both[2])
                # The corner is cut off along x + y = 1060 at level 0; pixels on that line can go either way.
                left, top = reads[0][:2]
                centres = (np.arange(64) + 0.5) * spacing / 0.25
                position = (left + centres)[None, :] + (top + centres)[:, None]
                self.assertTrue((mask[position < 1050] == 1).all())
                self.assertTrue((mask[position > 1070] == 0).all())
                self.assertEqual(set(np.unique(mask)), {0, 1})


if __name__ == "__main__":
    unittest.main()

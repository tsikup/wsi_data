"""Which slide and annotation files are found, and in which order. The files are empty; none is opened."""
import copy
import ctypes
import json
import os
import pickle
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np
from shapely import geometry
from torch.utils.data import DataLoader
from wholeslidedata import WholeSlideAnnotation
from wholeslidedata.annotation.callbacks import OffsetAnnotationCallback
from wholeslidedata.data.dataset import fix_annotation_offsets
from wholeslidedata.data.files import WholeSlideAnnotationFile, WholeSlideImageFile
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser

from test_wholeslideimage import SyntheticBackend
from wsi_data.datasets.wsi_datasets import Single_WSI_Dataset
from wsi_data.wholeslidedata import utils
from wsi_data.wholeslidedata.callbacks import AnnotationMaskSampler, MaskedTiledAnnotationCallback
from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile, MyWholeSlideImageFile
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

# By extension in the order of EXTENSIONS, then in natural order.
SLIDES = ["s1.tif", "s02.tif", "s2.tif", "s10.tif", "s3.svs", "s1.ndpi", "s2.ndpi", "s10.ndpi"]
NDPI = ["s1", "s2", "s10"]
LABELS = {"tissue": 1}
COPIES = {"pickle": lambda value: pickle.loads(pickle.dumps(value)), "deepcopy": copy.deepcopy}
CLASSES = {"mrwsi": MultiResWholeSlideImageFile, "wsi": MyWholeSlideImageFile, "wsa": WholeSlideAnnotationFile}


class OpenHandleBackend(SyntheticBackend):
    """Cannot be pickled or copied while it is open, like openslide."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.handle = ctypes.pointer(ctypes.c_int())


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



def box(x1, y1, x2, y2) -> list:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]


class TestTileMasks(SlideFolder):
    """Masks of tiles of 100x100 pixels at level 0 (spacing 0.25)."""

    SQUARE = box(200, 200, 300, 300)

    LABELS = {"one": 1, "two": 2, "seven": 7}

    def write(self, name, shapes) -> Path:
        """shapes: (label name, outline, *holes)"""
        path = self.root / f"{name}.geojson"
        path.write_text(json.dumps([
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": rings},
                "properties": {"classification": {"name": name}},
            }
            for name, *rings in shapes
        ]))
        return path

    def tiling(self, *label_names, intersection=1.0) -> MaskedTiledAnnotationCallback:
        return MaskedTiledAnnotationCallback(
            100, label_names or list(self.LABELS), full_coverage=True, intersection_percentage=intersection
        )

    def samplers(self, files, callbacks, spacing=0.25, file_type="wsi") -> tuple:
        parser = QuPathAnnotationParser(labels=self.LABELS, callbacks=callbacks)
        return utils.create_batch_sampler(
            image_files=[
                CLASSES[file_type]("default", self.root / f"{name}.tif", image_backend=SyntheticBackend) for name in files
            ],
            annotation_files=[
                WholeSlideAnnotationFile("default", self.write(name, shapes), annotation_parser=parser)
                for name, shapes in files.items()
            ],
            file_type=file_type,
            tile_size=100,
            labels=self.LABELS,
            spacing=spacing,
        )[:2]

    def masks(self, *shapes, intersection=1.0, callbacks=None, **settings) -> dict:
        """The masks, by the upper left corner of the tile."""
        callbacks = callbacks or (self.tiling(intersection=intersection),)
        batches, references = self.samplers({"s1": shapes}, callbacks, **settings)
        found = {}
        for _ in range(len(references)):
            (reference,) = references.batch()
            _, (sample,) = batches.batch([reference])
            masks = [mask for by_size in sample.values() for mask in by_size.values()]
            corner = tuple(int(value) - 50 for value in reference["point"])
            found[corner] = masks[0] if len(masks) == 1 else masks
        return found

    def assert_mask(self, mask, *areas) -> None:
        """areas: ((x1, y1, x2, y2), label) in pixels of the tile. Both end pixels belong to an area."""
        expected = np.zeros((100, 100), np.uint8)
        for (x1, y1, x2, y2), label in areas:
            expected[y1:y2 + 1, x1:x2 + 1] = label
        np.testing.assert_array_equal(mask, expected)

    def test_two_labels_and_nothing(self) -> None:
        # 40% of the tile is label 1, 30% is label 2, the rest has no annotation.
        one, two = ("one", box(200, 200, 240, 300)), ("two", box(240, 200, 270, 300))
        areas = ((0, 0, 40, 99), 1), ((40, 0, 70, 99), 2)
        for shapes in ((one, two), (two, one)):
            found = self.masks(*shapes, intersection=0.4)
            self.assertEqual(list(found), [(200, 200)])
            self.assert_mask(found[200, 200], *areas)
        found = self.masks(one, two, intersection=0.3)
        self.assertEqual(sorted(found), [(200, 200), (240, 200)])
        self.assert_mask(found[200, 200], *areas)
        self.assert_mask(found[240, 200], ((0, 0, 0, 99), 1), ((0, 0, 30, 99), 2))

    def test_an_annotation_too_small_for_a_tile_is_in_the_mask(self) -> None:
        found = self.masks(("one", box(200, 200, 400, 300)), ("two", box(200, 200, 250, 250)))
        self.assertEqual(sorted(found), [(200, 200), (300, 200)])
        self.assert_mask(found[200, 200], ((0, 0, 99, 99), 1), ((0, 0, 50, 50), 2))
        self.assert_mask(found[300, 200], ((0, 0, 99, 99), 1))

    def test_a_hole_has_no_label(self) -> None:
        found = self.masks(("one", self.SQUARE, box(230, 230, 270, 270)), intersection=0.8)
        self.assert_mask(found[200, 200], ((0, 0, 99, 99), 1), ((30, 30, 70, 70), 0))

    def test_a_label_that_is_not_tiled_is_in_the_mask(self) -> None:
        found = self.masks(("one", self.SQUARE), ("seven", box(210, 210, 220, 220)), callbacks=[self.tiling("one")])
        self.assert_mask(found[200, 200], ((0, 0, 99, 99), 1), ((10, 10, 20, 20), 7))

    def test_annotations_without_a_kept_tile_are_in_the_mask(self) -> None:
        shapes = ("one", self.SQUARE), ("two", box(210, 210, 220, 220))
        found = self.masks(*shapes, callbacks=[self.tiling("two")])  # no tile at all; `one` is kept as it is
        self.assertEqual(list(found), [(200, 200)])
        self.assert_mask(found[200, 200], ((0, 0, 99, 99), 1), ((10, 10, 20, 20), 2))

    def test_a_callback_for_each_label(self) -> None:
        shapes = ("one", self.SQUARE), ("two", box(200, 200, 300, 250))
        one, two = self.tiling("one", intersection=0.5), self.tiling("two", intersection=0.5)
        for callbacks in ((one, two), (two, one)):
            for ordered in (shapes, shapes[::-1]):
                found = self.masks(*ordered, callbacks=callbacks)
                self.assert_mask(found[200, 200], ((0, 0, 99, 99), 1), ((0, 0, 99, 50), 2))

    def test_masks_follow_annotations_that_are_moved(self) -> None:
        shapes = ("one", self.SQUARE), ("two", box(210, 210, 220, 230)), ("seven", box(250, 250, 260, 260))
        move = OffsetAnnotationCallback(100, 40)
        tiling, second = self.tiling("one"), self.tiling("two")
        for callbacks in ((move, tiling), (tiling, move), (tiling, move, second), (tiling, move, second, move)):
            with self.subTest([type(callback).__name__ for callback in callbacks]):
                x, y = (200 + 100 * callbacks.count(move), 200 + 40 * callbacks.count(move))
                mask = self.masks(*shapes, callbacks=callbacks)[x, y]
                self.assert_mask(mask, ((0, 0, 99, 99), 1), ((10, 10, 20, 30), 2), ((50, 50, 60, 60), 7))
        batches, references = self.samplers({"s1": shapes}, [tiling])
        with mock.patch("wholeslidedata.data.dataset.get_offset", return_value=(100, 40)):
            for _ in range(2):  # the second time after a mask was drawn
                fix_annotation_offsets(batches.dataset)
                _, (sample,) = batches.batch(references.batch())
                references._label_sampler.reset()
                references._annotation_sampler.reset()
                (mask,) = [mask for by_size in sample.values() for mask in by_size.values()]
                self.assert_mask(mask, ((0, 0, 99, 99), 1), ((10, 10, 20, 30), 2), ((50, 50, 60, 60), 7))

    def test_a_second_tiling_after_a_move(self) -> None:
        shapes = ("two", box(210, 210, 220, 230)), ("one", self.SQUARE)
        callbacks = [self.tiling("one"), OffsetAnnotationCallback(100, 40), self.tiling("two", intersection=0.01)]
        found = self.masks(*shapes, callbacks=callbacks)
        self.assertEqual(sorted(found), [(300, 240), (310, 250)])
        self.assert_mask(found[300, 240], ((0, 0, 99, 99), 1), ((10, 10, 20, 30), 2))
        self.assert_mask(found[310, 250], ((0, 0, 90, 90), 1), ((0, 0, 10, 20), 2))

    def test_an_object_that_only_selects_annotations(self) -> None:
        annotations = WholeSlideAnnotation(self.write("s1", [("one", self.SQUARE)]), labels=self.LABELS)
        only_select = SimpleNamespace(select_annotations=annotations.select_annotations)
        self.assert_mask(AnnotationMaskSampler().sample(only_select, (250, 250), (100, 100), 1), ((0, 0, 99, 99), 1))

    def test_capitals_in_label_names_do_not_matter(self) -> None:
        self.write("s1", [("One", box(200, 200, 400, 400)), ("two", box(500, 200, 600, 400))])
        found = []
        for labels in ({"one": 1, "two": 2}, {"One": 1, "TWO": 2}):
            with self.subTest(labels):
                _, (file,) = utils.get_files(annotations_dir=self.root, labels=labels, tile_size=100)
                found.append([(tile.label.value, tuple(tile.bounds)) for tile in file.open().annotations])
                self.assertEqual(len(found[-1]), 6)
        self.assertEqual(found[0], found[1])

    def test_order_of_the_tiles(self) -> None:
        files = {
            "s2": [("two", box(200, 200, 300, 400)), ("one", box(200, 200, 400, 300))],
            "s1": [("one", box(500, 500, 600, 700)), ("one", box(500, 500, 600, 600))],
        }
        batches, references = self.samplers(files, [self.tiling()])
        found = []
        while batch := references.batch():
            reference = batch[0]["reference"]
            annotation = batches.dataset.get_annotation_from_reference(reference)
            corner = tuple(int(value) - 50 for value in batch[0]["point"])
            found.append((reference.file_key, annotation.label.name, corner))
        self.assertEqual(found, [
            ("s1", "one", (500, 500)), ("s1", "one", (500, 600)), ("s1", "one", (500, 500)),
            ("s2", "one", (200, 200)), ("s2", "one", (300, 200)),
            ("s2", "two", (200, 200)), ("s2", "two", (200, 300)),
        ])

    def test_several_files_and_a_rescaled_spacing(self) -> None:
        files = {
            "s1": [("one", box(200, 200, 900, 900)), ("two", box(400, 380, 520, 560))],
            "s2": [("two", box(200, 200, 900, 700)), ("one", box(500, 650, 700, 900)), ("seven", box(300, 300, 333, 350))],
        }
        batches, references = self.samplers(files, [self.tiling(intersection=0.3)], spacing=0.75)
        plain = {}
        for name in files:
            plain[name] = MyWholeSlideImage("synthetic", backend=SyntheticBackend)
            parser = QuPathAnnotationParser(labels=self.LABELS)
            plain[name].annotation = WholeSlideAnnotation(self.root / f"{name}.geojson", parser=parser)
        seen = []
        while batch := references.batch():
            (images,), (masks,) = batches.batch(batch)
            (image,), (mask,) = [[tile for by_size in part.values() for tile in by_size.values()] for part in (images, masks)]
            name, point = batch[0]["reference"].file_key, batch[0]["point"]
            expected = plain[name].get_data(*point, 100, 100, 0.75, with_mask=True)
            np.testing.assert_array_equal(image, expected[0])
            np.testing.assert_array_equal(mask, expected[1])
            seen.append(name)
        self.assertEqual({*seen}, {"s1", "s2"})
        self.assertGreater(sum(first != second for first, second in zip(seen, seen[1:])), 1)  # files take turns

    def test_slides_give_the_same_masks_with_and_without_tiling(self) -> None:
        shapes = {"one": geometry.box(200, 200, 340, 300), "two": geometry.box(220, 220, 260, 330)}
        path = self.root / "s1.geojson"
        path.write_text(json.dumps([
            {
                "type": "Feature",
                "geometry": geometry.mapping(shape),
                "properties": {"classification": {"name": name}},
            }
            for name, shape in shapes.items()
        ]))
        tiles = MaskedTiledAnnotationCallback(100, list(shapes), full_coverage=True, intersection_percentage=0.4)
        for slide_class in (MultiResWholeSlideImage, MyWholeSlideImage):
            masks = []
            for callbacks in ((), (tiles,)):
                parser = QuPathAnnotationParser(labels={"one": 1, "two": 2}, callbacks=callbacks)
                slide = slide_class("synthetic", backend=SyntheticBackend)
                slide.annotation = WholeSlideAnnotation(path, parser=parser)
                spacing = {"target": 0.25} if slide_class is MultiResWholeSlideImage else 0.25
                _, mask = slide.get_data(270, 260, 100, 100, spacing, with_mask=True)
                masks.append(mask["target"] if isinstance(mask, dict) else mask)
            with self.subTest(slide_class.__name__):
                self.assertEqual(np.unique(masks[0]).tolist(), [0, 1, 2])
                np.testing.assert_array_equal(*masks)

    def test_context_shows_the_annotation_outside_the_kept_tiles(self) -> None:
        # One tile fits in the 150x150 square. At 1.0 the context covers 400 pixels from (50, 50).
        found = self.masks(("one", box(200, 200, 350, 350)), spacing={"target": 0.25, "context": 1.0}, file_type="mrwsi")
        self.assertEqual(list(found), [(200, 200)])
        target, context = found[200, 200]
        self.assert_mask(target, ((0, 0, 99, 99), 1))
        self.assertTrue((context[38:75, 38:75] == 1).all())
        self.assertEqual(int(context[:37].sum() + context[76:].sum() + context[:, :37].sum() + context[:, 76:].sum()), 0)

    def test_copied_annotations_give_the_same_masks(self) -> None:
        path = self.write("s1", [("one", box(200, 200, 300, 300)), ("two", box(200, 200, 250, 250))])
        for callbacks in ((), (self.tiling(),)):
            for used_before in (False, True):
                for name, duplicate in COPIES.items():
                    with self.subTest(name, tiled=bool(callbacks), used_before=used_before):
                        parser = QuPathAnnotationParser(labels=self.LABELS, callbacks=callbacks)
                        annotations = WholeSlideAnnotation(path, parser=parser)
                        if used_before:
                            AnnotationMaskSampler().sample(annotations, (250, 250), (100, 100), 1)
                        copied = duplicate(duplicate(annotations))
                        mask = AnnotationMaskSampler().sample(copied, (250, 250), (100, 100), 1)
                        self.assert_mask(mask, ((0, 0, 99, 99), 1), ((0, 0, 50, 50), 2))

    def test_copied_annotations_select_their_own_annotations(self) -> None:
        shapes = [("two", box(200, 200, 250, 250)), ("one", box(200, 200, 300, 300)), ("one", box(600, 600, 700, 700))]
        annotations = WholeSlideAnnotation(self.write("s1", shapes), labels=self.LABELS, parser=QuPathAnnotationParser)
        areas = {(250, 250, 100, 100): 2, (650, 650, 20, 20): 1, (450, 450, 900, 900): 3, (900, 900, 10, 10): 0}
        for name, duplicate in COPIES.items():
            with self.subTest(name):
                copied = duplicate(annotations)
                for area, count in areas.items():
                    selected = copied.select_annotations(*area)
                    self.assertEqual(len(selected), count)
                    self.assertEqual(
                        [a.index for a in selected], [a.index for a in annotations.select_annotations(*area)]
                    )
                    self.assertTrue(all(any(a is own for own in copied.annotations) for a in selected))

    def test_workers_give_the_masks_of_the_main_process(self) -> None:
        path = self.write("s1", [("one", box(200, 200, 400, 300)), ("two", box(200, 200, 250, 250))])
        parser = QuPathAnnotationParser(labels=self.LABELS, callbacks=(self.tiling(),))
        annotation_file = WholeSlideAnnotationFile("default", path, annotation_parser=parser)
        for file_type, spacing in (("wsi", 0.25), ("mrwsi", {"target": 0.25, "context": 0.5})):
            dataset = Single_WSI_Dataset(
                CLASSES[file_type]("default", self.root / "s1.tif", image_backend=SyntheticBackend),
                annotation_file.open().annotations, 100, spacing, segmentation=True, wsa=annotation_file,
            )
            expected = [dataset[i] for i in range(len(dataset))]  # opens the slide and its annotations
            self.assertEqual(len(expected), 2)
            self.assertEqual(np.unique(expected[0]["target"]["mask_array"]).tolist(), [1, 2])
            for method in ("fork", "spawn"):
                with self.subTest(file_type, method=method):
                    loader = DataLoader(dataset, batch_size=None, num_workers=1, multiprocessing_context=method)
                    for item, own in zip(loader, expected, strict=True):
                        for key in own:
                            np.testing.assert_array_equal(item[key]["mask_array"], own[key]["mask_array"])

    def test_copied_batch_sampler_gives_the_same_masks(self) -> None:
        shapes = [("one", box(200, 200, 300, 300)), ("two", box(200, 200, 250, 250))]
        batches, references = self.samplers({"s1": shapes}, (self.tiling(),))
        batch = references.batch()
        batches.batch(batch)  # opens the slide and its annotations
        for name, duplicate in COPIES.items():
            with self.subTest(name):
                _, (sample,) = duplicate(batches).batch(batch)
                (mask,) = [mask for by_size in sample.values() for mask in by_size.values()]
                self.assert_mask(mask, ((0, 0, 99, 99), 1), ((0, 0, 50, 50), 2))

    def slide_dataset(self, wsa, spacing=0.25, **settings) -> Single_WSI_Dataset:
        """Two tiles of 100x100 pixels; the first has the labels 1 and 2, the second only 1."""
        file_type = "mrwsi" if isinstance(spacing, dict) else "wsi"
        file = CLASSES[file_type]("default", self.root / "s1.tif", image_backend=OpenHandleBackend)
        centres = [SimpleNamespace(center=(x, 250)) for x in (250, 350)]
        return Single_WSI_Dataset(file, centres, 100, spacing, wsa=wsa, **settings)

    def annotation_file(self) -> WholeSlideAnnotationFile:
        path = self.write("s1", [("one", box(200, 200, 400, 300)), ("two", box(200, 200, 250, 250))])
        parser = QuPathAnnotationParser(labels=self.LABELS, callbacks=(self.tiling(),))
        return WholeSlideAnnotationFile("default", path, annotation_parser=parser)

    def assert_same_items(self, items, expected) -> None:
        for item, own in zip(items, expected, strict=True):
            self.assertEqual(list(item), list(own))
            for key in own:
                self.assertEqual(list(item[key]), list(own[key]))
                for field in own[key]:
                    np.testing.assert_array_equal(item[key][field], own[key][field])

    def test_parsed_annotations_give_the_masks_of_their_file(self) -> None:
        file = self.annotation_file()
        for spacing in (0.25, {"target": 0.25, "context": 0.5}):
            with self.subTest(spacing=spacing):
                from_file = self.slide_dataset(file, spacing, segmentation=True)
                parsed = self.slide_dataset(file.open(), spacing, segmentation=True)
                items = [from_file[0], from_file[1]]
                self.assertEqual([np.unique(item["target"]["mask_array"]).tolist() for item in items], [[1, 2], [1]])
                self.assert_same_items([parsed[0], parsed[1]], items)

    def test_dataset_can_be_sent_to_workers_after_a_tile_was_read(self) -> None:
        file = self.annotation_file()
        cases = {
            "file": (file, True), "parsed annotations": (file.open(), True), "no masks": (None, False),
        }
        for name, (wsa, segmentation) in cases.items():
            for spacing in (0.25, {"target": 0.25, "context": 0.5}):
                dataset = self.slide_dataset(wsa, spacing, segmentation=segmentation)
                expected = [dataset[0], dataset[1]]
                opened = dataset.wsi
                # Starting workers is slow, and spawn sends the dataset by pickling, as tested below for every case.
                for method in ("fork", "spawn") if name == "file" else ():
                    with self.subTest(name, spacing=spacing, method=method):
                        loader = DataLoader(dataset, batch_size=None, num_workers=1, multiprocessing_context=method)
                        self.assert_same_items(loader, expected)
                for method, duplicate in COPIES.items():
                    with self.subTest(name, spacing=spacing, method=method):
                        copied = duplicate(dataset)
                        self.assertIsNone(copied.wsi)
                        self.assert_same_items([copied[0], copied[1]], expected)
                self.assertIs(dataset.wsi, opened)  # the original keeps its open slide

    def test_annotations_of_the_slide_are_kept_without_wsa(self) -> None:
        dataset = self.slide_dataset(None, segmentation=True)
        slide = dataset.image_file.open()
        slide.annotation = self.annotation_file().open()
        dataset.image_file = SimpleNamespace(open=lambda: slide)
        self.assertEqual(np.unique(dataset[0]["target"]["mask_array"]).tolist(), [1, 2])

    def test_copies_use_the_annotations_that_the_open_slide_has(self) -> None:
        other = WholeSlideAnnotation(
            self.write("other", [("seven", box(200, 200, 400, 300))]), labels=self.LABELS, parser=QuPathAnnotationParser
        )
        for wsa in (self.annotation_file(), None):
            dataset = self.slide_dataset(wsa, segmentation=True)
            dataset.open_wsi()
            dataset.wsi.annotation = other
            for name, duplicate in {**COPIES, "copy": copy.copy}.items():
                with self.subTest(name, wsa=wsa is not None):
                    self.assertEqual(np.unique(duplicate(dataset)[0]["target"]["mask_array"]).tolist(), [7])


if __name__ == "__main__":
    unittest.main()

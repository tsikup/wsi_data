"""tools/compare_versions.py: its rules on small inputs, and whole runs on synthetic slides."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import cv2
import he_preprocessing
import numpy as np
import tifffile
from shapely import geometry

from parity.references import main_checkout

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "tools" / "compare_versions.py"
NEW_CODE = REPOSITORY / "src"
LEGACY = main_checkout() / ".legacy"
OLD_PYTHON = Path.home() / "miniforge3/envs/wsi-legacy/bin/python"

spec = importlib.util.spec_from_file_location("compare_versions", SCRIPT)
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)

FILTERS = {
    "green": True, "grays": False, "redPen": True, "greenPen": True, "bluePen": True,
    "remove_microtome_artifacts": False, "stain_norm": False, "stain_norm_mask": False,
    "stain_norm_luminosity": True, "stain_norm_method": "macenko", "remove_small_objects": False,
    "apply_mask": False, "mask_background": 230, "constant_pad_value": 230, "tileSize": None,
}
SETTINGS = {
    "labels": {"SecretTissue": 1, "SecretTumor": 2},
    "spacings": {"target": 0.5, "context": 1.0},  # read from 0.25 and resized; read as it is
    "tile_size": 64,
    "ratio": 2,
    "intersection_percentage": 0.5,
    "slide_extension": ".svs",
    "tiles_per_slide": 20,
}
CHECKED = {
    "filters": {
        "tissue_percentage": {"target": 0.1, "context": 0.2},
        "blurriness_threshold": {"target": 700, "context": 700},  # rejects most images, but not all
        "bluriness_mode": "normalized",
        "filters2apply": FILTERS,
    },
    "hdf5": {"merge_labels": {"1": 2, "2": 3}, "base_label": 1},
}


def box(x1, y1, x2, y2) -> list:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]


class TestFileRule(unittest.TestCase):
    def check(self, old, new, **expected) -> None:
        self.assertEqual(+rules.compare_files(old, new, "mask", ".ndpi"), Counter(expected))

    def test_same_files_in_any_order(self) -> None:
        self.check(["a/1.ndpi", "a/2.ndpi"], ["a/2.ndpi", "a/1.ndpi"], equal=2)

    def test_s22_only_for_the_name_of_the_folder(self) -> None:
        s22 = {"expected S22": 1}
        self.check([], ["masks/1.ndpi"], **s22)
        self.check([], ["masks/1_mask.ndpi"], unexpected=1)
        self.check([], ["a/1.ndpi"], unexpected=1)
        self.check(["x.ndpi/1.svs"], [], **s22)
        self.check(["x.ndpi/1.ndpi"], [], unexpected=1)
        self.check(["a/1.ndpi"], ["a/1.ndpi", "a/1.ndpi"], equal=1, unexpected=1)
        self.check([], ["masks/1.svs"], unexpected=1)  # wrong for both reasons
        self.check(["x.ndpi/1_mask.svs"], [], unexpected=1)
        self.check([], ["x.ndpi/1.svs"], unexpected=1)

    def test_pairs_have_the_same_name(self) -> None:
        self.assertEqual(rules.pair(["s/1.svs", "s/2.svs"], ["a/2.geojson", "a/3.geojson"]), [("s/2.svs", "a/2.geojson")])


class TestAnnotationAndTileRules(unittest.TestCase):
    TILES = [(10, 10, 1), (10, 10, 1), (20, 10, 1), (10, 10, 2)]

    def tiles(self, new, closed=(), **expected) -> None:
        self.assertEqual(+rules.compare_tiles(self.TILES, new, closed), Counter(expected))

    def test_order_does_not_matter(self) -> None:
        self.tiles(self.TILES[::-1], equal=4)

    def test_moved_wrong_label_missing_and_doubled(self) -> None:
        self.tiles([(11, 10, 1), *self.TILES[1:]], equal=3, unexpected=2)
        self.tiles([(10, 10, 2), *self.TILES[1:]], equal=3, unexpected=2)
        self.tiles(self.TILES[1:], equal=3, unexpected=1)
        self.tiles([*self.TILES, self.TILES[2]], equal=4, unexpected=1)

    def test_s41_only_for_tiles_of_closed_outlines(self) -> None:
        closed = [(50, 50, 1), (10, 10, 2)]  # the second one is also a tile of another annotation
        s41 = {"expected S41": 2}
        self.tiles([*self.TILES, *closed], closed, equal=4, **s41)
        self.tiles([*self.TILES, *closed, (90, 50, 1)], closed, equal=4, unexpected=1, **s41)
        self.tiles([*self.TILES, *closed, closed[0]], closed, equal=4, unexpected=1, **s41)
        self.tiles([*self.TILES, closed[0]], closed, equal=4, unexpected=1, **{"expected S41": 1})
        self.tiles([*self.TILES, (50, 50, 2), closed[1]], closed, equal=4, unexpected=2, **{"expected S41": 1})

    def test_annotations_per_label(self) -> None:
        self.assertEqual(rules.compare_annotations({1: 2, 2: 1}, {2: 1, 1: 2}, {}), Counter(equal=2))
        self.assertEqual(rules.compare_annotations({1: 2}, {1: 3}, {}), Counter(unexpected=1))
        self.assertEqual(rules.compare_annotations({1: 2}, {2: 2}, {}), Counter(unexpected=2))
        self.assertEqual(rules.compare_annotations({1: 2}, {1: 3}, {1: 1}), Counter({"expected S41": 1}))
        self.assertEqual(rules.compare_annotations({1: 2}, {1: 4}, {1: 1}), Counter(unexpected=1))
        self.assertEqual(rules.compare_annotations({1: 2}, {1: 2}, {1: 1}), Counter(unexpected=1))

    def test_tiles_of_an_outline(self) -> None:
        settings = {"tile_size": 10, "ratio": 2, "overlap": 0.5, "intersection_percentage": 0.5}
        area = geometry.box(100, 100, 131, 120)
        # 20x20 at level 0, every 10. The one that starts at 120 is covered by 11/20.
        points = (110, 110), (110, 120), (120, 110), (120, 120), (130, 110)
        self.assertEqual(rules.tiles_of(3, area, settings), [(*point, 3) for point in points])

    def test_unclosed_outlines_of_a_file(self) -> None:
        def feature(kind, points, name="One"):
            return {"geometry": {"type": kind, "coordinates": points}, "properties": {"classification": {"name": name}}}

        bow = [[0, 0], [100, 100], [100, 0], [0, 100]]
        twice = [*box(0, 0, 100, 100), *box(20, 20, 80, 80)[:4]]
        speck = [[0, 0], [100, 0], [100, 100], [0, 100], [0, -0.5], [0.5, -0.5]]
        features = [
            feature("Polygon", [box(0, 0, 100, 100), box(20, 20, 50, 50)]),
            feature("LineString", box(0, 0, 100, 100)[:4], "two"),
            feature("LineString", bow),
            feature("LineString", twice),
            feature("LineString", speck),
            feature("LineString", [[0, 0], [5, 5], [0, 0]]),
            feature("Polygon", [box(0, 0, 9, 9)], "other"),
            {**feature("Polygon", [box(0, 0, 9, 9)]), "properties": {}},
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder, "a.geojson")
            path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
            features = rules.features_of(path, {"one": 1, "two": 2})
        self.assertEqual([name for name, *_ in features], ["one", "two", *["one"] * 4, None, None])
        self.assertEqual([short for _, _, short, _ in features], [False] * 5 + [True, False, False])
        found = rules.outlines_of(features, {"one": 1, "two": 2})
        self.assertEqual(
            [(label, round(area.area), unclosed) for label, area, unclosed in found],
            [(1, 9100, False), (2, 10000, True), (1, 2500, True), (1, 2500, True), (1, 10000, True), (1, 10000, True)],
        )


class TestReadingAndPixelRules(unittest.TestCase):
    def test_right_place_size_and_level(self) -> None:
        levels = [1.0, 4.0, 16.0], [0.25, 1.0, 4.0]
        for spacing, right in (
            (0.25, [968, 968, 64, 64, 0]),
            (0.5, [936, 936, 128, 128, 0]),  # resized
            (0.8, [872, 872, 64, 64, 1]),  # 25% away
            (1.0, [872, 872, 64, 64, 1]),
            (2.0, [744, 744, 128, 128, 1]),
            (0.1, [988, 988, 25, 25, 0]),  # finer than the slide
        ):
            self.assertEqual(rules.right_read(1000, 1000, spacing, *levels, 64), right, spacing)

    def test_reading_must_be_equal(self) -> None:
        read = [10.0, 10.0, 64.0, 64.0, 1, "digest"]
        self.assertEqual(rules.compare_equal(read, list(read)), Counter(equal=1))
        for index, value in ((0, 11.0), (2, 128.0), (4, 0), (5, "other")):  # moved, wrong size, swapped level, pixels
            changed = [*read]
            changed[index] = value
            self.assertEqual(rules.compare_equal(read, changed), Counter(unexpected=1))

    def test_level_ratio(self) -> None:
        for ratio, verdict in ((4.0, "equal"), (4.0004, "equal"), (3.9999, "unclear"), (4.02, "unclear")):
            self.assertEqual(rules.compare_level_ratio(ratio, 512), Counter([verdict]), ratio)
        self.assertEqual(rules.compare_level_ratio(3.9999, 8), Counter(unclear=1))

    def test_pixels(self) -> None:
        old = np.full((4, 4, 3), 100, np.uint8)
        for change, resized, verdict in (
            (0, False, "equal"), (1, False, "unexpected"),
            (rules.RESIZE_LIMIT, True, "equal"), (rules.RESIZE_LIMIT + 1, True, "unexpected"),
        ):
            for sign in (1, -1):
                new = old.copy()
                new[1, 2, 0] = 100 + sign * change
                self.assertEqual(rules.compare_pixels(old, new, resized), Counter([verdict]), (change, resized))
        self.assertEqual(rules.compare_pixels(old, old[:3], True), Counter(unexpected=1))


class TestMaskRule(unittest.TestCase):
    """A tile of 50x50 pixels that starts at (1000, 2000), with 4 level-0 pixels for each mask pixel."""

    @staticmethod
    def area(outline, *holes) -> geometry.Polygon:
        def place(ring):
            return np.array(box(*ring)) * 4 + (1000, 2000)
        return geometry.Polygon(place(outline), [place(hole) for hole in holes])

    def draw(self, *outlines) -> tuple:
        return rules.draw_mask(outlines, 1000, 2000, 4, 50)

    def test_labels_and_holes(self) -> None:
        # In the hole of label 5, label 2 stays visible on the left, and nothing is there on the right.
        outlines = [(5, self.area((5, 5, 45, 45), (15, 15, 35, 35))), (2, self.area((0, 0, 25, 50)))]
        expected = np.zeros((50, 50), np.uint8)
        expected[:, :25] = 2
        expected[5:45, 5:45] = 5
        expected[15:35, 15:35] = 0
        expected[15:35, 15:25] = 2
        for order in (outlines, outlines[::-1]):
            labels, ignored = self.draw(*order)
            np.testing.assert_array_equal(np.maximum(labels, 0)[~ignored], expected[~ignored])
            np.testing.assert_array_equal(labels[~ignored] >= 0, expected[~ignored] > 0)
            self.assertFalse(ignored[25, 9:12].any() or ignored[25, 20:22].any() or ignored[25, 28:32].any())
            self.assertFalse(ignored[8:12, 25].any())  # the end of label 2 does not matter under label 5
            self.assertTrue(ignored[25, 24:26].all() and ignored[25, 14:16].all() and ignored[0].all())

    def test_wrong_masks(self) -> None:
        labels, ignored = self.draw((2, self.area((10, 10, 40, 40))))
        right = np.maximum(labels, 0).astype(np.uint8)
        wrong = np.roll(right, 6, axis=1)
        border = right.copy()
        border[9, 10:40] = 2
        cases = (
            (right, right, "equal"), (border, border, "equal"), (None, right, "equal"),
            (wrong, right, "expected S14+S37"), (right[:0], right, "expected S14+S37"),
            (right, wrong, "unexpected"), (wrong, wrong, "unexpected"), (None, wrong, "unexpected"),
            (right, right // 2, "unexpected"), (right, right.astype(np.int32), "unexpected"), (right, right[:40], "unexpected"),
        )
        for number, (old, new, verdict) in enumerate(cases):
            self.assertEqual(rules.compare_masks(right, ignored, old, new), Counter([verdict]), number)

    def test_a_mask_without_any_checked_pixel_is_not_equal(self) -> None:
        mask, ignored = np.zeros((4, 4), np.uint8), np.ones((4, 4), bool)
        self.assertEqual(rules.compare_masks(mask, ignored, mask, mask.astype(int)), Counter(unexpected=1))
        self.assertEqual(rules.compare_masks(mask, ignored, mask, mask), Counter())
        self.assertEqual(rules.compare_masks(mask, ignored, mask, mask[:2]), Counter(unexpected=1))


class TestFilterRule(unittest.TestCase):
    def test_s10c_only_if_the_repeated_check_agrees(self) -> None:
        for old, new, as_old, as_new, verdict in (
            ("a", "a", "b", "c", "equal"),
            ("rejected", "a", "a", "a", "unexpected"),
            ("rejected", "a", "rejected", "a", "expected S10c"),
            ("a", "rejected", "a", "a", "unexpected"),  # the new version rejects a good tile
            ("a", "rejected", "a", "b", "unexpected"),
            ("a", "b", "c", "b", "unexpected"),
            ("rejected", "error KeyError", "rejected", "error KeyError", "unexpected"),
            ("error KeyError", "a", "error KeyError", "a", "unexpected"),
            ("error KeyError", "error KeyError", "a", "a", "unclear"),
        ):
            self.assertEqual(rules.compare_filters(old, new, as_old, as_new), Counter([verdict]), (old, new, as_old, as_new))


class TestHdf5Rules(unittest.TestCase):
    def test_known_changes_and_similar_errors(self) -> None:
        for old, new, right, step, verdict in (
            ("a", "a", "a", None, "equal"), ("a", "a", "a", "S12", "equal"),
            ("b", "a", "a", "S12", "expected S12"), ("b", "a", "a", None, "unexpected"),
            ("b", "a", "a", "", "unexpected"), ("a", "b", "a", "S12", "unexpected"), ("b", "b", "a", "S12", "unexpected"),
        ):
            self.assertEqual(rules.compare_item(old, new, right, step), Counter([verdict]))

    def test_right_items(self) -> None:
        image, mask = np.arange(48, dtype=np.uint8).reshape(4, 4, 3), np.array([[0, 1], [2, 3]], np.uint8)
        images, masks = {"target": image, "context": image}, {"target": mask, "context": mask}

        def jobs(**hdf5) -> list:
            return rules.hdf5_jobs({"hdf5": hdf5, "spacings": {"target": 1, "context": 2}})

        for pairs, merged, step in (
            ({"1": 2, "2": 3}, [0, 2, 3, 3], "S32"), ({"1": 2, "2": 1}, [0, 2, 1, 3], "S32"),
            ({"3": 1, "2": 1}, [0, 1, 1, 1], ""), ({}, [0, 1, 2, 3], ""),
        ):
            found, _, _, item = jobs(merge_labels=pairs)[-1]
            tensors, labels = item(images, masks, 1)
            self.assertEqual((found, labels["context"].ravel().tolist()), (step, merged))
            self.assertEqual((tensors["target"].shape, labels["target"].shape), ((3, 4, 4), (2, 2, 1)))
        self.assertEqual(jobs(channels_last=True)[-1][0], "S12")
        self.assertEqual(jobs(channels_last=True)[-1][3](images, masks, 1)[0]["target"].shape, (4, 4, 3))

    def test_length(self) -> None:
        for old, new, verdict in ((5, 5, "equal"), (None, 5, "equal"), (5, 0, "unexpected"), (4, 5, "unexpected")):
            self.assertEqual(rules.compare_length(old, new, 5), Counter([verdict]))

    def test_a_length_that_gives_an_error_is_not_a_refused_dataset(self) -> None:
        class Broken:
            def __len__(self):
                return -1

            def __getitem__(self, index):
                raise ValueError

        length, items = rules.Version._items(Broken, 2)
        self.assertEqual(items, [rules.failed("ValueError")] * 2)
        self.assertEqual(rules.compare_length(None, length, 2), Counter(unexpected=1))

    def test_s19_order(self) -> None:
        self.assertEqual(rules.compare_order(["1", "2"], ["1", "2"]), Counter(equal=1))
        self.assertEqual(rules.compare_order(["2", "1"], ["1", "2"]), Counter({"expected S19": 1}))
        self.assertEqual(rules.compare_order(["1", "2"], ["2", "1"]), Counter(unexpected=1))
        self.assertEqual(rules.compare_order(["1", "2"], ["1"]), Counter(unexpected=1))


class TestChoice(unittest.TestCase):
    TILES = rules.with_repeats([(x, 0, 1) for x in range(500)] + [(0, 0, 2), (1, 0, 2)] * 2)

    def choose(self, tiles, limit, seed, only_new=()) -> list:
        return rules.choose_tiles(tiles, set(tiles) - set(only_new), limit, seed)

    def test_all_labels_and_a_fixed_choice(self) -> None:
        chosen = self.choose(self.TILES, 200, 7)
        self.assertEqual((len(chosen), len(set(chosen))), (200, 200))
        self.assertEqual({tile for tile in chosen if tile[2] == 2}, {(0, 0, 2, 0), (0, 0, 2, 1), (1, 0, 2, 0), (1, 0, 2, 1)})
        self.assertEqual(self.choose(self.TILES[::-1], 200, 7), chosen)
        self.assertNotEqual(self.choose(self.TILES, 200, 8), chosen)
        self.assertEqual(len(self.choose(self.TILES, 1000, 7)), 504)

    def test_tiles_of_closed_outlines_do_not_replace_the_others(self) -> None:
        only_new = self.TILES[1:500]
        self.assertIn(self.TILES[0], self.choose(self.TILES, 3, 7, only_new))
        self.assertEqual(len(set(self.choose(self.TILES, 200, 7, only_new)) & set(only_new)), 195)


class TestMessages(unittest.TestCase):
    def main(self, arguments, **environment) -> tuple[int, str]:
        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["compare_versions.py", *arguments]), mock.patch.object(signal, "signal"),
            mock.patch.dict(os.environ, environment), mock.patch.object(tempfile, "tempdir", None),
            contextlib.redirect_stdout(output), contextlib.redirect_stderr(output),
        ):
            return rules.main(), output.getvalue()

    def test_what_cannot_be_compared_is_refused(self) -> None:
        def filters(**changes) -> dict:
            return {"filters": {**CHECKED["filters"], **changes}}

        with TemporaryDirectory(prefix="private_") as folder:
            settings = Path(folder, "settings.json")
            known = ["--old-python", folder, "--old-code", folder, "--old-he-code", folder, "--settings", str(settings)]
            data = ["--slides", folder, "--annotations", folder]
            for word, text, arguments in (
                ("JSON", "{", data),
                ("type", "[1]", data),
                ("type", {"labels": ["Private"]}, data),
                ("unknown", {"Private": 1}, data),
                ("needs", {"spacings": {"Private": 1}}, data),
                ("capitals", {"labels": {"Private": 1, "private": 2}}, data),
                ("at least 21", {"tile_size": 20}, data),
                *(("number of labels", {"tiles_per_slide": tiles}, data) for tiles in (0, 1, -5, 201, 20.0, "20", True)),
                ('unknown settings in "filters"', filters(private=1), data),
                ('unknown settings in "filters"', filters(filters2apply={"private": True}), data),
                *(("limit", filters(tissue_percentage=limit), data) for limit in (
                    {}, {"private": 0.5}, {"target": 0.5}, {"target": 0.5, "context": None}, {"target": 0.5, "context": "1"},
                    {"target": 0.5, "context": 0.5, "private": 0.5},
                )),
                ("type", filters(tissue_percentage=0.5), data),
                ("whole number", {"spacings": {"target": 0.5}, "filters": {"blurriness_threshold": {"target": 50.0}}}, data),
                *(("no filter", {"filters": found}, data) for found in (
                    {}, {"bluriness_mode": "normalized", "constant_pad_value": 230}, {"tissue_percentage": None},
                    {"filters2apply": {**dict.fromkeys(FILTERS, False), "stain_norm_method": "macenko",
                                       "stain_norm_luminosity": True, "constant_pad_value": 230}},
                )),
                *(('"labels"', {"labels": {"Private": number}}, data) for number in ("Private", 1.5, True, None, -1, 256)),
                *(('"spacings"', {"spacings": {"target": number}}, data) for number in ("Private", True, None, 0, [1])),
                *(("must be off", filters(filters2apply={name: True}), data)
                  for name in ("grays", "remove_microtome_artifacts", "stain_norm", "tileSize")),
                ('unknown settings in "hdf5"', {"hdf5": {"private": 1}}, data),
                ("does not start", {}, data),
                ("not found", {}, ["--slides", "private", "--annotations", "private"]),
                ("arguments", {}, ["--private"]),
                ("arguments", {}, [*data, "--limit", "0"]),
            ):
                settings.write_text(text if isinstance(text, str) else json.dumps({**SETTINGS, **text}))
                with self.subTest(text=text, arguments=arguments):
                    code, output = self.main([*known, *arguments])
                    self.assertEqual(code, 2)
                    self.assertTrue(output.startswith("stopped: "), output)
                    self.assertIn(word, output)
                    self.assertNotIn("rivate", output)

    def test_the_private_folder(self) -> None:
        arguments = [text for name in ("old-python", "old-code", "old-he-code", "slides", "annotations", "settings")
                     for text in (f"--{name}", "x")]
        with TemporaryDirectory(prefix="private_") as folder, mock.patch.object(rules, "compare", return_value=0):
            code, output = self.main(arguments, TMPDIR=str(Path(folder, "missing")))
            self.assertEqual((code, output), (2, "stopped: The folder in TMPDIR cannot be used.\n"))
            self.assertEqual(self.main(arguments, TMPDIR=folder), (0, ""))
            with mock.patch.object(shutil, "rmtree"):
                code, output = self.main(arguments, TMPDIR=folder)
            (left,) = Path(folder).iterdir()
            self.assertEqual((code, output), (2, f"stopped: The private folder could not be deleted: delete {left.name} yourself.\n"))


def write_slide(path, seed, small=(400, 300)) -> None:
    """A slide of 1600x1200 at spacing 0.25 and a level that is 4 times smaller, with a block without green."""
    random = np.random.default_rng(seed)
    image = cv2.resize(random.integers(60, 256, (30, 40, 3), np.uint8), (1600, 1200), interpolation=cv2.INTER_CUBIC)
    image = np.clip(image + random.integers(-20, 20, image.shape), 0, 255).astype(np.uint8)
    image[300:420, 300:420, 1] = 0
    with tifffile.TiffWriter(path) as file:
        for level, extra in ((image, "\n|MPP = 0.25"), (cv2.resize(image, small, interpolation=cv2.INTER_AREA), "")):
            file.write(level, tile=(256, 256), photometric="rgb", metadata=None, description=f"Aperio{extra}")


SHAPES = [
    ("SecretTissue", "Polygon", [[[200, 200], [1100, 220], [1150, 900], [240, 980], [200, 200]], box(500, 500, 800, 800)]),
    ("SecretTumor", "Polygon", [box(600, 600, 900, 900)]),
    ("SecretTumor", "MultiPolygon", [[box(300, 300, 560, 450)], [box(1200, 300, 1500, 700)]]),
]


def write_annotations(path, shapes=SHAPES) -> None:
    path.write_text(json.dumps([
        {"type": "Feature", "geometry": {"type": kind, "coordinates": points}, "properties": {"classification": {"name": name}}}
        for name, kind, points in shapes
    ]))


class WholeRun(unittest.TestCase):
    """Runs of the script. They are all started at once in setUpClass."""

    OLD = ()

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = TemporaryDirectory(prefix="private_")
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        cls.runs = {}

    @classmethod
    def data(cls, name, slides="slides", annotations="annotations") -> tuple[Path, Path]:
        folders = cls.root / name / slides, cls.root / name / annotations
        for folder in folders:
            folder.mkdir(parents=True)
        return folders

    @classmethod
    def start(cls, name, folders, *options, old=None, new_code=None, **settings) -> None:
        folder = cls.root / "runs" / name
        temporary = folder / "tmp"
        temporary.mkdir(parents=True)
        (folder / "settings.json").write_text(json.dumps({**SETTINGS, **settings}))
        cls.runs[name] = process = subprocess.Popen(
            [sys.executable, "-B", str(SCRIPT), *(old or cls.OLD), *options, "--new-code", str(new_code or NEW_CODE),
             "--slides", str(folders[0]), "--annotations", str(folders[1]), "--settings", str(folder / "settings.json")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "TMPDIR": str(temporary)},
            # A background job of a shell script ignores these two, and so would every process that it starts.
            preexec_fn=lambda: [signal.signal(name, signal.SIG_DFL) for name in (signal.SIGINT, signal.SIGQUIT)],
        )
        cls.addClassCleanup(cls.stop, process)

    @staticmethod
    def stop(process) -> None:
        if process.poll() is None:
            process.terminate()
        if not process.stdout.closed:
            process.communicate()

    def finish(self, name, code) -> tuple[str, dict]:
        """Wait for a run and check what every run must do. Returns the output and the row of each check."""
        output, _ = self.runs[name].communicate()
        self.assertEqual(self.runs[name].returncode, code, output)
        self.assertEqual(list((self.root / "runs" / name / "tmp").iterdir()), [], "temporary folder not removed")
        for private in ("secret", "patient", "private", "smith", "/", "Traceback"):
            self.assertNotIn(private.lower(), output.lower())
        return output, {
            line[:12].strip(): tuple(map(int, line[12:].split())) for line in output.splitlines()
            if line[:12].strip() in rules.CHECKS and not line.endswith("settings")
        }

    def assert_only(self, table, **bad) -> None:
        """bad: number of unexpected and unclear for each check that has some; None for any number."""
        for check, (_, _, *found) in table.items():
            wanted = bad.get(check.replace(" ", "_"), (0, 0))
            for number, right in zip(found, wanted, strict=True):
                self.assertTrue(number > 0 if right is None else number == right, (check, found, wanted))


class TestSameVersion(WholeRun):
    """The package against a copy with one more comment and against copies with an error; needs no old environment."""

    ERRORS = {  # file, text, its replacement, checks with unexpected differences
        "moved": ("wholeslidedata/callbacks.py", "for x in range(x1, x2", "for x in range(x1 + 1, x2", {"tiles"}),
        "label": ("wholeslidedata/callbacks.py", "label=annotation.label.todict()",
                  "label={'name': 'secrettumor', 'value': 2}", {"tiles"}),
        "missing": ("wholeslidedata/callbacks.py", "return new_annotations", "return new_annotations[:-1]", {"tiles"}),
        "doubled": ("wholeslidedata/callbacks.py", "new_annotations = []",
                    "new_annotations = []\n        annotations = [*annotations, annotations[-1]]", {"tiles"}),
        "level": ("wholeslidedata/wholeslideimage.py", "return max(level, 0), rescale",
                  "return (level if rescale else 0), rescale", {"position", "reading", "pixels", "masks"}),
        "wrong labels": ("wholeslidedata/callbacks.py", "return super().sample(wsa, point, size, ratio)",
                         "return np.roll(super().sample(wsa, point, size, ratio), 5, axis=1)", {"masks"}),
        "swapped": ("wholeslidedata/samplers.py", "        return x_samples, y_samples",
                    "        return [dict(zip(reversed(list(samples)), samples.values())) for samples in (x_samples, y_samples)]",
                    {"pixels", "masks"}),
        "wrong pairs": ("wholeslidedata/utils.py", "associate_files(image_files, annotation_files, exact_match=True)",
                  "associate_files(image_files, annotation_files[::-1], associator=lambda file: '1')", {"pairs"}),
        "item names": ("datasets/h5_datasets.py", '"slide_name": Path(h5_path).name', '"slide_name": "secret"', {"hdf5"}),
        "blur limit": ("datasets/wsi_datasets.py", "self.blurriness_threshold[key]", "self.blurriness_threshold[key] * 0",
                       {"filters"}),
        "tissue limit": ("datasets/wsi_datasets.py", "tissue_percentage=self.tissue_percentage[key]",
                         "tissue_percentage=None and self.tissue_percentage[key]", {"filters"}),
        "length": ("datasets/h5_datasets.py", "    def __len__(self):\n", "    def __len__(self):\n        return 0\n\n"
                   "    def right_length(self):\n", {"hdf5"}),
        "crash": ("wholeslidedata/utils.py", "    _check_slide_type(file_type)\n\n",
                  "    if '01.' in str(next(Path(slides_dir).iterdir())):\n        import os; os.abort()\n\n", None),
    }

    @classmethod
    def copy(cls, name, file, text, replacement) -> Path:
        copy = cls.root / "copies" / name
        shutil.copytree(NEW_CODE / "wsi_data", copy / "wsi_data", ignore=shutil.ignore_patterns("__pycache__"))
        path = copy / "wsi_data" / file
        source = path.read_text()
        assert text in source, name
        path.write_text(source.replace(text, replacement))
        return copy

    @classmethod
    def old(cls, code) -> tuple:
        return ("--old-python", sys.executable, "--old-code", str(code),
                "--old-he-code", str(Path(he_preprocessing.__file__).parents[1]))

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.OLD = cls.old(cls.copy("comment", "wholeslidedata/tile.py", "import warnings", "import warnings  # comment"))
        thin = ("SecretTumor", "Polygon", [box(700, 700, 704, 1100)])
        data = {
            "one": {"smith": SHAPES}, "two": {"patient1": SHAPES, "patient2": SHAPES}, "bad": {"patient2": SHAPES},
            "none": {"smith": []}, "one empty": {"patient1": [], "patient2": SHAPES}, "ratio": {},
            "thin": {"smith": [("SecretTissue", "Polygon", [box(200, 200, 1200, 1100)]), thin]},
            "repeated": {"smith": [("SecretTumor", "Polygon", [box(200, 200, 456, 328)])] * 2},
        }
        folders = {name: cls.data(name) for name in data}
        for name, files in data.items():
            for file, shapes in files.items():
                write_slide(folders[name][0] / f"{file}.svs", int(file[-1] == "2"))
                write_annotations(folders[name][1] / f"{file}.geojson", shapes)
        (folders["bad"][0] / "patient1.svs").write_text("not a slide")
        write_annotations(folders["bad"][1] / "patient1.geojson")
        write_slide(folders["ratio"][0] / "smith.svs", 1, small=(401, 301))  # 3.99
        write_annotations(folders["ratio"][1] / "smith.geojson")
        cls.two = folders["two"]

        cls.start("same", folders["one"], **CHECKED)
        loose, strict = ({**CHECKED["filters"], "blurriness_threshold": {"target": 50, "context": limit}}
                         for limit in (60, 10**6))
        cls.start("nothing rejected", folders["one"], hdf5=CHECKED["hdf5"], filters=loose)
        cls.start("all rejected", folders["one"], hdf5=CHECKED["hdf5"], filters=strict)
        cls.start("all rejected, only limits", folders["one"], hdf5=CHECKED["hdf5"], filters={
            key: value for key, value in strict.items() if key != "filters2apply"})
        cls.start("no limits", folders["one"], hdf5=CHECKED["hdf5"], filters={"filters2apply": FILTERS})
        cls.start("limit", folders["two"], "--limit", "1", **CHECKED)
        for name in ("bad", "none", "one empty", "ratio", "thin"):
            cls.start(name, folders[name])
        cls.start("repeated", folders["repeated"], labels={"SecretTumor": 2})
        cls.start("label name", folders["one"], labels={**SETTINGS["labels"], "SecretTumour": 3})
        cls.start("same code", folders["one"], old=cls.old(NEW_CODE))
        for name, (*change, checks) in cls.ERRORS.items():
            both = name in ("crash", "wrong pairs")
            more = CHECKED if checks == {"hdf5"} else {"filters": loose} if checks == {"filters"} else {}
            cls.start(name, folders["two" if both else "one"], new_code=cls.copy(name, *change), tiles_per_slide=5, **more)
        change = "wholeslidedata/wholeslideimage.py", "patch = self.get_patch(\n            x, y"
        old, new = (
            cls.copy(f"both {end}", *change, f"patch = self.get_patch(  # {end}\n            x + 8, y") for end in ("old", "new")
        )
        cls.start("both moved", folders["one"], old=cls.old(old), new_code=new)

    def test_no_difference(self) -> None:
        output, table = self.finish("same", 0)
        self.assertRegex(output, r"^code: old \w{12} with he_preprocessing (\w{12}), new \w{12} with he_preprocessing \1\n")
        self.assertIn("1 slides, 1 annotation files, 1 pairs, 0 slides and 0 annotation files without a partner", output)
        self.assertIn("expected differences: none\nresult: no unexpected or unclear differences\n", output)
        self.assertRegex(output, r"filters: images rejected for each spacing: \d+ of 20, \d+ of 20\n")
        self.assertRegex(output, r"label 2 \(name 2 in the settings\): \d+\.\d% of its mask pixels not checked")
        self.assert_only(table)
        self.assertEqual(set(table), set(rules.CHECKS))
        self.assertTrue(all(equal > 0 for equal, *_ in table.values()), table)

    def test_filters_without_effect_are_not_complete(self) -> None:
        for name, numbers, missing in (
            ("nothing rejected", "0 of 20, 0 of 20", "no image rejected by the limits"),
            ("all rejected", "0 of 20, 20 of 20", "all images of a spacing rejected"),
            ("all rejected, only limits", "0 of 20, 20 of 20", "all images of a spacing rejected"),
        ):
            with self.subTest(name):
                output, table = self.finish(name, 3)
                self.assertIn(f"filters: images rejected for each spacing: {numbers}\n", output)
                self.assertIn(f"NOT COMPLETE: {missing}\n", output)
                self.assert_only(table)
        self.assert_only(self.finish("no limits", 0)[1])

    def test_errors_in_the_new_version(self) -> None:
        for name, (*_, checks) in self.ERRORS.items():
            if checks:
                with self.subTest(name):
                    _, table = self.finish(name, 1)
                    self.assertEqual({check for check, row in table.items() if row[2]}, checks)
                    if name == "item names":
                        self.assertEqual(table["hdf5"][2], 2)  # with labels and without

    def test_the_same_error_in_both_versions(self) -> None:
        _, table = self.finish("both moved", 1)
        self.assert_only(table, position=(None, 0))

    def test_a_failing_slide_fails_the_run_and_the_next_one_continues(self) -> None:
        for name, text in (("bad", "slide 01: failed (old "), ("crash", "slide 01: failed (new crash)")):
            with self.subTest(name):
                output, table = self.finish(name, 1)
                self.assertIn(text, output)
                self.assertRegex(output, r"slide 02: \d+ tiles, \d+ read\n")
                self.assert_only(table, slides=(0, 1))

    def test_a_level_ratio_that_is_rounded_down_is_unclear(self) -> None:
        _, table = self.finish("ratio", 1)
        self.assertEqual(table["level ratio"], (1, 0, 0, 1))

    def test_nothing_compared_is_unclear(self) -> None:
        output, table = self.finish("none", 1)
        self.assertIn("slide 01: 0 tiles, 0 read", output)
        self.assert_only(table, coverage=(0, 2), **dict.fromkeys(
            ("annotations", "level_ratio", "tiles", "position", "reading", "pixels", "masks"), (0, 1)
        ))
        output, table = self.finish("label name", 1)
        self.assertIn("label 3 (name 3 in the settings): not in any annotation file", output)
        self.assert_only(table, coverage=(0, 1))
        output, table = self.finish("thin", 1)
        self.assertIn("label 2 (name 2 in the settings): 100.0% of its mask pixels not checked", output)
        self.assert_only(table, coverage=(0, 1))

    def test_one_slide_without_tiles_and_checks_that_are_off(self) -> None:
        output, table = self.finish("one empty", 3)
        self.assertIn("slide 01: 0 tiles, 0 read", output)
        self.assert_only(table)
        self.assertRegex(output, r"\nfilters +not checked, it is off in the settings\nhdf5 +not checked")
        self.assertIn("NOT COMPLETE: filters not checked, hdf5 not checked\n", output)

    def test_limit(self) -> None:
        output, table = self.finish("limit", 3)
        self.assertEqual(table["slides"][0], 1)
        self.assertIn("NOT COMPLETE: not all slides\n", output)

    def test_repeated_tiles_are_all_read(self) -> None:
        output, table = self.finish("repeated", 3)
        self.assertIn("slide 01: 4 tiles, 4 read", output)
        self.assertEqual(table["reading"][0], 8)

    def test_the_same_code(self) -> None:
        output, _ = self.finish("same code", 2)
        self.assertEqual(output, "stopped: The wsi_data code of both versions is the same.\n")

    def test_signals_remove_the_private_folder(self) -> None:
        names = ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT")

        def interrupt(name) -> int:
            self.start(name, self.two, **CHECKED)
            process, folder = self.runs[name], self.root / "runs" / name / "tmp"
            while process.poll() is None and not list(folder.glob("compare_*/slide/new/*.npy")):
                time.sleep(0.01)
            (private,) = folder.iterdir()
            mode = private.stat().st_mode & 0o777
            while process.poll() is None:  # again and again, also while it deletes the folder
                process.send_signal(getattr(signal, name))
                time.sleep(0.001)
            return mode

        with ThreadPoolExecutor(len(names)) as threads:
            modes = list(threads.map(interrupt, names))
        for name, mode in zip(names, modes):
            with self.subTest(name):
                self.assertEqual(mode, 0o700)
                output, _ = self.finish(name, 2)
                self.assertTrue(output.endswith("stopped\n"), output)


@unittest.skipUnless(OLD_PYTHON.exists() and LEGACY.is_dir(), "The old environment or its code is not on this computer")
class TestOldVersion(WholeRun):
    OLD = (
        "--old-python", str(OLD_PYTHON), "--old-code", str(LEGACY / "src"), "--old-he-code", str(LEGACY / "he-src"),
    )
    CLOSES_OUTLINES = (NEW_CODE / "wsi_data/wholeslidedata/parser.py").exists()  # S41

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        circle = [[250 + 150 * np.cos(turn / 5), 1010 + 150 * np.sin(turn / 5)] for turn in range(60)]  # about twice
        unclosed = [("SecretTissue", "LineString", points) for points in (
            box(1160, 750, 1500, 1150)[:4],
            [[450, 1000], [850, 1190], [850, 1000], [450, 1190]],
            circle,
            [[900, 960], [1140, 960], [1140, 1190], [900, 1190], [900, 959.5], [900.5, 959.5]],  # with a speck
        )]
        short = [("SecretTissue", "LineString", [[5, 5], [90, 90], [5, 5]])] * 2
        data = {
            "known": {"patient1": SHAPES, "patient2": SHAPES}, "last": {"smith": SHAPES},
            "unclosed": {"smith": [*SHAPES, *unclosed, *short]}, "only unclosed": {"smith": unclosed},
        }
        folders = {name: cls.data(name) for name in data if name != "known"}
        folders["known"] = cls.data("known", slides="secret_masks", annotations="tif")
        for name, files in data.items():
            for file, shapes in files.items():
                write_slide(folders[name][0] / f"{file}.svs", int(file[-1] == "2"))
                write_annotations(folders[name][1] / f"{file}.geojson", shapes)
        shutil.copy(folders["known"][0] / "patient1.svs", folders["known"][0] / "patient1_mask.svs")
        cls.start("known", folders["known"], **CHECKED)
        cls.start("last", folders["last"], spacings={"target": 0.25}, hdf5={"channels_last": True},
                  filters={**CHECKED["filters"], "tissue_percentage": {"target": 0.1}, "blurriness_threshold": {"target": 50}})
        cls.start("unclosed", folders["unclosed"], intersection_percentage=0.3, tiles_per_slide=200)
        cls.start("only unclosed", folders["only unclosed"], labels={"SecretTissue": 1}, intersection_percentage=0.3)

    def steps(self, output) -> set:
        (line,) = [line for line in output.splitlines() if line.startswith("expected differences: ")]
        return {part.split()[0] for part in line.split(": ")[1].split(", ")}

    def test_known_differences(self) -> None:
        output, table = self.finish("known", 0)
        self.assert_only(table)
        self.assertEqual(self.steps(output), {"S22", "S14+S37", "S10c", "S11", "S12", "S19", "S20", "S32"})
        self.assertEqual(table["files"], (0, 4, 0, 0))
        self.assertEqual(table["slides"], (2, 0, 0, 0))
        self.assertEqual(table["reading"], (80, 0, 0, 0))

    def test_one_spacing_and_channels_last(self) -> None:
        output, table = self.finish("last", 0)
        self.assert_only(table)
        self.assertLessEqual({"S11", "S12", "S20"}, self.steps(output))

    def test_unclosed_outlines(self) -> None:
        if self.CLOSES_OUTLINES:
            output, table = self.finish("unclosed", 3)
            self.assert_only(table)
            self.assertIn("read, 2 outlines with fewer than 3 points", output)
            self.assertGreater(table["tiles"][1], 10)
            output, table = self.finish("only unclosed", 1)  # nothing to compare the pixels with
            self.assert_only(table, reading=(0, 1), pixels=(0, 1))
        else:  # before S41 the new version cannot read such a file, and this must not pass
            output, table = self.finish("unclosed", 1)
            self.assertIn("slide 01: failed (new ValueError)", output)


if __name__ == "__main__":
    unittest.main()

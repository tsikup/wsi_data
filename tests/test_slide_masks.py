"""Slide masks against their tiles, on a synthetic slide whose image shows the labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

import cv2
import numpy as np
from shapely import geometry
from wholeslidedata import WholeSlideAnnotation
from wholeslidedata.annotation.types import Annotation
from wholeslidedata.image.backend import WholeSlideImageBackend
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser
from wholeslidedata.samplers.patchlabelsampler import SegmentationPatchLabelSampler

from wsi_data.wholeslidedata.samplers import MultiResPatchSampler, MultiResSampleSampler
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

DOWNSAMPLINGS = [1.0, 2.0, 4.0, 8.0]
# Level-0 rectangles (x1, y1, x2, y2): label 2 touches label 5, so interpolation would give 3 and 4.
REGIONS = {2: (400, 400, 560, 560), 5: (560, 400, 640, 560)}
SIZES = [(64, 64), (65, 65), (65, 33), (33, 64), (256, 256)]
# 0.6 is read at 0.5 without rescaling; 0.37, 0.75, 1.5 and 3.0 are rescaled.
SPACINGS = [0.25, 0.37, 0.5, 0.6, 0.75, 1.5, 3.0]
CENTRES = [(500, 480), (400, 400), (560, 561), (640, 480), (100, 100)]


class LabelSlide(WholeSlideImageBackend):
    """Channel 0 shows label 2 and channel 1 shows label 5."""

    def _init_shapes(self):
        return [(int(1024 / d),) * 2 for d in DOWNSAMPLINGS]

    def _init_downsamplings(self):
        return list(DOWNSAMPLINGS)

    def _init_spacings(self, downsamplings):
        return [0.25 * d for d in downsamplings]

    def close(self):
        pass

    def get_patch(self, x, y, width, height, level, *args, **kwargs):
        xs = x + np.arange(width) * DOWNSAMPLINGS[level]
        ys = y + np.arange(height) * DOWNSAMPLINGS[level]
        tile = np.zeros((height, width, 3), np.uint8)
        for channel, (x1, y1, x2, y2) in enumerate(REGIONS.values()):
            tile[np.ix_((ys >= y1) & (ys < y2), (xs >= x1) & (xs < x2), [channel])] = 200
        return tile


class AllAnnotations:
    """An annotation file without spatial selection."""

    def __init__(self) -> None:
        self.annotations = [
            Annotation.create(
                index=i, coordinates=list(geometry.box(*box).exterior.coords), label={"name": str(value), "value": value}
            )
            for i, (value, box) in enumerate(REGIONS.items())
        ]

    def select_annotations(self, *args):
        return self.annotations


def shown_labels(tile: np.ndarray) -> np.ndarray:
    """The label that covers most of each pixel; a resized pixel can show parts of several."""
    first, second = tile[..., 0].astype(int), tile[..., 1].astype(int)
    return np.where(first + second <= 100, 0, np.where(second >= first, 5, 2))


class TestSlideMasks(unittest.TestCase):
    def setUp(self) -> None:
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("ignore")

    def slide(self, cls, annotation=None):
        slide = cls("synthetic", backend=LabelSlide)
        slide.annotation = annotation or AllAnnotations()
        return slide

    def read(self, cls, x, y, size, spacing, annotation=None, **settings):
        value = {"target": spacing} if cls is MultiResWholeSlideImage else spacing
        tile, mask = self.slide(cls, annotation).get_data(x, y, *size, value, with_mask=True, **settings)
        return (tile["target"], mask["target"]) if cls is MultiResWholeSlideImage else (tile, mask)

    def assert_aligned(self, tile, mask, border: int = 0) -> None:
        """Only stored labels, each within one pixel of where the tile shows it, and the reverse.

        border: outer pixels to skip. The library also fills the pixels on a polygon's border, so
        a region that ends exactly at the tile edge appears in the mask but not in the tile.
        """
        shown = shown_labels(tile)
        self.assertEqual(mask.shape, shown.shape)
        self.assertLessEqual(set(np.unique(mask).tolist()), {0, 2, 5})
        near = np.ones((3, 3), np.uint8)
        for first, second in ((shown, mask), (mask, shown)):
            for label in (0, 2, 5):
                reach = cv2.dilate((first == label).astype(np.uint8), near)
                missing = (second == label) & (reach == 0)
                missing = missing[border : len(missing) - border, border : missing.shape[1] - border]
                self.assertEqual(int(missing.sum()), 0, f"label {label}")

    def test_masks_match_tiles(self) -> None:
        for cls in (MultiResWholeSlideImage, MyWholeSlideImage):
            for size in SIZES:
                for spacing in SPACINGS:
                    for centre in CENTRES:
                        with self.subTest(cls=cls.__name__, size=size, spacing=spacing, centre=centre):
                            self.assert_aligned(*self.read(cls, *centre, size, spacing))

    def test_known_masks(self) -> None:
        # Label 5 starts at x = 560. At 0.5 the columns are 552, 554, ... 566.
        _, native = self.read(MyWholeSlideImage, 560, 480, (8, 8), 0.5)
        np.testing.assert_array_equal(native, [[2, 2, 2, 2, 5, 5, 5, 5]] * 8)
        # At 0.75, 12 columns 550, 552, ... 572 are read; output column i shows read column int(1.5 * i + 0.75).
        _, rescaled = self.read(MyWholeSlideImage, 562, 480, (8, 8), 0.75)
        np.testing.assert_array_equal(rescaled, [[2, 2, 2, 5, 5, 5, 5, 5]] * 8)

    def test_relative_coordinates(self) -> None:
        # Each centre is (560, 480) at level 0; spacings 0.5 and 0.75 are both read at 0.5.
        for cls in (MultiResWholeSlideImage, MyWholeSlideImage):
            for spacing in (0.5, 0.75):
                expected = self.read(cls, 560, 480, (65, 33), spacing)
                for relative, centre in ((True, (280, 240)), (1.0, (140, 120)), (2, (70, 60))):
                    with self.subTest(cls=cls.__name__, spacing=spacing, relative=relative):
                        tile, mask = self.read(cls, *centre, (65, 33), spacing, relative=relative)
                        np.testing.assert_array_equal(tile, expected[0])
                        np.testing.assert_array_equal(mask, expected[1])
                        self.assert_aligned(tile, mask)

    def test_mask_reads_give_the_same_warnings(self) -> None:
        for relative in (False, True, 1.0, 0.75):  # 0.75 is not a stored spacing, so it warns
            caught = []
            for with_mask in (False, True):
                slide = self.slide(MultiResWholeSlideImage)
                with warnings.catch_warnings(record=True) as records:
                    warnings.simplefilter("always")
                    slide.get_data(
                        100, 100, 8, 8, {"target": 0.5, "context": 1.5}, relative=relative, with_mask=with_mask
                    )
                caught.append([str(record.message) for record in records])
            with self.subTest(relative=relative):
                self.assertEqual(caught[0], caught[1])
                self.assertEqual(len(caught[0]), 3 if relative == 0.75 else 1)

    def test_relative_spacing_that_is_not_stored(self) -> None:
        # 0.75 and 0.6 are both taken as the stored spacing 0.5, so (280, 240) is (560, 480) at level 0.
        expected = self.read(MyWholeSlideImage, 560, 480, (65, 33), 0.75)
        for relative in (0.75, 0.6):
            tile, mask = self.read(MyWholeSlideImage, 280, 240, (65, 33), 0.75, relative=relative)
            np.testing.assert_array_equal(tile, expected[0])
            np.testing.assert_array_equal(mask, expected[1])

    def batch(self, centre, size, spacing):
        """Yield (key, tile, label) for a target at ``spacing`` and a context at 3.0."""
        shapes = {("target", spacing): [(*size, 3)], ("context", 3.0): [(*size, 3)]}
        sampler = MultiResSampleSampler(MultiResPatchSampler(), SegmentationPatchLabelSampler(), shapes)
        slide = self.slide(MultiResWholeSlideImage)
        tiles, labels = sampler.sample(slide, slide.annotation, centre)
        for key in shapes:
            yield key, tiles[key][(*size, 3)], labels[key][(*size, 3)]

    def test_batch_sampler_labels_match_tiles(self) -> None:
        for size in SIZES:
            for spacing in SPACINGS:
                for centre in CENTRES:
                    for key, tile, label in self.batch(centre, size, spacing):
                        with self.subTest(size=size, spacing=spacing, centre=centre, key=key):
                            self.assert_aligned(tile, label)

    def test_batch_labels_equal_masks_at_many_positions(self) -> None:
        rng = np.random.default_rng(0)
        centres = [(359, 480)] + [tuple(rng.integers(330, 720, 2).tolist()) for _ in range(40)]
        for centre in centres:
            for size in SIZES[:4]:
                for spacing in SPACINGS:
                    for key, tile, label in self.batch(centre, size, spacing):
                        with self.subTest(size=size, spacing=spacing, centre=centre, key=key):
                            _, mask = self.read(MyWholeSlideImage, *centre, size, key[1])
                            np.testing.assert_array_equal(label, mask)
                            self.assertEqual(label.dtype, np.uint8)
                            self.assert_aligned(tile, label, border=2)

    def test_sample_callbacks_treat_all_spacing_names_alike(self) -> None:
        class Change:
            calls = 0

            def __call__(self, tile, labels):
                self.calls += 1
                return 255 - tile, {name: label + 1 for name, label in labels.items()}

            def reset(self):
                pass

        for name in ("10x", "graph"):
            with self.subTest(name):
                shapes = {("target", 0.5): [(8, 8, 3)], (name, 0.75): [(8, 8, 3)]}
                change = Change()
                sampler = MultiResSampleSampler(
                    MultiResPatchSampler(), SegmentationPatchLabelSampler(), shapes, sample_callbacks=[change]
                )
                slide = self.slide(MultiResWholeSlideImage)
                tiles, labels = sampler.sample(slide, slide.annotation, (560, 480))
                self.assertEqual(change.calls, 2)
                for key in shapes:
                    original, _ = self.read(MyWholeSlideImage, 560, 480, (8, 8), key[1])
                    np.testing.assert_array_equal(tiles[key][(8, 8, 3)], 255 - original)
                    # Each of the two calls gets the labels of both spacings, so 2 and 5 become 4 and 7.
                    # Label 5 starts at x = 560, the centre, so both spacings show the same columns.
                    np.testing.assert_array_equal(labels[key][(8, 8, 3)], [[4, 4, 4, 4, 7, 7, 7, 7]] * 8)

    def test_qupath_annotation(self) -> None:
        names = {2: "tumor", 5: "stroma"}
        features = [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in geometry.box(*box).exterior.coords]]},
                "properties": {"classification": {"name": names[value]}},
            }
            for value, box in REGIONS.items()
        ]
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "slide.geojson"
            path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
            annotation = WholeSlideAnnotation(path, labels={"tumor": 2, "stroma": 5}, parser=QuPathAnnotationParser)
        for spacing in SPACINGS:
            for centre in CENTRES:
                with self.subTest(spacing=spacing, centre=centre):
                    self.assert_aligned(*self.read(MyWholeSlideImage, *centre, (65, 33), spacing, annotation))


if __name__ == "__main__":
    unittest.main()

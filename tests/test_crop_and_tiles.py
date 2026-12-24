"""crop_data, and tiles of an annotation from MaskedTiledAnnotationCallback."""
import unittest

import numpy as np
from shapely import geometry
from wholeslidedata.annotation.types import Annotation

from wsi_data.wholeslidedata.callbacks import MaskedTiledAnnotationCallback
from wsi_data.wholeslidedata.utils import crop_data

# Shape of the data around the two cropped axes, by number of dimensions.
AROUND = {2: ((), ()), 3: ((), (3,)), 4: ((2,), (3,)), 5: ((2, 4), (3,))}


class TestCrop(unittest.TestCase):
    def data(self, dimensions, height, width):
        before, after = AROUND[dimensions]
        shape = (*before, height, width, *after)
        return np.arange(np.prod(shape)).reshape(shape), (slice(None),) * len(before)

    def test_contents(self) -> None:
        for size, target, rows, columns in (
            ((8, 10), (4, 6), slice(2, 6), slice(2, 8)),  # even
            ((11, 9), (8, 4), slice(1, 9), slice(2, 6)),  # odd: one more pixel is cut at the end
            ((8, 8), (8, 5), slice(0, 8), slice(1, 6)),  # one side
            ((8, 8), (7, 8), slice(0, 7), slice(0, 8)),
            ((8, 8), (8, 8), slice(0, 8), slice(0, 8)),
            ((8, 8), (0, 8), slice(4, 4), slice(0, 8)),
        ):
            for dimensions in AROUND:
                with self.subTest(size=size, target=target, dimensions=dimensions):
                    data, before = self.data(dimensions, *size)
                    np.testing.assert_array_equal(crop_data(data, target), data[(*before, rows, columns)])

    def test_batch_sizes_equal_to_the_target(self) -> None:
        for shape, expected in (((2, 4, 6, 3), (slice(None), slice(1, 3), slice(1, 5))),
                                ((2, 4, 8, 8, 3), (slice(None), slice(None), slice(3, 5), slice(2, 6)))):
            with self.subTest(shape=shape):
                data = np.arange(np.prod(shape)).reshape(shape)
                np.testing.assert_array_equal(crop_data(data, (2, 4)), data[expected])

    def test_impossible_sizes_are_rejected(self) -> None:
        for dimensions in AROUND:
            data, _ = self.data(dimensions, 8, 6)
            for target in ((9, 6), (8, 7), (9, 2), (32, 32), (-1, 6), (8, -2)):
                with self.subTest(dimensions=dimensions, target=target), self.assertRaisesRegex(ValueError, "crop"):
                    crop_data(data, target)
        for target in ((), (4,)):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "height and width"):
                crop_data(np.zeros((8, 6)), target)
        for shape in ((4,), (1, 1, 1, 4, 4, 3)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "dimensions"):
                crop_data(np.zeros(shape), (2, 2))


def tiles(coordinates, **settings) -> list:
    annotation = Annotation.create(index=7, coordinates=coordinates, label={"name": "tissue", "value": 1})
    return MaskedTiledAnnotationCallback(tile_size=10, label_names=["tissue"], **settings)([annotation])


class TestTiles(unittest.TestCase):
    # A U of 30x20: its two arms enter the upper middle tile from the left and from the right.
    U = [(0, 0), (13, 0), (13, 15), (17, 15), (17, 0), (30, 0), (30, 20), (0, 20)]
    # In the 10x10 tile at (10, 10) this triangle has only the corner (10, 10).
    TRIANGLE = [(0, 0), (20, 0), (0, 20)]

    def test_a_tile_that_meets_the_annotation_in_two_pieces(self) -> None:
        for only_intersection in (False, True):
            with self.subTest(only_intersection=only_intersection):
                found = tiles(self.U, only_intersection=only_intersection)
                self.assertEqual([tile.index for tile in found], list(range(6)))
                self.assertEqual({(tile.label.name, tile.label.value) for tile in found}, {("tissue", 1)})
                self.assertEqual(
                    [tuple(tile.bounds) for tile in found],
                    [(x, y, x + 10, y + 10) for x in (0, 10, 20) for y in (0, 10)],
                )
                middle = found[2]
                self.assertEqual(middle.area, 100)
                parts = sorted(geometry.Polygon(part).bounds for part in middle.mask_coordinates)
                self.assertEqual(parts, [(10, 0, 13, 10), (17, 0, 20, 10)])

    def test_a_tile_that_touches_the_border(self) -> None:
        for only_intersection in (False, True):
            with self.subTest(only_intersection=only_intersection):
                found = tiles(self.TRIANGLE, only_intersection=only_intersection)
                self.assertEqual(tuple(found[3].bounds), (10, 10, 20, 20))
                self.assertEqual([len(tile.mask_coordinates) for tile in found], [1, 1, 1, 0])

    def test_a_tile_exactly_at_the_threshold_is_kept(self) -> None:
        square = [(0, 0), (15, 0), (15, 10), (0, 10)]  # covers one tile fully and the next one by half
        for threshold, count in ((1.0, 1), (0.5, 2), (0.51, 1), (float("nan"), 0)):
            with self.subTest(threshold=threshold):
                self.assertEqual(len(tiles(square, full_coverage=True, intersection_percentage=threshold)), count)

    def test_tiles_outside_the_annotation(self) -> None:
        small = [(0, 0), (30, 0), (0, 30)]  # the tile at (20, 20) is outside
        self.assertEqual(len(tiles(small)), 9)
        self.assertEqual(len(tiles(small, only_intersection=True)), 8)
        self.assertEqual(len(tiles(small, only_intersection=True, full_coverage=True, intersection_percentage=0.9)), 3)


if __name__ == "__main__":
    unittest.main()

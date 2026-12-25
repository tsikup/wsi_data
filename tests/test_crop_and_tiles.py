"""crop_data, and tiles of an annotation from MaskedTiledAnnotationCallback."""
import unittest

import numpy as np
from PIL import Image
from shapely import geometry
from wholeslidedata.annotation.types import Annotation

from wsi_data.wholeslidedata.callbacks import MaskedTiledAnnotationCallback
from wsi_data.wholeslidedata.utils import crop_data, draw_relative_annotations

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


def tiles(coordinates, tile_size=10, **settings) -> list:
    annotation = Annotation.create(index=7, coordinates=coordinates, label={"name": "tissue", "value": 1})
    return MaskedTiledAnnotationCallback(tile_size=tile_size, label_names=["tissue"], **settings)([annotation])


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


GREY, GREEN, BLUE, RED = (9, 9, 9), (0, 255, 0), (0, 0, 255), (255, 0, 0)


def box(x1, y1, x2, y2) -> list:
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]


def holed_tiles(outline, *holes, tile_size=100) -> list:
    return tiles({"coordinates": outline, "holes": list(holes)}, tile_size=tile_size)


def draw(annotations, size=100, fill_color=GREEN, outline_color=None, image=None, **settings) -> np.ndarray:
    image = Image.new("RGB", (size, size), GREY) if image is None else image
    return np.array(draw_relative_annotations(
        image, annotations, plot_mask=True, fill_color=fill_color, outline_color=outline_color, **settings
    ))


def expected(size, *areas) -> np.ndarray:
    """A grey image with coloured areas; both end pixels of an area belong to it, as in Pillow."""
    image = np.full((size, size, 3), GREY, np.uint8)
    for (x1, y1, x2, y2), color in areas:
        image[y1:y2 + 1, x1:x2 + 1] = color
    return image


class TestHoles(unittest.TestCase):
    SQUARE, HOLE = box(0, 0, 100, 100), box(30, 30, 70, 70)

    def assert_holes(self, tile, expected_bounds) -> None:
        """Bounds of the holes of every outline, in the order of the outlines."""
        self.assertEqual(len(tile.mask_holes), len(tile.mask_coordinates))
        self.assertEqual([[geometry.Polygon(hole).bounds for hole in holes] for holes in tile.mask_holes],
                         expected_bounds)

    def test_a_hole_inside_a_tile(self) -> None:
        (tile,) = holed_tiles(self.SQUARE, self.HOLE)
        self.assertEqual([geometry.Polygon(part).bounds for part in tile.mask_coordinates], [(0, 0, 100, 100)])
        self.assert_holes(tile, [[(30, 30, 70, 70)]])
        self.assertIsInstance(tile.mask_holes[0][0], np.ndarray)
        found = draw([tile])
        self.assertEqual(int((found == GREEN).all(-1).sum()), 8319)  # 100 * 100 - 41 * 41
        np.testing.assert_array_equal(found, expected(100, ((0, 0, 99, 99), GREEN), ((30, 30, 70, 70), GREY)))

    def test_a_hole_cut_by_the_tile_borders(self) -> None:
        found = holed_tiles(self.SQUARE, self.HOLE, tile_size=50)
        self.assertEqual(len(found), 4)
        for tile in found:
            self.assert_holes(tile, [[]])
        with_holes = draw(found)
        for tile in found:
            del tile.mask_holes
        np.testing.assert_array_equal(with_holes, draw(found))
        self.assertEqual(with_holes[50, 50].tolist(), list(GREY))

    def test_several_pieces_keep_their_own_holes(self) -> None:
        # A U with arms at x 0-40 and 60-100. The first tile has both arms, not the part that joins them.
        outline = [(0, 0), (40, 0), (40, 120), (60, 120), (60, 0), (100, 0), (100, 150), (0, 150)]
        for holes in ([box(70, 20, 80, 30), box(70, 50, 80, 60)], [box(10, 20, 20, 30), box(70, 50, 80, 60)]):
            with self.subTest(holes=holes):
                tile = holed_tiles(outline, *holes)[0]
                self.assertEqual(len(tile.mask_coordinates), 2)
                self.assertEqual(len(tile.mask_holes), 2)
                found = set()
                for part, part_holes in zip(tile.mask_coordinates, tile.mask_holes):
                    for hole in part_holes:
                        self.assertTrue(geometry.Polygon(part).contains(geometry.Polygon(hole)))
                        found.add(geometry.Polygon(hole).bounds)
                self.assertEqual(found, {geometry.Polygon(hole).bounds for hole in holes})
                np.testing.assert_array_equal(draw([tile]), expected(
                    100, ((0, 0, 40, 99), GREEN), ((60, 0, 99, 99), GREEN),
                    *(((*hole[0], *hole[2]), GREY) for hole in holes),
                ))

    def test_the_image_stays_visible_in_a_hole(self) -> None:
        pixels = np.random.default_rng(0).integers(0, 200, (100, 100, 3), dtype=np.uint8)
        found = draw(holed_tiles(self.SQUARE, self.HOLE), image=pixels)
        wanted = np.full_like(pixels, GREEN)
        wanted[30:71, 30:71] = pixels[30:71, 30:71]
        np.testing.assert_array_equal(found, wanted)

    def test_an_annotation_inside_a_hole_in_both_orders(self) -> None:
        outer = holed_tiles(self.SQUARE, self.HOLE)
        (inner,) = tiles(self.SQUARE, tile_size=100)
        inner.mask_coordinates, inner.mask_holes = [np.array(box(40, 40, 60, 60))], [[]]
        wanted = expected(100, ((0, 0, 99, 99), GREEN), ((30, 30, 70, 70), GREY), ((40, 40, 60, 60), GREEN))
        for order in ([inner, *outer], [*outer, inner]):
            np.testing.assert_array_equal(draw(order), wanted)

    def test_outlines_around_holes(self) -> None:
        found = holed_tiles(box(0, 0, 99, 99), self.HOLE)
        for fill_color in (None, GREEN):
            for width in (1, 3):
                with self.subTest(fill_color=fill_color, width=width):
                    edge = width - 1
                    np.testing.assert_array_equal(
                        draw(found, fill_color=fill_color, outline_color=RED, width=width),
                        expected(
                            100,
                            ((0, 0, 99, 99), RED),
                            ((1 + edge, 1 + edge, 98 - edge, 98 - edge), fill_color or GREY),
                            ((30, 30, 70, 70), RED),
                            ((31 + edge, 31 + edge, 69 - edge, 69 - edge), GREY),
                        ),
                    )

    def test_without_colours_the_outlines_get_the_default_of_pillow(self) -> None:
        found = holed_tiles(box(0, 0, 99, 99), self.HOLE)
        white = (255, 255, 255)
        np.testing.assert_array_equal(draw(found, fill_color=None, width=1), expected(
            100, ((0, 0, 99, 99), white), ((1, 1, 98, 98), GREY), ((30, 30, 70, 70), white), ((31, 31, 69, 69), GREY)
        ))

    def test_other_image_modes(self) -> None:
        found = holed_tiles(self.SQUARE, self.HOLE)
        for mode, before, color in (("L", 9, 200), ("I;16", 300, 200), ("P", 9, 200)):
            with self.subTest(mode):
                wanted = np.full((100, 100), color)
                wanted[30:71, 30:71] = before
                image = Image.new(mode, (100, 100), before)
                np.testing.assert_array_equal(draw(found, image=image, fill_color=color), wanted)
        palette = Image.new("P", (100, 100), 0)
        palette.putpalette(GREY)
        drawn = draw_relative_annotations(palette, found, plot_mask=True, fill_color=GREEN, outline_color=None)
        wanted = expected(100, ((0, 0, 99, 99), GREEN), ((30, 30, 70, 70), GREY))
        np.testing.assert_array_equal(np.array(drawn.convert("RGB")), wanted)

    def test_scale_and_relative_bounds(self) -> None:
        found = holed_tiles(box(200, 300, 300, 400), box(220, 340, 260, 380))
        np.testing.assert_array_equal(
            draw(found, size=60, scale=0.5, relative_bounds=[190, 290]),
            expected(60, ((5, 5, 55, 55), GREEN), ((15, 25, 35, 45), GREY)),
        )

    def test_tiles_without_holes(self) -> None:
        (tile,) = tiles(box(0, 0, 80, 80), tile_size=100)
        self.assert_holes(tile, [[]])
        (touching,) = [t for t in tiles(TestTiles.TRIANGLE) if not t.mask_coordinates]
        self.assertEqual(touching.mask_holes, [])
        wanted = expected(100, ((0, 0, 80, 80), BLUE), ((3, 3, 77, 77), GREEN))
        np.testing.assert_array_equal(draw([tile], outline_color=BLUE, width=3), wanted)

    def test_tiles_without_area_have_no_outlines(self) -> None:
        triangle = [(0, 0), (30, 0), (0, 30)]  # one tile is outside, two only touch the border
        cases = {
            "outside": (tiles(triangle), [(10, 20, 20, 30), (20, 10, 30, 20), (20, 20, 30, 30)]),
            "in the hole": (holed_tiles(self.SQUARE, self.HOLE, tile_size=10),
                            [(x, y, x + 10, y + 10) for x in (30, 40, 50, 60) for y in (30, 40, 50, 60)]),
        }
        for name, (found, wanted) in cases.items():
            with self.subTest(name):
                empty = [tile for tile in found if not tile.mask_coordinates]
                self.assertEqual([tuple(tile.bounds) for tile in empty], wanted)
                self.assertEqual([tile.mask_holes for tile in empty], [[]] * len(empty))
                np.testing.assert_array_equal(draw(empty, outline_color=RED), expected(100))
                draw(found)

    def test_mask_coordinates_without_mask_holes(self) -> None:
        (tile,) = tiles(self.SQUARE, tile_size=100)
        vars(tile).pop("mask_holes", None)
        np.testing.assert_array_equal(draw([tile]), expected(100, ((0, 0, 99, 99), GREEN)))

    def test_mask_holes_of_another_length_are_an_error(self) -> None:
        (tile,) = tiles(self.SQUARE, tile_size=100)
        for holes in ([], [[], []]):
            tile.mask_holes = holes
            with self.subTest(holes=holes), self.assertRaises(ValueError):
                draw([tile])

    def test_the_whole_tile_is_drawn_without_plot_mask(self) -> None:
        found = draw_relative_annotations(
            Image.new("RGB", (100, 100), GREY), holed_tiles(self.SQUARE, self.HOLE), fill_color=GREEN, outline_color=None
        )
        np.testing.assert_array_equal(np.array(found), expected(100, ((0, 0, 99, 99), GREEN)))


if __name__ == "__main__":
    unittest.main()

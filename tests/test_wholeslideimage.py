"""Tile reads of the slide images, against a synthetic slide with four levels."""
import itertools
import unittest
from unittest import mock
import warnings

import cv2
import numpy as np
from wholeslidedata.image.backend import WholeSlideImageBackend

from wsi_data.wholeslidedata.tile import plan_tile
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

DOWNSAMPLINGS = [1.0, 2.0, 4.0, 8.0]
SPACINGS = [0.25, 0.5, 1.0, 2.0]
WARNING = "spacing {} outside margin (0.3%) for [0.25, 0.5, 1.0, 2.0], returning left bisected spacing."


def slide_pixels(x: int, y: int, width: int, height: int, level: int) -> np.ndarray:
    """A pattern that differs at every position and level; zero outside the slide."""
    step = int(DOWNSAMPLINGS[level])
    xs, ys = np.meshgrid(x + np.arange(width) * step, y + np.arange(height) * step)
    inside = (xs >= 0) & (ys >= 0) & (xs < 1024) & (ys < 1024)
    channels = [xs // 4 % 256, ys // 4 % 256, (xs // 16 + ys // 16 + 50 * level) % 256]
    return (np.stack(channels, axis=-1) * inside[..., None]).astype(np.uint8)


class SyntheticBackend(WholeSlideImageBackend):
    """Records every read; read number ``fail_at`` raises OSError."""

    reads: list = []
    fail_at = None

    def _init_shapes(self):
        return [(int(1024 / d),) * 2 for d in DOWNSAMPLINGS]

    def _init_downsamplings(self):
        return list(DOWNSAMPLINGS)

    def _init_spacings(self, downsamplings):
        return list(SPACINGS)

    def close(self):
        pass

    def get_patch(self, x, y, width, height, level, *args, **kwargs):
        self.reads.append((x, y, width, height, level))
        if len(self.reads) == self.fail_at:
            raise OSError("read failed")
        return slide_pixels(x, y, width, height, level)


class TestTileReads(unittest.TestCase):
    def setUp(self) -> None:
        SyntheticBackend.reads = []
        SyntheticBackend.fail_at = None
        self.mask_sampler = mock.Mock()

    def read(self, cls, *args, **kwargs):
        """Return (tiles or exception, backend reads, warning messages)."""
        slide = cls("synthetic", backend=SyntheticBackend)
        slide.mask_sampler = self.mask_sampler
        slide.annotation = "annotation"
        SyntheticBackend.reads = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = slide.get_data(*args, **kwargs)
            except Exception as error:  # noqa: BLE001 (compared by the tests)
                result = error
        self.assertTrue(all(w.category is UserWarning for w in caught))
        return result, SyntheticBackend.reads, [str(w.message) for w in caught]

    def test_reads_follow_the_tile_plan(self) -> None:
        sizes = [(1, 1), (8, 8), (33, 20), (64, 65)]
        spacings = [0.25, 0.3, 0.37, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
        settings = itertools.product(sizes, spacings, (True, False), (True, False))
        for (width, height), spacing, center, relative in settings:
            with self.subTest(size=(width, height), spacing=spacing, center=center, relative=relative):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    plan = plan_tile(
                        101, 57, width, height, spacing,
                        spacings=SPACINGS, downsamplings=DOWNSAMPLINGS, center=center, relative=relative,
                    )
                read = (plan.x0, plan.y0, plan.read_width, plan.read_height, plan.level)
                expected = slide_pixels(*read)
                if abs(SPACINGS[plan.level] - spacing) > spacing * 0.3:
                    expected = cv2.resize(expected, (width, height))
                for cls, value in (
                    (MultiResWholeSlideImage, {"target": spacing}),
                    (MyWholeSlideImage, spacing),
                ):
                    tiles, reads, _ = self.read(cls, 101, 57, width, height, value, center=center, relative=relative)
                    self.assertEqual(reads, [read])
                    np.testing.assert_array_equal(tiles["target"] if isinstance(tiles, dict) else tiles, expected)

    def test_rescaled_read(self) -> None:
        tiles, reads, messages = self.read(MultiResWholeSlideImage, 500, 480, 33, 20, {"target": 0.75})
        # Read at 0.5 (level 1): int(33 * 1.5) x int(20 * 1.5), origin 500 - 24 * 2 and 480 - 15 * 2.
        self.assertEqual(reads, [(452, 450, 49, 30, 1)])
        self.assertEqual(tiles["target"].shape, (20, 33, 3))
        self.assertEqual(messages, [WARNING.format(0.75)])

    def test_spacing_below_the_first_level_is_an_error(self) -> None:
        for cls, spacing in ((MultiResWholeSlideImage, {"target": 0.1}), (MyWholeSlideImage, 0.1)):
            error, reads, messages = self.read(cls, 500, 480, 8, 8, spacing)
            self.assertEqual((type(error), str(error)), (AssertionError, "Scaling factor must be > 1"))
            self.assertEqual((reads, messages), ([], [WARNING.format(0.1)]))

    def test_rescaled_read_of_one_pixel_is_still_resized(self) -> None:
        # int(1 * 1.5) is 1, so the size does not change, but the reads are still passed to resize.
        with mock.patch("cv2.resize", side_effect=lambda image, size: image + 1) as resize:
            self.read(MyWholeSlideImage, 500, 480, 1, 1, 0.75)
        resize.assert_called_once()

    def test_relative_spacing(self) -> None:
        # (100, 90) at spacing 1.0 is (400, 360) at level 0; the tile is read at 0.5 (level 1).
        for cls, spacing in ((MultiResWholeSlideImage, {"target": 0.5}), (MyWholeSlideImage, 0.5)):
            _, reads, _ = self.read(cls, 100, 90, 8, 8, spacing, relative=1.0)
            self.assertEqual(reads, [(400 - 4 * 2, 360 - 4 * 2, 8, 8, 1)])

    def test_masks_are_sampled_and_resized_like_the_tile(self) -> None:
        for cls, wrap in ((MultiResWholeSlideImage, lambda s: {"target": s}), (MyWholeSlideImage, lambda s: s)):
            for spacing, size, ratio in ((0.5, (33, 20), 2.0), (0.75, (49, 30), 2.0)):
                with self.subTest(cls=cls.__name__, spacing=spacing):
                    sampled = np.random.default_rng(0).integers(0, 6, size[::-1], dtype=np.uint8)
                    self.mask_sampler.sample = mock.Mock(return_value=sampled)
                    (_, mask), reads, _ = self.read(cls, 500, 480, 33, 20, wrap(spacing), with_mask=True)
                    self.mask_sampler.sample.assert_called_once_with(
                        "annotation", (500, 480), size=size, ratio=ratio
                    )
                    self.assertEqual(reads[0][2:4], size)
                    mask = mask["target"] if isinstance(mask, dict) else mask
                    expected = sampled if spacing == 0.5 else cv2.resize(
                        sampled, (33, 20), interpolation=cv2.INTER_NEAREST_EXACT
                    )
                    self.assertEqual(mask.dtype, np.uint8)
                    np.testing.assert_array_equal(mask, expected)

    def test_masks_need_centred_tiles(self) -> None:
        error, reads, _ = self.read(MyWholeSlideImage, 500, 480, 8, 8, 0.5, center=False, with_mask=True)
        self.assertEqual((type(error), len(reads)), (AssertionError, 1))
        self.mask_sampler.sample.assert_not_called()

    def test_every_spacing_is_checked_before_reading(self) -> None:
        def outcome(spacing, fail_at=None):
            SyntheticBackend.fail_at = fail_at
            result, reads, messages = self.read(MultiResWholeSlideImage, 500, 480, 8, 8, spacing)
            warned = [message.split()[1] for message in messages]
            self.assertEqual(messages, [WARNING.format(value) for value in warned])
            return type(result), [read[2:] for read in reads], warned

        cases = {
            "every name is read, details too": (
                ({"target": 0.5, "details": 0.75, "context": 3.0},),
                (dict, [(8, 8, 1), (12, 12, 1), (12, 12, 3)], ["0.75", "3.0"])),
            "failed first read keeps later warnings": (
                ({"target": 0.5, "10x": 0.75, "context": 3.0}, 1), (OSError, [(8, 8, 1)], ["0.75", "3.0"])),
            "failed second read": (({"target": 0.75, "context": 3.0}, 2), (OSError, [(12, 12, 1), (12, 12, 3)], ["0.75", "3.0"])),
            "invalid second spacing stops before reading": (
                ({"target": 0.75, "10x": "bad", "context": 3.0}, 1), (TypeError, [], ["0.75"])),
            "invalid context stops before reading": (({"target": 0.5, "context": None}, 1), (TypeError, [], [])),
        }
        for name, (args, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(outcome(*args), expected)


if __name__ == "__main__":
    unittest.main()

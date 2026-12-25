"""segment_tissue on a synthetic slide with a stand-in for the segmentor."""
import unittest
import warnings

import cv2
import numpy as np
from wholeslidedata.image.backend import WholeSlideImageBackend

from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

WIDTH, HEIGHT = 12800, 6400  # at level 0, 0.25 micrometres per pixel
BOX = (3200, 1600, 6400, 4800)  # bright: left, top, right, bottom


def slide(cls, *spacings):
    """A dark slide with one bright box, and levels at ``spacings`` (level 0 itself is never read)."""

    class Backend(WholeSlideImageBackend):
        reads = []

        def _init_shapes(self):
            return [(round(WIDTH * 0.25 / s), round(HEIGHT * 0.25 / s)) for s in spacings]

        def _init_downsamplings(self):
            return [s / spacings[0] for s in spacings]

        def _init_spacings(self, downsamplings):
            return list(spacings)

        def close(self):
            pass

        def get_patch(self, x, y, width, height, level, *args, **kwargs):
            self.reads.append((x, y, width, height, spacings[level]))
            image = np.full((height, width, 3), (20, 30, 40), np.uint8)
            left, top, right, bottom = (round(edge * 0.25 / spacings[level]) for edge in BOX)
            image[top:bottom, left:right] = (220, 210, 200)
            return image

    return cls("synthetic", backend=Backend), Backend.reads


class Segmentor:
    """Calls bright pixels tissue, and keeps the image it was given."""

    def predict(self, image):
        self.image = image
        return (image[..., 0] > 120).astype(np.uint8)


class TestSegmentTissue(unittest.TestCase):
    def test_segmentor_gets_the_slide_at_the_asked_spacing(self) -> None:
        for levels, asked, read in (
            ((0.25, 1.0, 4.0, 16.0), 8.0, 4.0),
            ((0.25, 4.0, 8.0), 8.0, 8.0),
            ((0.25, 4.0, 7.3), 8.0, 7.3),
            ((0.25, 4.0, 8.01), 8.0, 8.01),
            ((0.25, 4.0, 8.1), 8.0, 4.0),
            ((0.25, 2.0, 9.5), 8.0, 2.0),
            ((0.25, 4.5, 11.0), 8.0, 4.5),
            ((0.25, 1.0, 4.0, 16.0), 4.0, 4.0),
        ):
            for cls in (MultiResWholeSlideImage, MyWholeSlideImage):
                with self.subTest(levels=levels, asked=asked, cls=cls.__name__), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    image, reads = slide(cls, *levels)
                    segmentor = Segmentor()
                    mask, scale = image.segment_tissue(segmentor, spacing=asked)
                    size = (round(WIDTH * 0.25 / read), round(HEIGHT * 0.25 / read))
                    self.assertEqual(reads, [(0, 0, *size, read)])

                    ratio = asked / 0.25
                    seen = segmentor.image
                    self.assertEqual((seen.dtype, seen.shape), (np.uint8, (HEIGHT / ratio, WIDTH / ratio, 3)))
                    left, top, right, bottom = (int(edge / ratio) for edge in BOX)
                    # Two pixels from an edge the image is flat; colours keep their order.
                    self.assertTrue((seen[top + 2 : bottom - 2, left + 2 : right - 2] == (220, 210, 200)).all())
                    self.assertTrue((seen[: top - 2] == (20, 30, 40)).all())

                    rows, columns = np.nonzero(mask)
                    x_scale, y_scale = scale
                    self.assertEqual(scale, (ratio, ratio))
                    found = (columns.min() * x_scale, rows.min() * y_scale,
                             (columns.max() + 1) * x_scale, (rows.max() + 1) * y_scale)
                    np.testing.assert_allclose(found, BOX, atol=ratio)

    def test_default_spacing(self) -> None:
        image, _ = slide(MultiResWholeSlideImage, 0.25, 4.0)
        self.assertEqual(image.segment_tissue(Segmentor())[1], (32, 32))

    def test_scale_follows_the_rounded_mask_size(self) -> None:
        image, _ = slide(MultiResWholeSlideImage, 0.25, 4.0)
        segmentor = Segmentor()
        mask, scale = image.segment_tissue(segmentor, spacing=7.0)
        self.assertEqual(mask.shape, (229, 457))  # 228.6 x 457.1
        self.assertEqual(scale, (WIDTH / 457, HEIGHT / 229))
        level = image.get_slide(4.0)
        np.testing.assert_array_equal(segmentor.image, cv2.resize(level, (457, 229), interpolation=cv2.INTER_CUBIC))

    def test_slide_without_a_fine_level_is_rejected(self) -> None:
        image, reads = slide(MultiResWholeSlideImage, 12.0, 24.0)
        with self.assertRaisesRegex(ValueError, "no level at 8.0 or finer"):
            image.segment_tissue(Segmentor())
        self.assertEqual(reads, [])


if __name__ == "__main__":
    unittest.main()

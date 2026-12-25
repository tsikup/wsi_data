"""The training recipe of get_augmentor: transforms, rates, strengths, background and geometry.

Tiles are synthetic. Limits of the noise strength were measured with albumentations 1.3.1.
"""
import itertools
import random
import unittest

import numpy as np

from wsi_data.augmentations import get_augmentor

RESIZE, PAD = ("LongestMaxSize", 1.0), ("ReplaceBackgroundColor", 1.0)
FLIPS = [("HorizontalFlip", 0.5), ("VerticalFlip", 0.5), ("RandomRotate90", 0.5)]
LIGHT = ("RandomBrightnessContrast", 0.3)
OPTIONS = {
    "affine": ("Affine", 0.15),
    "hsv": ("HueSaturationValue", 0.3),
    "sharpen": ("Sharpen", 0.3),
    "noise": ("GaussNoise", 0.3),
}
ALL = dict.fromkeys(OPTIONS, True)
SHIFTED = {"x": (0.1, 0.1), "y": (0.1, 0.1)}  # always 10% right and down
BOTH = {"context": "image", "context_mask": "mask"}
SIZE = 40


def recipe(transform) -> list[tuple[str, float]]:
    return [(type(t).__name__, t.p) for t in transform.transforms]


def member(transform, name: str):
    (found,) = [t for t in transform.transforms if type(t).__name__ == name]
    return found


def force(transform, *names: str):
    """Always apply the named training transforms and none of the others."""
    for t in transform.transforms:
        if type(t).__name__ not in (RESIZE[0], PAD[0]):
            t.p = float(type(t).__name__ in names)
    for name in names:
        member(transform, name)
    return transform


def brighten(transform, amount: float, *names: str):
    light = member(force(transform, LIGHT[0], *names), LIGHT[0])
    light.brightness_limit, light.contrast_limit = (amount, amount), (0, 0)
    return transform


def grey(value: int, shape=(SIZE, SIZE)) -> np.ndarray:
    return np.full((*shape, 3), value, dtype=np.uint8)


def label_mask(*boxes) -> np.ndarray:
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for label, top, left, height, width in boxes:
        mask[top : top + height, left : left + width] = label
    return mask


TARGET_MASK = label_mask((2, 12, 10, 9, 5), (5, 20, 17, 6, 12))
CONTEXT_MASK = label_mask((5, 10, 14, 5, 11), (2, 18, 12, 10, 4))


def paint(mask: np.ndarray) -> np.ndarray:
    """An image that shows the labels of its mask: 0 as 200, 2 as 120, 5 as 30."""
    return np.repeat(np.choose(np.searchsorted((0, 2, 5), mask), (200, 120, 30))[..., None], 3, axis=2).astype(np.uint8)


def read(image: np.ndarray) -> np.ndarray:
    """The labels an image from paint shows."""
    levels = np.abs(image[..., :1].astype(int) - np.array([200, 120, 30]))
    return np.array([0, 2, 5])[levels.argmin(axis=2)]


def four(transform) -> dict[str, np.ndarray]:
    return transform(
        image=paint(TARGET_MASK), mask=TARGET_MASK, context=paint(CONTEXT_MASK), context_mask=CONTEXT_MASK
    )


class TestRecipe(unittest.TestCase):
    def test_transforms_and_order(self) -> None:
        for flags in itertools.product((False, True), repeat=4):
            on = dict(zip(OPTIONS, flags))
            for replace in (True, False):
                start = [RESIZE] + [PAD] * replace
                expected = start + FLIPS + [OPTIONS["affine"]] * on["affine"] + [LIGHT]
                expected += [OPTIONS[name] for name in ("hsv", "sharpen", "noise") if on[name]]
                with self.subTest(replace=replace, **on):
                    self.assertEqual(recipe(get_augmentor(8, replace_background=replace, **on)), expected)
                    for other in ({"split": "val"}, {"split": "test"}, {"enable_augmentation": False}):
                        self.assertEqual(recipe(get_augmentor(8, replace_background=replace, **on, **other)), start)

    def test_options_are_off_by_default(self) -> None:
        self.assertEqual(recipe(get_augmentor(8)), [RESIZE, PAD, *FLIPS, LIGHT])

    def test_parameters(self) -> None:
        transform = get_augmentor(8, constant_pad_value=(1, 2, 3), **ALL)
        light, affine = member(transform, LIGHT[0]), member(transform, "Affine")
        self.assertEqual((light.brightness_limit, light.contrast_limit), ((-0.2, 0.2), (-0.2, 0.2)))
        self.assertEqual(affine.scale, {"x": (0.9, 1.1), "y": (0.9, 1.1)})
        self.assertEqual(affine.translate_percent, {"x": (-0.1, 0.1), "y": (-0.1, 0.1)})
        self.assertEqual((affine.rotate, affine.shear), ((-30, 30), {"x": (-9, 9), "y": (-9, 9)}))
        self.assertEqual((tuple(affine.fill), affine.fill_mask), ((1, 2, 3), 0))
        hsv = member(transform, "HueSaturationValue")
        self.assertEqual((hsv.hue_shift_limit, hsv.sat_shift_limit, hsv.val_shift_limit), ((-10, 10), (-10, 10), (0, 0)))
        self.assertEqual(member(transform, "Sharpen").alpha, (0.0, 0.5))
        np.testing.assert_allclose(member(transform, "GaussNoise").std_range, np.sqrt([10, 50]) / 255, rtol=1e-12)
        self.assertEqual(member(transform, "LongestMaxSize").max_size, 8)

    def test_rates(self) -> None:
        random.seed(0)
        transform = get_augmentor(8, **ALL)
        applied = {name: [] for name, _ in recipe(transform)}

        def recorder(seen, original):
            def record(*args, **kwargs):
                seen.append(original(*args, **kwargs))
                return seen[-1]

            return record

        for t in transform.transforms:
            t.should_apply = recorder(applied[type(t).__name__], t.should_apply)
        for _ in range(6000):
            transform(image=grey(90, (8, 8)))
        for name, rate in [RESIZE, PAD, *FLIPS, LIGHT, *OPTIONS.values()]:
            with self.subTest(name):
                self.assertEqual(len(applied[name]), 6000)
                self.assertAlmostEqual(np.mean(applied[name]), rate, delta=0.03 if rate < 1 else 0)


class TestStrength(unittest.TestCase):
    def test_noise_has_the_legacy_limits(self) -> None:
        random.seed(0)
        transform = force(get_augmentor(64, noise=True), "GaussNoise")
        found = [float((transform(image=grey(128, (64, 64)))["image"].astype(float) - 128).std()) for _ in range(300)]
        # sqrt(10) to sqrt(50) grey levels, less a little for rounding down; the albumentations 2 default gives 50 to 86.
        self.assertTrue(2.7 < min(found) < 3.7, min(found))
        self.assertTrue(6.3 < max(found) < 7.4, max(found))

    def test_brightness_and_contrast(self) -> None:
        random.seed(0)
        transform = force(get_augmentor(8), LIGHT[0])
        found = [int(transform(image=grey(100, (8, 8)))["image"][0, 0, 0]) for _ in range(500)]
        self.assertTrue(29 <= min(found) < 45 and 155 < max(found) <= 171, (min(found), max(found)))


class TestBackground(unittest.TestCase):
    def tile(self) -> np.ndarray:
        return np.concatenate([grey(value, (2, 8)) for value in (0, 10, 30, 50)])

    def test_dark_tissue_stays_dark_and_padding_is_replaced(self) -> None:
        for amount, expected in ((-0.2, (179, 0, 0, 0)), (0.2, (255, 61, 81, 101))):
            with self.subTest(amount):
                rows = brighten(get_augmentor(8), amount)(image=self.tile())["image"][::2, 0, 0]
                np.testing.assert_allclose(rows.astype(int), expected, atol=1)

    def test_without_replacement_black_stays(self) -> None:
        out = force(get_augmentor(8, replace_background=False))(image=self.tile())["image"]
        np.testing.assert_array_equal(out, self.tile())

    def test_rgb_pad_colour(self) -> None:
        out = force(get_augmentor(8, constant_pad_value=(1, 2, 3)))(image=self.tile())["image"]
        self.assertEqual(out[0, 0].tolist(), [1, 2, 3])
        np.testing.assert_array_equal(out[2:], self.tile()[2:])


class TestGeometry(unittest.TestCase):
    def test_rectangular_tiles_are_resized(self) -> None:
        def source(length: int, size: int) -> np.ndarray:
            return (np.arange(size) + 0.5) * length / size - 0.5  # pixel centres

        def linear(image: np.ndarray, shape) -> np.ndarray:
            image = image.astype(float)
            for axis, size in enumerate(shape):
                at = source(image.shape[axis], size).clip(0, image.shape[axis] - 1)
                low = np.floor(at).astype(int)
                high = (low + 1).clip(max=image.shape[axis] - 1)
                part = (at - low).reshape([-1 if a == axis else 1 for a in range(3)])
                image = image.take(low, axis) * (1 - part) + image.take(high, axis) * part
            return image

        def nearest(mask: np.ndarray, shape) -> np.ndarray:
            rows, cols = (np.arange(size) * length // size for length, size in zip(mask.shape, shape))
            return mask[np.ix_(rows, cols)]

        rng = np.random.default_rng(0)
        settings = ({"split": "train", **ALL}, {"split": "val"}, {"split": "test"}, {"enable_augmentation": False})
        for shape, expected in (((100, 70), (SIZE, 28)), ((70, 100), (28, SIZE)), ((20, 30), (27, SIZE)), ((SIZE, 10), (SIZE, 10))):
            images = [rng.integers(20, 240, (*shape, 3), dtype=np.uint8) for _ in range(2)]
            masks = [rng.choice(np.array([0, 2, 5], dtype=np.uint8), shape) for _ in range(2)]
            for setting in settings:
                with self.subTest(shape=shape, **setting):
                    transform = get_augmentor(SIZE, additional_targets=BOTH, **setting)
                    transform = force(transform) if setting.get("split") == "train" else transform
                    out = transform(image=images[0], mask=masks[0], context=images[1], context_mask=masks[1])
                    for key, image in (("image", images[0]), ("context", images[1])):
                        self.assertEqual(out[key].shape, (*expected, 3))
                        # OpenCV rounds its weights, hence one grey level.
                        np.testing.assert_allclose(out[key].astype(float), linear(image, expected), atol=1)
                    for key, mask in (("mask", masks[0]), ("context_mask", masks[1])):
                        np.testing.assert_array_equal(out[key], nearest(mask, expected))

    def check(self, out: dict, move) -> None:
        for image, mask, source in (("image", "mask", TARGET_MASK), ("context", "context_mask", CONTEXT_MASK)):
            np.testing.assert_array_equal(out[mask], move(source))
            np.testing.assert_array_equal(out[image], paint(move(source)))

    def test_flips_move_everything(self) -> None:
        for name, move in (("HorizontalFlip", np.fliplr), ("VerticalFlip", np.flipud)):
            with self.subTest(name):
                self.check(four(force(get_augmentor(SIZE, additional_targets=BOTH), name)), move)

    def test_rotation_moves_everything(self) -> None:
        random.seed(0)
        transform = force(get_augmentor(SIZE, additional_targets=BOTH), "RandomRotate90")
        turns = set()
        for _ in range(40):
            out = four(transform)
            (turn,) = [k for k in range(4) if np.array_equal(out["mask"], np.rot90(TARGET_MASK, k))]
            self.check(out, lambda mask, k=turn: np.rot90(mask, k))
            turns.add(turn)
        self.assertEqual(turns, {0, 1, 2, 3})

    def test_affine_moves_everything(self) -> None:
        def move(mask: np.ndarray, angle: float, scale: float, shift: float) -> np.ndarray:
            """Rotate counter-clockwise and scale about the centre, then shift right and down, with nearest neighbours."""
            centre, turn = (SIZE - 1) / 2, np.deg2rad(angle)
            y, x = np.mgrid[:SIZE, :SIZE] - centre - shift
            from_x = (np.cos(turn) * x - np.sin(turn) * y) / scale + centre
            from_y = (np.cos(turn) * y + np.sin(turn) * x) / scale + centre
            row, col = np.rint(from_y).astype(int), np.rint(from_x).astype(int)
            inside = (row >= 0) & (row < SIZE) & (col >= 0) & (col < SIZE)
            return np.where(inside, mask[row.clip(0, SIZE - 1), col.clip(0, SIZE - 1)], 0)

        for angle, scale in ((0, 1.0), (30, 1.0), (-30, 0.9), (20, 1.1)):
            with self.subTest(angle=angle, scale=scale):
                transform = force(get_augmentor(SIZE, affine=True, additional_targets=BOTH), "Affine")
                affine = member(transform, "Affine")
                affine.rotate, affine.shear = (angle, angle), {"x": (0, 0), "y": (0, 0)}
                affine.scale = {"x": (scale, scale), "y": (scale, scale)}
                affine.translate_percent = SHIFTED
                out = four(transform)
                for image, mask, source in (("image", "mask", TARGET_MASK), ("context", "context_mask", CONTEXT_MASK)):
                    expected = move(source, angle, scale, 0.1 * SIZE)
                    self.assertEqual(np.unique(expected).tolist(), [0, 2, 5])
                    self.assertGreater((expected != source).sum(), 50)
                    np.testing.assert_array_equal(out[mask], expected)
                    # The image is interpolated, so it blends at label edges, about 60 pixels long.
                    self.assertLess((read(out[image]) != expected).sum(), 30)

    def test_affine_shifts_in_every_direction(self) -> None:
        random.seed(0)
        transform = force(get_augmentor(SIZE, affine=True), "Affine")
        dot = np.zeros((SIZE, SIZE), dtype=np.uint8)
        dot[18:22, 18:22] = 5
        shifts = []
        for _ in range(400):
            found = np.argwhere(transform(image=grey(90), mask=dot)["mask"])
            shifts.append(found.mean(axis=0) - (SIZE - 1) / 2)
        shifts = np.array(shifts)
        # 10% of 40 pixels is 4; albumentations drops the fraction, so 3 is the largest common shift.
        for largest in (-shifts.min(axis=0), shifts.max(axis=0)):
            self.assertTrue(((2.5 <= largest) & (largest <= 4)).all(), largest)
        np.testing.assert_allclose(shifts.mean(axis=0), 0, atol=0.5)
        self.assertLess(abs(np.corrcoef(shifts.T)[0, 1]), 0.2)

    def test_full_mix_keeps_images_and_masks_together(self) -> None:
        random.seed(0)
        transform = get_augmentor(SIZE, affine=True, additional_targets=BOTH)
        for t in transform.transforms:
            t.p = max(t.p, 0.5)
        moved = 0
        for _ in range(200):
            out = four(transform)
            for image, mask in (("image", "mask"), ("context", "context_mask")):
                self.assertLessEqual(set(np.unique(out[mask])), {0, 2, 5})
                shown = {label: np.median(out[image][out[mask] == label]) for label in np.unique(out[mask])}
                nearest = np.abs(out[image][..., :1].astype(float) - np.array(list(shown.values()))).argmin(axis=2)
                self.assertLess((np.array(list(shown))[nearest] != out[mask]).mean(), 0.06)
            moved += not np.array_equal(out["mask"], TARGET_MASK)
        self.assertGreater(moved, 150)

    def test_affine_border(self) -> None:
        for settings, plain, bright in (
            ({"constant_pad_value": (200, 180, 160)}, [200, 180, 160], [251, 231, 211]),
            ({"constant_pad_value": 230}, [230] * 3, [255] * 3),
            ({"replace_background": False}, [0] * 3, [51] * 3),
        ):
            with self.subTest(settings):
                for expected, transform in (
                    (plain, force(get_augmentor(SIZE, affine=True, **settings), "Affine")),
                    (bright, brighten(get_augmentor(SIZE, affine=True, **settings), 0.2, "Affine")),
                ):
                    affine = member(transform, "Affine")
                    affine.translate_percent = SHIFTED  # uncovers the top left corner
                    # Random values of these can move the image back over that corner.
                    affine.rotate, affine.scale, affine.shear = (0, 0), dict(x=(1, 1), y=(1, 1)), dict(x=(0, 0), y=(0, 0))
                    out = transform(image=grey(90), mask=np.full((SIZE, SIZE), 5, np.uint8))
                    np.testing.assert_allclose(out["image"][0, 0].astype(int), expected, atol=1)
                    self.assertEqual(out["mask"][0, 0], 0)

    def test_appearance_leaves_masks_alone(self) -> None:
        names = (LIGHT[0], "HueSaturationValue", "Sharpen", "GaussNoise")
        image = np.random.default_rng(0).integers(1, 255, (SIZE, SIZE, 3), dtype=np.uint8)
        for name in names:
            with self.subTest(name):
                random.seed(0)
                transform = force(get_augmentor(SIZE, additional_targets=BOTH, **ALL), name)
                out = transform(image=image, mask=TARGET_MASK, context=image, context_mask=CONTEXT_MASK)
                np.testing.assert_array_equal(out["mask"], TARGET_MASK)
                np.testing.assert_array_equal(out["context_mask"], CONTEXT_MASK)
                self.assertFalse(np.array_equal(out["image"], image))
                self.assertFalse(np.array_equal(out["context"], image))


if __name__ == "__main__":
    unittest.main()

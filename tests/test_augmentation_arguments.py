"""Arguments of get_augmentor and ReplaceBackgroundColor: old calls fail, p decides alone."""
import copy
import itertools
import pickle
import unittest

import albumentations as A
import numpy as np

from wsi_data.augmentations import ReplaceBackgroundColor, get_augmentor


def tile() -> np.ndarray:
    image = np.full((8, 8, 3), 90, dtype=np.uint8)
    image[:2] = 0
    return image


def names(transform) -> list[str]:
    return [type(t).__name__ for t in transform.transforms]


class TestGetAugmentor(unittest.TestCase):
    def test_old_keyword_is_rejected(self) -> None:
        for value in (True, False):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "enable_stain_augmentation"):
                get_augmentor(enable_stain_augmentation=value)

    def test_only_patch_size_is_positional(self) -> None:
        old_call = (8, True, True, True, 230, "val", None)
        for count in range(2, len(old_call) + 1):
            with self.subTest(count=count), self.assertRaisesRegex(TypeError, "positional"):
                get_augmentor(*old_call[:count])
        self.assertEqual(get_augmentor(8, split="val")(image=tile())["image"].shape, (8, 8, 3))

    def test_hsv_switches_the_stain_augmentation_only(self) -> None:
        def nested(transform) -> list[list[str]]:
            return [names(t) if hasattr(t, "transforms") else [type(t).__name__] for t in transform.transforms]

        with_hsv, without = nested(get_augmentor(8, hsv=True)), nested(get_augmentor(8, hsv=False))
        self.assertEqual(nested(get_augmentor(8)), with_hsv)
        with_hsv.remove(["HueSaturationValue"])
        self.assertEqual(with_hsv, without)


class TestReplaceBackgroundColor(unittest.TestCase):
    def test_always_apply_is_rejected(self) -> None:
        for value in (True, False):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "always_apply"):
                ReplaceBackgroundColor(0, 230, always_apply=value)

    def test_old_positional_calls_are_rejected(self) -> None:
        for args in ((0, 230, True, True), (0, 230, True, False), (0, 230, True, True, 1.0), (0, 230, True, False, 0.5)):
            with self.subTest(args=args), self.assertRaisesRegex(TypeError, "positional"):
                ReplaceBackgroundColor(*args)

    def test_p_decides(self) -> None:
        replaced = tile()
        replaced[:2] = 230
        never, always = ReplaceBackgroundColor(0, 230, p=0), ReplaceBackgroundColor(0, 230, p=1)
        default, half = ReplaceBackgroundColor(0, 230), ReplaceBackgroundColor(0, 230, p=0.5)
        half.set_random_seed(0)
        applied = 0
        for _ in range(400):
            np.testing.assert_array_equal(never(image=tile())["image"], tile())
            np.testing.assert_array_equal(always(image=tile())["image"], replaced)
            np.testing.assert_array_equal(default(image=tile())["image"], replaced)
            applied += int(half(image=tile())["image"][0, 0, 0] == 230)
        self.assertTrue(160 <= applied <= 240, applied)

    def test_copies_and_saved_transforms_keep_p(self) -> None:
        rebuild = {
            "to_dict": lambda t: A.from_dict(A.to_dict(t)),
            "copy": copy.copy,
            "deepcopy": copy.deepcopy,
            "pickle": lambda t: pickle.loads(pickle.dumps(t)),
        }
        for (name, make), p in itertools.product(rebuild.items(), (0, 0.25, 1)):
            with self.subTest(name=name, p=p):
                made = make(ReplaceBackgroundColor(0, (1, 2, 3), p=p))
                self.assertEqual((made.p, made.old_color, made.new_color), (p, [0, 0, 0], [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()

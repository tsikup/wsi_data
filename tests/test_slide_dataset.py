"""Transforms and rejected tiles in Single_WSI_Dataset, on synthetic tiles."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import warnings

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from torchvision import transforms as T

from test_slide_masks import AllAnnotations, LabelSlide, shown_labels
from tile_cases import tissue
from wsi_data.augmentations import get_augmentor
from wsi_data.datasets.wsi_datasets import Single_WSI_Dataset
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

SIZE = 32
BOTH = {"context": "image", "context_mask": "mask"}
SPACINGS = {"target": 0.5, "context": 2.0}


def label_map(seed: int) -> np.ndarray:
    """Labels 0, 2 and 5 in random 2x2 blocks: no symmetry, and halving it by any method keeps every block."""
    return np.random.default_rng(seed).choice(np.array([0, 2, 5], np.uint8), (SIZE // 2,) * 2).repeat(2, 0).repeat(2, 1)


def tile_of(mask: np.ndarray) -> np.ndarray:
    """An image that shows the labels: channel 0 is 40 times the label."""
    return np.stack([mask * 40, 255 - mask * 40, np.full_like(mask, 128)], axis=-1)


MASKS = {"target": label_map(1), "context": label_map(2)}


class FakeFile:
    """A slide file whose slide returns the given tiles and masks for every position."""

    path = Path("synthetic.svs")

    def __init__(self, tiles: dict, masks: dict, multires: bool) -> None:
        self.tiles, self.masks, self.multires = tiles, masks, multires

    def open(self):
        return self

    def get_data(self, with_mask, **kwargs):
        copies = [{key: value.copy() for key, value in part.items()} for part in (self.tiles, self.masks)]
        if not self.multires:
            copies = [part["target"] for part in copies]
        return tuple(copies) if with_mask else copies[0]


def make(transform, multires=True, segmentation=True, tiles=None, masks=MASKS, **settings) -> Single_WSI_Dataset:
    tiles = tiles or {key: tile_of(mask) for key, mask in masks.items()}
    return Single_WSI_Dataset(
        FakeFile(tiles, masks, multires),
        [SimpleNamespace(center=(500, 480))],
        tile_size=SIZE,
        spacing=dict(SPACINGS) if multires else 0.5,
        transform=transform,
        segmentation=segmentation,
        **settings,
    )


def orientations(array: np.ndarray) -> list:
    """The eight results that flips, quarter turns and transposes can give."""
    return [np.rot90(side, k) for side in (array, array[:, ::-1]) for k in range(4)]


def compose(*transforms, seed=None, targets=BOTH) -> A.Compose:
    return A.Compose(list(transforms), additional_targets=targets, seed=seed)


class TestTransforms(unittest.TestCase):
    def check(self, transform, expected) -> None:
        """expected: a NumPy function giving the transformed image or mask."""
        for multires in (True, False):
            for segmentation in (True, False):
                with self.subTest(multires=multires, segmentation=segmentation):
                    item = make(transform, multires, segmentation)[0]
                    self.assertEqual(list(item), ["target", "context"] if multires else ["target"])
                    for key, tile in item.items():
                        np.testing.assert_array_equal(tile["img_array"], expected(tile_of(MASKS[key])))
                        self.assertEqual("mask_array" in tile, segmentation)
                        if segmentation:
                            np.testing.assert_array_equal(tile["mask_array"], expected(MASKS[key]))

    def test_no_transform(self) -> None:
        self.check(None, lambda array: array)

    def test_horizontal_flip(self) -> None:
        self.check(compose(A.HorizontalFlip(p=1)), lambda array: array[:, ::-1])

    def test_vertical_flip(self) -> None:
        self.check(compose(A.VerticalFlip(p=1)), lambda array: array[::-1])

    def test_transpose(self) -> None:
        self.check(compose(A.Transpose(p=1)), lambda array: array.swapaxes(0, 1))

    def test_resize_keeps_labels(self) -> None:
        self.check(compose(A.Resize(SIZE // 2, SIZE // 2, p=1)), lambda array: array[::2, ::2])

    def test_resize_does_not_mix_labels(self) -> None:
        # Labels change at every pixel, so averaging would give other values.
        rng = np.random.default_rng(3)
        masks = {key: rng.choice(np.array([0, 2, 5], np.uint8), (SIZE, SIZE)) for key in MASKS}
        for multires in (True, False):
            item = make(compose(A.Resize(SIZE // 2, SIZE // 2, p=1)), multires, masks=masks)[0]
            for key, tile in item.items():
                np.testing.assert_array_equal(tile["mask_array"], masks[key][::2, ::2])

    def test_rotation_is_shared(self) -> None:
        turns = set()
        for seed in range(12):
            item = make(compose(A.RandomRotate90(p=1), seed=seed))[0]
            matching = [
                k
                for k in range(4)
                if all(
                    np.array_equal(item[key]["img_array"], np.rot90(tile_of(MASKS[key]), k))
                    and np.array_equal(item[key]["mask_array"], np.rot90(MASKS[key], k))
                    for key in MASKS
                )
            ]
            self.assertEqual(len(matching), 1, seed)
            turns.update(matching)
        self.assertGreater(len(turns - {0}), 1)

    def test_brightness_leaves_masks(self) -> None:
        brighter = A.RandomBrightnessContrast(brightness_limit=(0.2, 0.2), contrast_limit=(0, 0), p=1)
        for multires in (True, False):
            for key, tile in make(compose(brighter), multires)[0].items():
                self.assertGreater(tile["img_array"].mean(), tile_of(MASKS[key]).mean())
                np.testing.assert_array_equal(tile["mask_array"], MASKS[key])

    def test_random_mixes_keep_images_and_masks_together(self) -> None:
        moved = 0
        for seed in range(40):
            mix = (A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5), A.Transpose(p=0.5))
            for multires in (True, False):
                item = make(compose(*mix, seed=seed), multires)[0]
                shared = set(range(8))
                for key, tile in item.items():
                    np.testing.assert_array_equal(tile["img_array"], tile_of(tile["mask_array"]))
                    found = [np.array_equal(tile["mask_array"], option) for option in orientations(MASKS[key])]
                    shared &= {i for i, same in enumerate(found) if same}
                    moved += not found[0]
                self.assertEqual(len(shared), 1, f"seed {seed}: target and context moved differently")
        # Of 120. A seeded albumentations 2.0.8 pipeline tends to apply all its transforms or none.
        self.assertGreater(moved, 40)

    def test_other_compositions(self) -> None:
        flip, turn = (lambda: A.HorizontalFlip(p=1)), (lambda: A.Transpose(p=1))
        both = lambda array: array[:, ::-1].swapaxes(0, 1)  # noqa: E731
        self.check(compose(A.Sequential([flip(), turn()], p=1)), both)
        self.check(compose(A.Compose([flip(), turn()])), both)
        self.check(compose(A.OneOf([flip()], p=1), turn()), both)
        self.check(A.ReplayCompose([flip(), turn()], additional_targets=BOTH), both)
        for multires in (True, False):
            for key, tile in make(compose(flip(), ToTensorV2()), multires)[0].items():
                self.assertEqual(tuple(tile["img_array"].shape), (3, SIZE, SIZE))
                np.testing.assert_array_equal(tile["img_array"].permute(1, 2, 0), tile_of(MASKS[key])[:, ::-1])
                np.testing.assert_array_equal(tile["mask_array"], MASKS[key][:, ::-1])

    def test_flip_on_a_slide_read(self) -> None:
        # Through the real slide classes: flipped tiles and masks equal the flipped unflipped ones.
        for cls, spacing in ((MultiResWholeSlideImage, dict(SPACINGS)), (MyWholeSlideImage, 0.5)):
            items = []
            for transform in (None, compose(A.HorizontalFlip(p=1))):
                slide = cls("synthetic", backend=LabelSlide)
                slide.annotation = AllAnnotations()
                file = SimpleNamespace(path=Path("synthetic"), open=lambda slide=slide: slide)
                centre = [SimpleNamespace(center=(540, 520))]
                items.append(
                    Single_WSI_Dataset(file, centre, 64, spacing, transform=transform, segmentation=True)[0]
                )
            for key in items[0]:
                for field in ("img_array", "mask_array"):
                    np.testing.assert_array_equal(items[1][key][field], items[0][key][field][:, ::-1])
                self.assertEqual(set(np.unique(items[1][key]["mask_array"])), {0, 2, 5})
                self.assertLess((shown_labels(items[1][key]["img_array"]) != items[1][key]["mask_array"]).mean(), 0.05)

    def test_package_augmentations_run(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for split in ("train", "val"):
                transform = get_augmentor(patch_size=SIZE, split=split, additional_targets=BOTH)
                for multires in (True, False):
                    dataset = make(transform, multires)
                    for _ in range(20):
                        for tile in dataset[0].values():
                            self.assertEqual(tile["img_array"].shape, (SIZE, SIZE, 3))
                            self.assertEqual(tile["mask_array"].shape, (SIZE, SIZE))
                            self.assertLessEqual(set(np.unique(tile["mask_array"]).tolist()), {0, 2, 5})


class TestTransformChecks(unittest.TestCase):
    def test_undeclared_inputs_are_rejected(self) -> None:
        for targets, segmentation in (
            (None, False),
            (None, True),
            ({"context": "image"}, True),
            ({"context_mask": "mask"}, True),
            ({"context": "mask"}, False),
            ({"context": "image", "context_mask": "image"}, True),
        ):
            with self.subTest(targets=targets, segmentation=segmentation):
                with self.assertRaisesRegex(ValueError, "additional_targets"):
                    make(compose(A.HorizontalFlip(p=1), targets=targets), segmentation=segmentation)
        make(compose(A.HorizontalFlip(p=1), targets={"context": "image"}), segmentation=False)
        make(compose(A.HorizontalFlip(p=1), targets=None), multires=False)

    def test_a_replaced_transform_is_checked(self) -> None:
        dataset = make(None)
        for transform in (compose(A.HorizontalFlip(p=1), targets=None), T.RandomHorizontalFlip(p=1)):
            with self.assertRaises(ValueError):
                dataset.transform = transform
            self.assertIsNone(dataset.transform)
        dataset.transform = compose(A.HorizontalFlip(p=1))
        np.testing.assert_array_equal(dataset[0]["context"]["mask_array"], MASKS["context"][:, ::-1])

    def test_every_other_spacing_needs_a_declaration(self) -> None:
        file = FakeFile({}, {}, True)
        for name in ("10x", "details"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"missing: .*'{name}': 'image'"):
                spacing = {**SPACINGS, name: 1.0}
                Single_WSI_Dataset(file, [], SIZE, spacing, transform=compose(A.HorizontalFlip(p=1)), segmentation=True)

    def test_reserved_spacing_names_are_rejected(self) -> None:
        file = FakeFile({}, {}, True)
        flip = compose(A.HorizontalFlip(p=1))
        for name in ("image", "mask", "target_mask", "context_mask", "foo_mask_bar"):
            for transform in (None, flip):
                for segmentation in (True, False):
                    with self.subTest(name, transform=transform is not None, segmentation=segmentation):
                        with self.assertRaisesRegex(ValueError, f"not allowed.*{name}"):
                            Single_WSI_Dataset(file, [], SIZE, {**SPACINGS, name: 1.0}, transform=transform,
                                               segmentation=segmentation)
        with self.assertRaisesRegex(ValueError, "not allowed.*image"):  # not only a missing context
            Single_WSI_Dataset(file, [], SIZE, {"target": 0.5, "image": 2.0})

    def test_other_spacing_names_are_accepted(self) -> None:
        file = FakeFile({}, {}, True)
        for name in ("10x", "images", "masks", "mask2", "graph", "details", 10):
            with self.subTest(name):
                Single_WSI_Dataset(file, [], SIZE, {**SPACINGS, name: 1.0}, segmentation=True)
        Single_WSI_Dataset(file, [], SIZE, {**SPACINGS, "mask": None}, segmentation=True)  # None is left out
        for name in ("image", "mask", "context_mask"):  # one resolution: the name is not used
            with self.subTest(name):
                self.assertEqual(Single_WSI_Dataset(file, [], SIZE, {name: 0.5}).spacing, 0.5)

    def test_other_transforms_need_one_image(self) -> None:
        flip = T.RandomHorizontalFlip(p=1)
        for multires, segmentation in ((True, False), (True, True), (False, True)):
            with self.subTest(multires=multires, segmentation=segmentation):
                with self.assertRaisesRegex(ValueError, "albumentations.Compose"):
                    make(flip, multires, segmentation)
        tile = make(lambda image: image[:, ::-1], multires=False, segmentation=False)[0]["target"]["img_array"]
        np.testing.assert_array_equal(tile, tile_of(MASKS["target"])[:, ::-1])


class TestRejectedTiles(unittest.TestCase):
    def test_transform_is_skipped_and_the_item_dropped(self) -> None:
        good = tissue(SIZE, SIZE)
        white = np.full((SIZE, SIZE, 3), 255, np.uint8)
        calls = []

        def count(image, **kwargs):
            calls.append(1)
            return image

        def item(target, context):
            transform = compose(A.Lambda(image=count, p=1))
            limits = {"target": 0.1, "context": 0.1}
            return make(transform, tiles={"target": target, "context": context}, tissue_percentage=limits)[0]

        kept = item(good, good)
        self.assertEqual(len(calls), 2)
        rejected = [item(white, good), item(good, white), item(white, white)]
        self.assertEqual(len(calls), 2)

        batch = Single_WSI_Dataset.collate_fn([rejected[0], kept, *rejected[1:], kept])
        self.assertEqual(tuple(batch["context"]["img_array"].shape), (2, SIZE, SIZE, 3))
        self.assertEqual(tuple(batch["target"]["mask_array"].shape), (2, SIZE, SIZE))
        self.assertEqual(Single_WSI_Dataset.collate_fn(rejected), [])


class TestOneSpacingOfAMultiresolutionFile(unittest.TestCase):
    def test_items_equal_the_single_resolution_file(self) -> None:
        for spacing in (0.5, {"target": 0.5}, {"target": 0.5, "context": None}):
            for segmentation in (True, False):
                items = []
                for cls in (MultiResWholeSlideImage, MyWholeSlideImage):
                    slide = cls("synthetic", backend=LabelSlide)
                    slide.annotation = AllAnnotations()
                    file = SimpleNamespace(path=Path("synthetic"), open=lambda slide=slide: slide)
                    centre = [SimpleNamespace(center=(540, 520))]
                    items.append(Single_WSI_Dataset(file, centre, 64, spacing, segmentation=segmentation)[0])
                with self.subTest(spacing=spacing, segmentation=segmentation):
                    self.assertEqual([list(item) for item in items], [["target"]] * 2)
                    self.assertEqual("mask_array" in items[0]["target"], segmentation)
                    for field, value in items[1]["target"].items():
                        np.testing.assert_array_equal(items[0]["target"][field], value)


if __name__ == "__main__":
    unittest.main()

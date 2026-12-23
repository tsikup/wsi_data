import os
import random
from typing import Dict, List, Union

import albumentations as A
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform
from wsi_data.utils import to_tuple

from he_preprocessing.imageops import replace_pixels


class _RandomCompose(A.Compose):
    """A Compose that makes new random draws in every process and in every deep copy or pickle.

    albumentations 2 pipelines carry their generators into DataLoader workers, so all workers and
    epochs would make the same draws.
    """

    _seeded_in = None  # the process in which the generators were made

    def __call__(self, *args, **kwargs):
        if self._seeded_in != os.getpid():
            # PyTorch seeds random differently in each worker it starts.
            seed = random.getrandbits(64)
            self.set_random_state(np.random.default_rng(seed), random.Random(seed))
        return super().__call__(*args, **kwargs)

    def set_random_state(self, random_generator, py_random):
        super().set_random_state(random_generator, py_random)
        self._seeded_in = os.getpid()

    def set_random_seed(self, seed):
        super().set_random_seed(seed)
        self._seeded_in = None if seed is None else os.getpid()  # None: draw a seed at the next call

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_seeded_in", None)
        return state


def get_augmentor(
    patch_size=512,
    *,
    enable_augmentation=True,
    hsv=False,
    affine=False,
    sharpen=False,
    noise=False,
    replace_background=True,
    constant_pad_value=230,
    split="train",
    additional_targets: Dict[str, str] = None,
):
    """Resize a tile, replace its black background and, for training, augment it.

    Flips and right-angle rotation (50% each) and brightness/contrast (30%) are on for training.
    hsv, sharpen, noise (30% each) and affine (15%) are optional.
    """
    assert split in ["train", "test", "val"]

    transforms = [A.LongestMaxSize(max_size=patch_size, p=1.0)]

    # Before the augmentation: brightness/contrast changes black padding, and can turn dark tissue black.
    if replace_background:
        transforms.append(
            ReplaceBackgroundColor(old_color=0, new_color=constant_pad_value, rgb=True, p=1.0)
        )

    if split != "train" or not enable_augmentation:
        return A.Compose(transforms, additional_targets=additional_targets)

    transforms += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]
    if affine:
        transforms.append(
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.1, 0.1),
                rotate=(-30, 30),
                shear=(-9, 9),
                fill=constant_pad_value if replace_background else 0,
                p=0.15,
            )
        )
    transforms.append(
        A.RandomBrightnessContrast(
            brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2), p=0.3
        )
    )
    if hsv:
        transforms.append(
            A.HueSaturationValue(
                hue_shift_limit=(-10, 10), sat_shift_limit=(-10, 10), val_shift_limit=0, p=0.3
            )
        )
    if sharpen:
        transforms.append(A.Sharpen(alpha=(0.0, 0.5), p=0.3))
    if noise:
        # The variance of 10 to 50 grey levels squared that albumentations 1 used by default.
        transforms.append(A.GaussNoise(std_range=(10**0.5 / 255, 50**0.5 / 255), p=0.3))
    return _RandomCompose(transforms, additional_targets=additional_targets)


class ReplaceBackgroundColor(ImageOnlyTransform):
    def __init__(
        self,
        old_color: Union[int, List[int]],
        new_color: Union[int, List[int]],
        rgb: bool = True,
        *,
        p=1.0,
    ):
        super().__init__(p=p)
        self.old_color = to_tuple(old_color, shape=3 if rgb else 2)
        self.new_color = to_tuple(new_color, shape=3 if rgb else 2)

    def get_transform_init_args_names(self):
        return "old_color", "new_color"

    def apply(self, img, **params):
        return np.array(
            replace_pixels(img, old_color=self.old_color, new_color=self.new_color)
        ).astype(np.uint8)

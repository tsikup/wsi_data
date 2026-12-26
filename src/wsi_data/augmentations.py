"""Random changes of tiles for training, such as flips, rotations and changes of brightness and colour."""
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
    """
    Resize a tile, replace its black background and, for training, augment it.

    Flips and right-angle rotation (50% each) and brightness/contrast (30%) are on for training. A quarter of the
    rotations are by 0 degrees.
    hsv, sharpen, noise (30% each) and affine (15%) are optional.

    :param patch_size: length of the longest side of the result, in pixels; the other side keeps the proportions
    :param enable_augmentation: if False, make no random changes, also for training
    :param hsv: also change hue and saturation
    :param affine: also scale, rotate up to 30 degrees, shear, and shift up to 10%
    :param sharpen: also sharpen
    :param noise: also add noise with a standard deviation of 3 to 7 grey levels
    :param replace_background: replace completely black pixels by constant_pad_value
    :param constant_pad_value: the new grey level (0 to 255) of the background, also for the borders that affine
        makes. With replace_background=False these borders are 0. Later changes, such as brightness, can change these
        values. In masks the borders are always 0.
    :param split: "train", "val" or "test". Only "train" makes random changes.
    :param additional_targets: names of further images and masks to change together with the main ones, for example
        {"context": "image", "context_mask": "mask"}
    :return: an albumentations Compose for uint8 RGB images (H,W,3) and masks. Call it with image=..., and optionally
        mask=... and the names in additional_targets; it returns a dictionary with the same names.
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
    """
    An albumentations transform that replaces one exact colour, such as black, by another one. Masks do not
    change. `get_augmentor` uses it for the black background; add it to a Compose of your own to do the same.
    """

    def __init__(
        self,
        old_color: Union[int, List[int]],
        new_color: Union[int, List[int]],
        rgb: bool = True,
        *,
        p=1.0,
    ):
        """
        :param old_color: colour to replace: one number for all channels, or a list with a value for each channel
        :param new_color: the new colour, in the same form
        :param rgb: True for images with three channels, False for two. Only used for a colour given as one number.
        :param p: probability to apply the transform
        """
        super().__init__(p=p)
        self.old_color = to_tuple(old_color, shape=3 if rgb else 2)
        self.new_color = to_tuple(new_color, shape=3 if rgb else 2)

    def get_transform_init_args_names(self):
        """Names of the arguments that albumentations shows and saves for this transform."""
        return "old_color", "new_color"

    def apply(self, img, **params):
        """
        Replace the colour in one image. albumentations calls this method.

        :param img: image with the channels last (H,W,C)
        :param params: values from albumentations, not used
        :return: a changed copy, as uint8
        """
        return np.array(
            replace_pixels(img, old_color=self.old_color, new_color=self.new_color)
        ).astype(np.uint8)

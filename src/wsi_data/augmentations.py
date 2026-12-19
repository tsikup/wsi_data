from typing import Dict, List, Union

import albumentations as A
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform
from wsi_data.utils import to_tuple

from he_preprocessing.utils.image import replace_pixels


def get_augmentor(
    patch_size=512,
    enable_augmentation=True,
    enable_stain_augmentation=True,
    replace_background=True,
    constant_pad_value=230,
    split="train",
    additional_targets: Dict[str, str] = None,
):
    assert split in ["train", "test", "val"]
    PATCH_SIZE = patch_size

    transforms = []

    if enable_augmentation and split == "train":
        # Horizontal Flip
        transforms.append(A.HorizontalFlip(p=0.5))

        # Vertical Flip
        transforms.append(A.VerticalFlip(p=0.5))

        # Rotate 90
        transforms.append(A.RandomRotate90(p=0.5))

        # Transpose
        transforms.append(A.Transpose(p=0.5))

        # Brightness and Contrast
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2), p=0.3
            )
        )

        # Sharpen
        transforms.append(A.Sharpen(alpha=(0.0, 0.5), p=0.3))

        # Gaussian Noise
        transforms.append(A.GaussNoise(p=0.3))

        # # Gaussian Blur
        # # TODO: Is this relevant??? We discard blurry patches anyway
        # transforms.append(A.GaussianBlur(p=0.3))

        # Stain augmentation
        if enable_stain_augmentation:
            transforms.append(
                A.OneOf(
                    [
                        # TODO: add this augmentor https://digitalslidearchive.github.io/HistomicsTK/examples/color_normalization_and_augmentation.html#%E2%80%9CSmart%E2%80%9D-color-augmentation
                        # HSV Augmentation
                        A.HueSaturationValue(
                            hue_shift_limit=(-10, 10),
                            sat_shift_limit=(-10, 10),
                            val_shift_limit=0,
                            p=0.25,
                        ),
                    ],
                    p=0.3,
                )
            )

        # Elastic of Affine (scale, translation, rotation and shear)
        transforms.append(
            A.OneOf(
                [
                    A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
                    A.Affine(
                        scale=[0.9, 1.1],
                        translate_percent=0.1,
                        rotate=[-30, 30],
                        shear=[-9, 9],
                        p=0.3,
                    ),
                    # A.Affine(
                    #     scale=[0.8, 1.2],
                    #     translate_percent=0.2,
                    #     rotate=[-90, 90],
                    #     shear=[-0.9, 0.9],
                    #     p=0.3,
                    # ),
                ],
                p=0.3,
            )
        )

    # Ensure image size is PATCH_SIZE and apply some transforms
    transforms.append(
        A.LongestMaxSize(max_size=PATCH_SIZE, p=1.0),
    )

    # Replace black with custom color
    if replace_background:
        transforms.append(
            ReplaceBackgroundColor(
                old_color=0,
                new_color=constant_pad_value,
                rgb=True,
                always_apply=True,
                p=1.0,
            ),
        )

    # Return current split transform
    return A.Compose(transforms, additional_targets=additional_targets)


class ReplaceBackgroundColor(ImageOnlyTransform):
    def __init__(
        self,
        old_color: Union[int, List[int]],
        new_color: Union[int, List[int]],
        rgb: bool = True,
        always_apply=True,
        p=1.0,
    ):
        super(ReplaceBackgroundColor, self).__init__(always_apply, p)
        self.old_color = to_tuple(old_color, shape=3 if rgb else 2)
        self.new_color = to_tuple(new_color, shape=3 if rgb else 2)

    def get_transform_init_args_names(self):
        return "old_color", "new_color"

    def apply(self, img, **params):
        return np.array(
            replace_pixels(img, old_color=self.old_color, new_color=self.new_color)
        ).astype(np.uint8)

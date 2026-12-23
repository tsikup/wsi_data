import warnings
from copy import copy
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import cv2
import numpy as np
from numpy import ndarray
from wholeslidedata import WholeSlideAnnotation
from wholeslidedata.annotation import utils as annotation_utils
from wholeslidedata.image.backend import WholeSlideImageBackend
from wholeslidedata.image.spacings import take_closest_level
from wholeslidedata.image.wholeslideimage import WholeSlideImage
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser
from wholeslidedata.samplers.patchlabelsampler import SegmentationPatchLabelSampler

from .tile import plan_tile_at_level


class MultiResWholeSlideImage(WholeSlideImage):
    def __init__(
        self,
        path: Union[Path, str],
        backend: Union[WholeSlideImageBackend, str] = "openslide",
        annotation_path=None,
        labels=None,
    ):
        super(MultiResWholeSlideImage, self).__init__(path=path, backend=backend)

        self.annotation = None
        if annotation_path:
            assert annotation_path.endswith(
                ".geojson"
            ), "Annotation must be a geojson file."
            self._annotation_parser = QuPathAnnotationParser()
            self.annotation = WholeSlideAnnotation(
                annotation_path=annotation_path,
                labels=labels,
                parser=self._annotation_parser,
            )
        else:
            self.annotation = None

        self.mask_sampler: SegmentationPatchLabelSampler = None

    @property
    def labels(self):
        if self.annotation is not None:
            return self.annotation.labels
        return []

    @property
    def annotation_counts(self):
        return annotation_utils.get_counts_in_annotations(self.annotation.annotations)

    @property
    def annotations_per_label(self) -> Dict[str, int]:
        return annotation_utils.get_counts_in_annotations(
            self.annotation.annotations, labels=self.labels
        )

    @property
    def pixels_count(self):
        return annotation_utils.get_pixels_in_annotations(self.annotation.annotations)

    @property
    def pixels_per_label(self) -> Dict[str, int]:
        return annotation_utils.get_pixels_in_annotations(
            self.annotation.annotations, labels=self.labels
        )

    def create_mask_sampler(self):
        self.mask_sampler = SegmentationPatchLabelSampler()

    def get_thumbnail(self, spacing=8):
        spacing = self.get_real_spacing(spacing)
        downsample = self.get_downsampling_from_spacing(spacing)
        return self.get_slide(spacing=spacing), spacing, downsample

    def get_num_details(self, width: int, height: int, spacings: Dict[str, float]):
        if "details" in spacings:
            downsampling_target = self.get_downsampling_from_spacing(
                spacing=spacings["target"]
            )
            downsampling_details = self.get_downsampling_from_spacing(
                spacing=spacings["details"]
            )
            # This is the relative image size of detail patches with respect to the target resolution.
            details_width = int(
                width / (int(downsampling_target) / int(downsampling_details))
            )
            details_height = int(
                height / (int(downsampling_target) / int(downsampling_details))
            )

            assert width % details_width == 0 and height % details_height == 0, (
                "The relative size of detail patches must divide tile size "
                "perfectly. E.g. target size -> 512, then detail_size -> ["
                "256, 128, 64, ...] "
            )

            # Number of detail patches that will be extracted from the target patch at a higher resolution.
            num_details_patches = int(width // details_width) * int(
                height // details_height
            )
            # Total iterations over the x-axis to get all detail patches
            total_i = int(width / details_width)
            # Total iterations over the y-axis to get all detail patches
            total_j = int(height / details_height)

            return (
                num_details_patches,
                total_i,
                total_j,
                downsampling_target,
                downsampling_details,
            )
        return None, None, None

    def get_level_from_spacing(
        self, spacing: float, return_rescaling: bool = False
    ) -> Union[tuple[int, bool], int]:
        closest_level, rescale = self._find_level(spacing)
        if rescale:
            warnings.warn(
                f"spacing {spacing} outside margin (0.3%) for {self._spacings}, returning left bisected spacing."
            )

        if return_rescaling:
            return closest_level, rescale
        return closest_level

    def _find_level(self, spacing: float) -> tuple[int, bool]:
        """Return the level to read and whether the tile is rescaled, without a warning."""
        level = take_closest_level(self._spacings, spacing)
        rescale = bool(
            abs(self.spacings[level] - spacing)
            > spacing * WholeSlideImage.SPACING_MARGIN
        )
        if rescale and self.spacings[level] > spacing:
            level -= 1
        return max(level, 0), rescale

    def get_real_spacing(self, spacing, return_rescaling: bool = False):
        level_rescaling = self.get_level_from_spacing(
            spacing, return_rescaling=return_rescaling
        )
        if return_rescaling:
            level, rescale = level_rescaling
            return self._spacings[level], rescale
        return self._spacings[level_rescaling]

    def _read_tile(
        self, x, y, width, height, spacing, level, rescale, center, relative, with_mask
    ):
        """Read one tile, and its mask, at ``spacing``; returns ``(patch, mask or None)``."""
        plan = plan_tile_at_level(
            x,
            y,
            width,
            height,
            spacing,
            level,
            rescale,
            spacings=self._spacings,
            downsamplings=self._downsamplings,
            center=center,
            relative=relative,
        )
        size = (plan.read_width, plan.read_height)
        patch = self.get_patch(
            x, y, *size, spacing=plan.native_spacing, center=center, relative=relative
        )
        mask = None
        if with_mask:
            assert center, "Mask sampling only works with center=True"
            if self.mask_sampler is None:
                self.create_mask_sampler()
            # The annotation is in level-0 pixels; convert the centre as get_patch does.
            scale = 1
            if relative is True:
                scale = int(self._downsamplings[level])
            elif type(relative) in (float, int):
                scale = int(self._downsamplings[self._find_level(relative)[0]])
            mask = self.mask_sampler.sample(
                self.annotation,
                (x * scale, y * scale),
                size=size,
                ratio=plan.native_spacing / self._spacings[0],
            )
        if rescale:
            patch = cv2.resize(patch, (width, height))
            if with_mask:
                mask = cv2.resize(
                    mask, (width, height), interpolation=cv2.INTER_NEAREST_EXACT
                )
        return patch, mask

    def get_data(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        spacing: Dict[str, float],
        center: bool = True,
        relative: bool = False,
        with_mask: bool = False,
    ) -> Union[
        tuple[dict[Any, Union[Union[ndarray, ndarray], Any]], dict[Any, Any]],
        dict[Any, Union[Union[ndarray, ndarray], Any]],
    ]:
        """Extracts multi-resolution patches/regions from the wholeslideimage
        Args:
            x (int): x value
            y (int): y value
            width (int): width of region
            height (int): height of region
            spacing (list of float): spacing/resolution of the patch at target, context and details level
            center (bool, optional): if x,y values are centres or top left coordinated. Defaults to True.
            relative (bool, optional): if x,y values are a reference to the dimensions of the specified spacing. Defaults to False.
        Returns:
            np.ndarray: numpy patch
        """

        if not isinstance(spacing, dict):
            assert isinstance(spacing, float) or isinstance(
                spacing, int
            ), "Spacings must be a dictionary or float/int for uniresolution patches"
            spacing = {"target": spacing}

        assert isinstance(spacing, dict), "Spacings must be a dictionary"

        data = dict()
        mask = dict()
        # Check every spacing, including unread details, before reading any tile.
        levels = {
            key: self.get_level_from_spacing(value, return_rescaling=True)
            for key, value in spacing.items()
        }
        for key, value in spacing.items():
            if key == "details":
                continue
            data[key], _mask = self._read_tile(
                x, y, width, height, value, *levels[key], center, relative, with_mask
            )
            if with_mask:
                mask[key] = _mask

        if with_mask:
            return data, mask
        return data


class MyWholeSlideImage(MultiResWholeSlideImage):
    def get_data(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        spacing: float,
        center: bool = True,
        relative: bool = False,
        with_mask: bool = False,
    ) -> Union[ndarray, Tuple[ndarray, ndarray]]:
        """Extracts a patch/region from the wholeslideimage

        Args:
            x (int): x value
            y (int): y value
            width (int): width of region
            height (int): height of region
            spacing (float): spacing/resolution of the patch
            center (bool, optional): if x,y values are centres or top left coordinated. Defaults to True.
            relative (bool, optional): if x,y values are a reference to the dimensions of the specified spacing. Defaults to False.

        Returns:
            np.ndarray: numpy patch
        """

        _spacing = copy(spacing)

        if isinstance(_spacing, dict):
            _spacing = {k: v for k, v in _spacing.items() if v is not None}
            assert (
                len(_spacing) == 1
            ), "Spacings must be a dictionary with only one key, e.g. {'target': 0.5} or float or int for uniresolution patches"
            _spacing = _spacing[list(_spacing.keys())[0]]

        assert isinstance(_spacing, float) or isinstance(_spacing, int)

        _patch, _mask = self._read_tile(
            x,
            y,
            width,
            height,
            _spacing,
            *self.get_level_from_spacing(_spacing, return_rescaling=True),
            center,
            relative,
            with_mask,
        )
        if with_mask:
            return _patch, _mask
        return _patch

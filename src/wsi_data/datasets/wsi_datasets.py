from typing import Callable, Dict, List, Union

import torch
from torch.utils.data import Dataset
import albumentations as A
from wholeslidedata import WholeSlideAnnotation
from wholeslidedata.annotation.types import PolygonAnnotation as WSDPolygon
from wholeslidedata.data.files import WholeSlideAnnotationFile
from wsi_data.utils import check_resolution_names
from wsi_data.wholeslidedata.files import (
    MultiResWholeSlideImageFile,
    MyWholeSlideImageFile,
)
from wsi_data.wholeslidedata.wholeslideimage import (
    MultiResWholeSlideImage,
    MyWholeSlideImage,
)

from he_preprocessing.imageops import pad_image
from he_preprocessing.pipeline.filters import apply_filters_to_image
from he_preprocessing.tissue import is_blurry, keep_tile


class Single_WSI_Dataset(Dataset):
    """
    A PyTorch Dataset class to be used in a PyTorch DataLoader to create batches.
    This class is used to create a dataset for a single WSI based on wholeslidedata package annotations.
    """

    @staticmethod
    def collate_fn(batch):
        batch = [
            item
            for item in batch
            if item["target"]["img_array"] is not None
            and all(tile["img_array"] is not None for tile in item.values())
        ]
        if len(batch) == 0:
            return []
        return torch.utils.data.dataloader.default_collate(batch)

    def __init__(
        self,
        image_file: Union[
            MultiResWholeSlideImageFile,
            MyWholeSlideImageFile,
        ],
        annotations: List[WSDPolygon],
        tile_size: int = 512,
        spacing: Union[Dict[str, float], float] = 0.5,
        transform: Union[A.Compose, Callable, None] = None,
        filters2apply: Union[dict, None] = None,
        blurriness_threshold: Union[dict, int, None] = None,
        bluriness_mode: str = None,
        tissue_percentage: Union[dict, int, None] = None,
        constant_pad_value: int = 230,
        segmentation: bool = False,
        wsa: Union[WholeSlideAnnotation, WholeSlideAnnotationFile] = None,
    ):
        """
        :param image_file: A WholeSlideImageFile object
        :param annotations: A list of WSDPolygon objects
        :param spacing: One spacing, or several by name. Several must include "target" and "context"; others can be added,
            for example "10x". The names "image", "mask" and names containing "_mask" raise ValueError. If
            tissue_percentage or blurriness_threshold is set, it needs a value for every name.
        :param transform: An albumentations Compose, applied to all images and masks of a tile together.
            With several resolutions it must declare the others, for example
            additional_targets={"context": "image", "context_mask": "mask"} (masks only for segmentation).
            One resolution without masks also accepts any function of the image. A transform that moves pixels
            must support masks: SelectiveChannelTransform, or a custom one for images only, leaves them in place.
        """
        assert bluriness_mode in [
            "masked",
            "normalized",
            None,
        ], "Invalid bluriness mode. Valid options are `None`, `masked` and `normalized`."

        self.image_name = image_file.path.stem
        self.annotations = [ann.center for ann in annotations]
        self.dataset_size = len(annotations)
        self.image_file = image_file
        self.wsi: Union[MyWholeSlideImage, MultiResWholeSlideImage] = None
        self.wsa: Union[WholeSlideAnnotation, WholeSlideAnnotationFile] = wsa
        self.tile_size = tile_size

        if isinstance(spacing, dict):
            _spacing = {k: v for k, v in spacing.items() if v is not None}
            assert len(_spacing) > 0
            if len(_spacing) == 1:
                _spacing = _spacing[list(_spacing.keys())[0]]
            self.spacing = _spacing
        else:
            self.spacing = spacing

        self.multires = isinstance(self.spacing, dict)

        self.filters2apply = filters2apply
        self.blurriness_threshold = blurriness_threshold
        self.bluriness_mode = bluriness_mode
        self.tissue_percentage = tissue_percentage
        self.constant_pad_value = constant_pad_value
        self.segmentation = segmentation

        self.assert_validity()
        self.transform = transform

    def __len__(self):
        return self.dataset_size

    def assert_validity(self):
        if self.multires:
            assert isinstance(
                self.spacing, dict
            ), "Multiresolution spacing is required to be a dictionary."
            check_resolution_names(self.spacing)
            assert "target" in self.spacing.keys(), "Target spacing is required."
            assert "context" in self.spacing.keys(), "Context spacing is required."

            if self.blurriness_threshold is not None:
                assert isinstance(
                    self.blurriness_threshold, dict
                ), "Multiresolution blurriness is required to be a dictionary."
                assert (
                    "target" in self.blurriness_threshold.keys()
                ), "Target blurriness is required."
                assert (
                    "context" in self.blurriness_threshold.keys()
                ), "Context blurriness is required."
        else:
            assert isinstance(
                self.spacing, float
            ), "Only one spacing is allowed for Uniresolution-WSI."

            if self.blurriness_threshold is not None:
                assert isinstance(
                    self.blurriness_threshold, int
                ), "Blurriness threshold is required to be an integer for Uniresolution-WSI."

    @property
    def transform(self):
        return self._transform

    @transform.setter
    def transform(self, transform):
        self._check_transform(transform)
        self._transform = transform

    def _check_transform(self, transform):
        """Raise if some images or masks of a tile would not go through the transform."""
        if transform is None or not (self.multires or self.segmentation):
            return
        if not isinstance(transform, A.Compose):
            raise ValueError(
                "Several resolutions or masks need an albumentations.Compose transform, "
                "so that all images and masks are changed together."
            )
        if not self.multires:
            return
        needed = {}
        for key in self.spacing:
            if key == "target":  # the main input
                continue
            needed[key] = "image"
            if self.segmentation:
                needed[f"{key}_mask"] = "mask"
        declared = transform.additional_targets or {}
        missing = {k: v for k, v in needed.items() if declared.get(k) != v}
        if missing:
            raise ValueError(
                f"The transform would skip some inputs. Create it with additional_targets={needed}; "
                f"missing: {missing}."
            )

    def get_item(self, i):
        return self.__getitem__(i)

    def _preprocess(self, patch, blurriness_threshold=None, tissue_percentage=None):
        """Apply preprocessing to the patch."""
        patch = pad_image(
            patch,
            self.tile_size,
            value=self.constant_pad_value,
        )

        if tissue_percentage is not None:
            if not keep_tile(
                patch,
                self.tile_size,
                tissue_threshold=tissue_percentage,
                pad=True,
            ):
                return None

        if blurriness_threshold is not None and is_blurry(
            patch,
            threshold=blurriness_threshold,
            normalize=self.bluriness_mode == "normalized",
            masked=self.bluriness_mode == "masked",
        ):
            return None

        if self.filters2apply is not None:
            patch = apply_filters_to_image(
                patch,
                roi_f=None,
                slide=self.image_name,
                filters2apply=self.filters2apply,
            )

        if self.transform is not None:
            if isinstance(self.transform, A.Compose):
                pass
            else:
                patch = self.transform(patch)

        return patch

    def open_wsi(self):
        self.wsi = self.image_file.open()
        if isinstance(self.wsa, WholeSlideAnnotationFile):
            self.wsa = self.wsa.open()
        if self.wsa is not None:
            self.wsi.annotation = self.wsa

    def __getstate__(self):
        # An open slide cannot be pickled, as for `spawn` workers. Every copy opens the slide for itself, and
        # gives it the annotations that the open slide has now.
        return {**self.__dict__, "wsi": None, "wsa": getattr(self.wsi, "annotation", self.wsa)}

    def _apply_compose(self, o_data):
        """Apply an albumentations transform to all images and masks of one tile together."""
        if not isinstance(self.transform, A.Compose):
            return
        if any(tile["img_array"] is None for tile in o_data.values()):
            return  # collate_fn drops this item
        inputs = {}
        for key, tile in o_data.items():
            inputs["image" if key == "target" else key] = tile["img_array"]
            if self.segmentation:
                inputs["mask" if key == "target" else f"{key}_mask"] = tile["mask_array"]
        outputs = self.transform(**inputs)
        for key, tile in o_data.items():
            tile["img_array"] = outputs["image" if key == "target" else key]
            if self.segmentation:
                tile["mask_array"] = outputs["mask" if key == "target" else f"{key}_mask"]

    def __getitem__(self, i):
        """
        :param i: The index of the item to be returned
        :return: A tuple of (target, context) patches if multiresolution is True, otherwise a single patch.
        """
        if self.wsi is None:
            self.open_wsi()

        annotation = self.annotations[i]

        if self.segmentation:
            data, mask = self.wsi.get_data(
                x=annotation[0],
                y=annotation[1],
                width=self.tile_size,
                height=self.tile_size,
                spacing=self.spacing,
                center=True,
                with_mask=True,
            )
        else:
            data = self.wsi.get_data(
                x=annotation[0],
                y=annotation[1],
                width=self.tile_size,
                height=self.tile_size,
                spacing=self.spacing,
                center=True,
                with_mask=False,
            )

        if self.multires:
            o_data = dict()
            for key in data.keys():
                o_data[key] = dict()
                o_data[key]["img_array"] = self._preprocess(
                    data[key],
                    blurriness_threshold=self.blurriness_threshold[key]
                    if self.blurriness_threshold is not None
                    else None,
                    tissue_percentage=self.tissue_percentage[key]
                    if self.tissue_percentage is not None
                    else None,
                )
                o_data[key]["x"] = annotation[0]
                o_data[key]["y"] = annotation[1]
                o_data[key]["spacing"] = self.spacing[key]
                if self.segmentation:
                    o_data[key]["mask_array"] = mask[key]
            self._apply_compose(o_data)
            return o_data
        else:
            if isinstance(data, dict):  # a multiresolution file read at one spacing
                data = data["target"]
                mask = mask["target"] if self.segmentation else None
            o_data = {
                "target": {
                    "img_array": self._preprocess(
                        data,
                        blurriness_threshold=self.blurriness_threshold,
                        tissue_percentage=self.tissue_percentage,
                    ),
                    "x": annotation[0],
                    "y": annotation[1],
                    "spacing": self.spacing,
                }
            }
            if self.segmentation:
                o_data["target"]["mask_array"] = mask
            self._apply_compose(o_data)
            return o_data

"""PyTorch dataset that reads tiles, and their masks, directly from a slide."""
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
    A PyTorch Dataset of the tiles of one slide, read directly from the slide, with masks if you want them.

    Use it to run a model on a slide, or to save its tiles with `write_hdf5`. Training from the saved tiles is faster.

    There is one item for each annotation: the tile around the centre of its bounding box. To cover a slide, give the
    tiles of `get_files`. An item is a dictionary with one entry for each spacing, by name; with one spacing it is
    always "target". Each entry is a dictionary:

    - `img_array`: RGB tile, a uint8 NumPy array (tile_size, tile_size, 3), or what the transform makes of it. It is
      None if the tile has too little tissue or is blurry.
    - `x` and `y`: centre of the tile, in pixels of level 0
    - `spacing`: the asked spacing, in µm per pixel
    - `mask_array`: only with `segmentation=True`, a uint8 array (tile_size, tile_size) with the label of the annotation
      at each pixel, and 0 without annotation

    The slide is opened at the first read, once in each worker. With `fork` workers, do not read an item before the
    DataLoader starts, because they would share the open slide.
    """

    @staticmethod
    def collate_fn(batch):
        """
        Make a batch of items, for a DataLoader. An item is left out if any of its images is None.

        :param batch: list of items
        :return: a dictionary like an item, with tensors that have the batch as first dimension, for example
            (B, tile_size, tile_size, 3); an empty list if no item is left
        """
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
        :param image_file: the slide. Several spacings need a MultiResWholeSlideImageFile.
        :param annotations: the annotations, usually tiles, for example `file.open().annotations` for a file of
            `get_files`
        :param tile_size: width and height of a tile, in pixels at each spacing
        :param spacing: µm per pixel. One spacing (a float: 1.0, not 1), or several by name. Several must include
            "target" and "context"; others can be added, for example "10x". Names with the value None are left out. The
            names "image", "mask" and names containing "_mask" raise ValueError. If tissue_percentage or
            blurriness_threshold is set, it needs a value for every name.
        :param transform: An albumentations Compose, applied to all images and masks of a tile together.
            With several resolutions it must declare the others, for example
            additional_targets={"context": "image", "context_mask": "mask"} (masks only for segmentation).
            One resolution without masks also accepts any function of the image. A transform that moves pixels
            must support masks: SelectiveChannelTransform, or a custom one for images only, leaves them in place.
        :param filters2apply: settings of the image filters of he_preprocessing, which run before the transform. All 15
            settings of its FilterConfig are needed.
        :param blurriness_threshold: tiles whose variance of the Laplacian is below this value are blurry. An integer
            for one spacing, a dictionary by name for several. None turns the check off.
        :param bluriness_mode: None uses the variance of the whole tile, "masked" only that of the tissue. "normalized"
            compares the variance divided by the number of tissue pixels with the threshold divided by the number of
            pixels of the tile.
        :param tissue_percentage: smallest part of a tile that must be tissue, as a fraction from 0 to 1, not in
            percent. One value for one spacing, a dictionary by name for several. None turns the check off.
        :param constant_pad_value: grey level used to fill up a tile that is smaller than tile_size. It does not
            replace black areas that the slide reader returns outside the slide.
        :param segmentation: also return masks
        :param wsa: annotations for the masks, as a file or already opened; needed with segmentation=True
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
        """The number of annotations. Tiles without an image, see the class, are counted too."""
        return self.dataset_size

    def assert_validity(self):
        """
        Check the spacings and the blurriness threshold. The dataset does this when it is created.

        :raises AssertionError: if one of them has the wrong type, or "target" or "context" is missing
        :raises ValueError: if the name of a spacing is not allowed
        """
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
        """The transform, or None. A new one is checked when it is set."""
        return self._transform

    @transform.setter
    def transform(self, transform):
        """
        Set the transform.

        :param transform: the new transform, or None, with the same rules as when the dataset is created
        :raises ValueError: if it would skip an image or a mask
        """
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
        """
        Return item number i, the same as `dataset[i]`.

        :param i: number of the item, from 0
        :return: a dictionary with one entry for each spacing, see the class
        """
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
        """Open the slide and the annotation file. Reading the first item does this."""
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
        Read the tile of one annotation at every spacing, check it for tissue and blur, and apply the transform.

        :param i: number of the annotation, from 0
        :return: a dictionary with one entry for each spacing, see the class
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

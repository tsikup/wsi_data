"""PyTorch datasets that read tiles, masks, labels or features from HDF5 files."""
import glob
import os
import re
import warnings
import weakref
from pathlib import Path
from typing import Dict, Union, List

import albumentations as A
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from wsi_data.datasets.h5_reader import _read_label
from wsi_data.utils import check_resolution_names


def _stack_labels(labels, slide_names):
    """Stack one label per slide, or return None if no slide has one."""
    unlabeled = [name for label, name in zip(labels, slide_names) if label is None]
    if unlabeled and len(unlabeled) == len(labels):
        return None
    if unlabeled:
        raise ValueError(f"Some slides in the batch have no label: {unlabeled}")
    return torch.vstack(labels)


class FeatureDatasetHDF5(Dataset):
    """
    A PyTorch Dataset of features, with one HDF5 file (`.h5`) for each slide. Files are sorted by name.

    Use it to train a model on whole slides, when another network has already turned the tiles into features.

    An item is a dictionary:

    - `features`: a dictionary of tensors with the stored type. "features" has the features of `features_target`,
      usually (number of tiles, number of features); the other columns of `data_cols` have their own names.
    - `labels` and `labels_group`: tensors of shape (1,), or None
    - `survtime` (float64) and `event` (uint8): tensors of shape (1,), only if they are in `data_cols`
    - `coords`: float32 tensor (number of tiles, 2) with x and y, from the columns "coords_x" and "coords_y" of the
      file, each stored with shape (number of tiles, 1). If the file lacks them, it is a (1, 2) tensor of -1.
    - `slide_name`: the file name, with its extension
    - `index`: the number of the item

    Slides can have different numbers of tiles, so use one of the collate methods of this class in a DataLoader.
    """

    def __init__(
        self,
        data_dir: str,
        data_cols: Dict[str, str],
        base_label: int = 0,
        require_label: bool = True,
    ):
        """
        :param data_dir: folder with the `.h5` files; folders inside it are not searched
        :param data_cols: name of the column in the files for each name in the items, for example
            {"features_target": "features", "features_context": "features_context", "labels": "labels"}.
            "features_target" is required. Without "labels" (or "labels_group") the items have None for it.
            For survival data, give both "survtime" and "event". Every other column is read whole, as features, except
            names that start with "labels": these are only for get_labels and get_label_distribution.
        :param base_label: number subtracted from "labels" in the items
        :param require_label: if True, reading an item raises KeyError when its file lacks a label named in
            data_cols; if False, the item has None instead
        :raises ValueError: if only one of "survtime" and "event" is given
        """
        assert data_cols is not None

        self.data_dir = data_dir
        self.data_cols = data_cols
        self.base_label = base_label
        self.require_label = require_label

        self.multiresolution = (
            sum(key.startswith("features") for key in self.data_cols) > 1
        )

        assert (
            "features_target" in self.data_cols
            and self.data_cols["features_target"] is not None
        ), "`features_target` is required in `data_cols`"

        self.survival = any(
            key in self.data_cols for key in ("survtime", "event", "status")
        )
        if self.survival and not {"survtime", "event"} <= set(self.data_cols):
            raise ValueError("Survival data needs `survtime` and `event` in `data_cols`")

        assert os.path.isdir(data_dir), f"{data_dir} is not a directory"

        # self.h5_dataset = None
        # self.labels = None
        self.slides = sorted(glob.glob(os.path.join(data_dir, "*.h5")))

        if len(self.slides) == 0:
            warnings.warn(f"No hdf5 files found in {data_dir}")

        # determine dataset length and shape
        self.dataset_size = len(self.slides)
        if self.dataset_size > 0:
            with h5py.File(self.slides[0], "r") as f:
                # Total number of datapoints
                self.features_shape = f[self.data_cols["features_target"]].shape[1]
                self.labels_shape = 1
        else:
            self.features_shape = None
            self.labels_shape = None

    @staticmethod
    def collate(batch):
        """
        Make a batch of items, for the `collate_fn` of a DataLoader. `labels_group` and survival data are left out.

        :param batch: list of B items
        :return: a dictionary: `features`, `coords` and `slide_name` are lists with one entry for each slide; `labels`
            and `index` are tensors of shape (B, 1). `labels` is None if no slide has a label.
        :raises ValueError: if only some slides have a label
        """
        data = []
        target = []
        slide_name = []
        coords = []
        indices = []
        for item in batch:
            data.append(item["features"])
            target.append(item["labels"])
            slide_name.append(item["slide_name"])
            coords.append(item["coords"])
            indices.append(torch.tensor(item["index"]))
        target = _stack_labels(target, slide_name)
        indices = torch.vstack(indices)
        return {
            "features": data,
            "labels": target,
            "slide_name": slide_name,
            "coords": coords,
            "index": indices,
        }

    @staticmethod
    def collate_fair(batch):
        """
        Make a batch as `collate`, and add `labels_group`.

        :param batch: list of B items
        :return: the dictionary of `collate`, with `labels_group` as a (B, 1) tensor, or None if no slide has one
        :raises ValueError: if only some slides have a label, or only some have a group
        """
        data = []
        target = []
        target_group = []
        slide_name = []
        coords = []
        indices = []
        for item in batch:
            data.append(item["features"])
            target.append(item["labels"])
            target_group.append(item["labels_group"])
            slide_name.append(item["slide_name"])
            coords.append(item["coords"])
            indices.append(torch.tensor(item["index"]))
        target = _stack_labels(target, slide_name)
        target_group = _stack_labels(target_group, slide_name)
        indices = torch.vstack(indices)
        return {
            "features": data,
            "labels": target,
            "labels_group": target_group,
            "slide_name": slide_name,
            "coords": coords,
            "index": indices,
        }

    @staticmethod
    def surv_collate(batch):
        """
        Make a batch as `collate`, and add the survival data. `labels_group` is left out.

        :param batch: list of B items
        :return: the dictionary of `collate`, with `event` and `survtime` as (B, 1) tensors
        :raises ValueError: if only some slides have a label
        """
        data = []
        event = []
        survtime = []
        target = []
        slide_name = []
        coords = []
        indices = []
        for item in batch:
            data.append(item["features"])
            event.append(item["event"])
            survtime.append(item["survtime"])
            target.append(item["labels"])
            slide_name.append(item["slide_name"])
            coords.append(item["coords"])
            indices.append(torch.tensor(item["index"]))
        event = torch.vstack(event)
        survtime = torch.vstack(survtime)
        target = _stack_labels(target, slide_name)
        indices = torch.vstack(indices)
        return {
            "features": data,
            "labels": target,
            "event": event,
            "survtime": survtime,
            "slide_name": slide_name,
            "coords": coords,
            "index": indices,
        }

    def _first_label(self, h5_file, label_key, require_label):
        name = self.data_cols[label_key]
        try:
            label = _read_label(h5_file, name, require_label=require_label)
        except KeyError:
            raise KeyError(f"No label {name!r} in {h5_file.filename}") from None
        return None if label is None else np.atleast_1d(label)[0]

    def _label_tensor(self, h5_file, label_key):
        if self.data_cols.get(label_key) is None:
            return None
        label = self._first_label(h5_file, label_key, self.require_label)
        if label is None:
            return None
        if label_key == "labels":
            if self.base_label and label.dtype.kind in "biu":
                label = label.astype(np.int64)
            label = label - self.base_label
        return torch.from_numpy(np.array([label], dtype=label.dtype))

    def read_hdf5(self, h5_path):
        """
        Read one file.

        :param h5_path: path of the file
        :return: a tuple (features, label, coords, label_group), or with survival data
            (features, label, survtime, event, coords, label_group). The values are those of an item, see the class.
        :raises KeyError: if a required column is missing
        :raises ValueError: if a stored label is text, empty or a link
        """
        assert os.path.exists(h5_path), f"{h5_path} does not exist"

        # Open hdf5 file where images and labels are stored
        with h5py.File(h5_path, "r") as h5_dataset:
            features_dict = {
                key: torch.from_numpy(h5_dataset[name][...])
                for key, name in self.data_cols.items()
                if not key.startswith("labels")
                and key not in ("survtime", "event", "status")
            }
            label = self._label_tensor(h5_dataset, "labels")
            label_group = self._label_tensor(h5_dataset, "labels_group")

            if self.survival:
                survtime = h5_dataset[self.data_cols["survtime"]][0]
                survtime = torch.from_numpy(np.array([survtime], dtype=float))

                event = h5_dataset[self.data_cols["event"]][0]
                event = torch.from_numpy(np.array([event], dtype=np.uint8))

            if "coords_x" in h5_dataset and "coords_y" in h5_dataset:
                coords = np.concatenate(
                    [h5_dataset["coords_x"][...], h5_dataset["coords_y"][...]], axis=1
                )
                coords = torch.from_numpy(coords.astype(np.float32))
            else:
                # TODO remove this hack
                coords = -torch.ones(1, 2)

        features_dict["features"] = features_dict.pop("features_target")
        if self.survival:
            return features_dict, label, survtime, event, coords, label_group
        return features_dict, label, coords, label_group

    def get_labels(self, label_key: str = "labels"):
        """
        Read the label of every slide, in the order of the items.

        The labels are as stored: `base_label` is not subtracted. If a file has several values, the first one is used.

        :param label_key: name of the label in `data_cols`
        :return: a NumPy array with one label for each slide
        :raises KeyError: if a file has no label, also with `require_label=False`
        """
        labels = []
        for slide in self.slides:
            with h5py.File(slide, "r") as f:
                labels.append(self._first_label(f, label_key, require_label=True))
        return np.array(labels)

    def get_label_distribution(
        self,
        label_key: Union[str, List[str]] = "labels",
    ):
        """
        Count the labels, as stored in the files (`base_label` is not subtracted).

        :param label_key: name of the label in `data_cols`, or a list of names to count their combinations
        :return: a tuple (counts, labels). For one name, counts is a tuple of arrays (values, counts) and labels has one
            label for each slide. For a list, counts is a pandas Series with the number of slides for each combination
            and labels has one row for each slide and one column for each name.
        """
        import pandas as pd

        if isinstance(label_key, list):
            labels = [self.get_labels(_label_key) for _label_key in label_key]
        else:
            labels = self.get_labels(label_key)
        if isinstance(label_key, str):
            label_dist = np.unique(labels, return_counts=True)
        else:
            labels = np.array(labels).T
            label_dist = pd.DataFrame(labels, columns=label_key)
            label_dist = label_dist.value_counts().sort_index()

        return label_dist, labels

    def get_item_on_slide_name(self, slide_name: Union[str, Path], _data_dir=None):
        """
        Read the file with this name.

        :param slide_name: file name, with its extension
        :param _data_dir: folder of the file; the folder of the dataset by default
        :return: the tuple of `read_hdf5`, not the dictionary of an item
        """
        if _data_dir is None:
            _data_dir = self.data_dir
        h5_path = os.path.join(_data_dir, slide_name)
        return self.read_hdf5(h5_path)

    def get_item(self, i: int):
        """
        Return item number i, the same as `dataset[i]`.

        :param i: number of the item, from 0
        :return: a dictionary, see the class
        """
        return self.__getitem__(i)

    def __getitem__(self, i: int):
        """
        Read the file of one slide.

        :param i: number of the slide, from 0, in the order of the file names
        :return: a dictionary, see the class
        :raises KeyError: if a required column is missing
        :raises ValueError: if a stored label is text, empty or a link
        """
        h5_path = self.slides[i]
        data = self.read_hdf5(h5_path)
        if len(data) == 4:
            features, label, coords, label_group = data
            return {
                "features": features,
                "labels": label,
                "labels_group": label_group,
                "slide_name": Path(h5_path).name,
                "coords": coords,
                "index": i,
            }
        elif len(data) == 6:
            features, label, survtime, event, coords, label_group = data
            return {
                "features": features,
                "labels": label,
                "labels_group": label_group,
                "survtime": survtime,
                "event": event,
                "slide_name": Path(h5_path).name,
                "coords": coords,
                "index": i,
            }

    def __len__(self):
        """The number of slides."""
        return self.dataset_size

    @property
    def shape(self):
        """
        The number of slides and the number of features in the first file, as a list. The second is None without
        files.
        """
        return [self.dataset_size, self.features_shape]

    @property
    def n_groups(self):
        """The number of different values of `labels_group`, or None if it is not in `data_cols`."""
        if "labels_group" in self.data_cols:
            return len(np.unique(self.get_labels("labels_group")))
        return None


class _OpenH5File:
    """Opens an HDF5 file at the first read, once per process, and again after it was closed."""

    h5_dataset = None
    _opened_by = None
    _opened = weakref.WeakSet()  # every dataset that opened a file

    def _open(self, path):
        # A forked process inherits open files. While one is open, HDF5 reuses it for the same path
        # and shares it with the parent, also if another dataset opened it, so close them all first.
        for dataset in list(self._opened):
            if dataset.h5_dataset and dataset._opened_by != os.getpid():
                dataset.h5_dataset.close()
        self.h5_dataset = h5py.File(path, "r")
        self._opened_by = os.getpid()
        self._opened.add(self)

    def _ensure_open(self):
        if not self.h5_dataset or self._opened_by != os.getpid():
            self.open_hdf5()

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("h5_dataset", "data", "images", "labels"):  # h5py objects cannot be copied
            if name in state:
                state[name] = None
        return state


class Single_H5_Image_Dataset(_OpenH5File, Dataset):
    """
    A PyTorch Dataset of the images in one HDF5 file, for example one column for each resolution.

    Use it to get images as they are stored. For tensors, masks or class labels, use DatasetHDF5.

    An item is a dictionary with the row of each column in `data_cols`, by column name. Images are NumPy arrays as
    stored, usually (H,W,C), or what the transform makes of them. Columns that do not match `image_regex` are not
    transformed.

    The file is opened at the first read, once in each process, and stays open until `close`.
    """

    def __init__(
        self,
        h5_file: str = None,
        image_regex: str = "^x_",
        data_cols: List = None,
        transform: Union[A.Compose, None] = None,
    ):
        """
        :param h5_file: path of the HDF5 file; required, although it has a default
        :param image_regex: regular expression for the start of the names of image columns. The default finds only
            names that start with "x_".
        :param data_cols: names of the columns to return; all images by default. The first one sets the number of items.
        :param transform: albumentations Compose, applied to all returned images together.
            It must declare each of them, for example
            additional_targets={"x_target": "image", "x_context": "image"}.
        :raises ValueError: if the transform is not a Compose, or would skip an image
        """
        if isinstance(h5_file, str):
            assert os.path.exists(h5_file)

        self.h5_file = h5_file
        self.h5_dataset = None
        self.data = None

        self.image_keys = None

        # determine dataset length and shape
        with h5py.File(h5_file, "r") as f:
            spacings = f.keys()
            p = re.compile(image_regex)
            self.image_keys = [s for s in spacings if p.match(s)]
            if data_cols is None:
                self.data_cols = self.image_keys
            else:
                self.data_cols = list(data_cols)
            # Albumentations transformation pipeline for the image (normalizing, etc.)
            self.transform = transform
            self.dataset_size = f[self.data_cols[0]].shape[0]
            self.image_shape = f[self.data_cols[0]].shape[1:]

    @property
    def transform(self):
        """The albumentations Compose, or None. A new one is checked when it is set."""
        return self._transform

    @transform.setter
    def transform(self, transform):
        """
        Set the transform.

        :param transform: albumentations Compose that declares every returned image, or None for no changes
        :raises ValueError: if it is not a Compose, or would skip an image
        """
        self._check_transform(transform)
        self._transform = transform

    def _transformed_keys(self):
        return [key for key in self.image_keys if key in self.data_cols]

    def _check_transform(self, transform):
        """Raise if some returned images would not go through the transform."""
        if transform is None:
            return
        if not isinstance(transform, A.Compose):
            raise ValueError("The transform must be an albumentations.Compose.")
        images = self._transformed_keys()
        if not images:
            raise ValueError(f"There is no image to transform in data_cols={self.data_cols}.")
        declared = {"image": "image", **(transform.additional_targets or {})}
        missing = [key for key in images if declared.get(key) != "image"]
        if missing:
            raise ValueError(
                "The transform would skip some images. Create it with "
                f"additional_targets={dict.fromkeys(images, 'image')}; missing: {missing}."
            )

    def open_hdf5(self):
        """Open the file. Reading an item does this when needed."""
        self._open(self.h5_file)
        self.data = dict()
        for res in self.data_cols:
            self.data[res] = self.h5_dataset[res]

    def close(self):
        """Close the file. Reading an item opens it again."""
        if self.h5_dataset is not None:
            self.h5_dataset.close()

    def get_item(self, i):
        """
        Return item number i, the same as `dataset[i]`.

        :param i: number of the item, from 0
        :return: a dictionary by column name, see the class
        """
        return self.__getitem__(i)

    def __getitem__(self, i):
        """
        Read one row of each column, and apply the transform to the images.

        :param i: number of the item, from 0
        :return: a dictionary by column name, see the class
        """
        self._ensure_open()

        data = {res: self.data[res][i] for res in self.data_cols}

        if self.transform is not None:
            images = {res: data[res] for res in self._transformed_keys()}
            # albumentations always needs an "image"
            transformed = self.transform(**{"image": next(iter(images.values())), **images})
            for res in images:
                data[res] = transformed[res]

        return data

    def __len__(self):
        """The number of rows in the first column of `data_cols`."""
        return self.dataset_size


class DatasetHDF5(_OpenH5File, Dataset):
    """
    A PyTorch Dataset of the images in one HDF5 file, with their masks or class labels.

    Use it to train from tiles that were saved with `write_hdf5`. ImageOnlyDatasetHDF5, SegmentationDatasetHDF5 and
    ClassificationDatasetHDF5 do the same with fewer options, each for one kind of label.

    An item is a tuple (image, label), or only the image with `image_only=True`:

    - The image is a float32 tensor (C,H,W) for images stored as uint8 (H,W,C); their values are scaled to 0 to 1.
      Other types are not scaled.
    - A mask is a uint8 tensor (H,W,C). A mask stored as (H,W) becomes (H,W,1); one stored as (C,H,W) stays so.
    - A class label is a tensor of shape (1,) with the stored type. One label in the file is the label of the whole
      slide, and every image returns it. To label each image, store as many labels as images. A label is one value;
      store other kinds of labels in their own columns.

    With several resolutions, the image and the mask are dictionaries of these tensors, by name. The class label is not.

    The file is opened at the first read, once in each process.
    """

    def __init__(
        self,
        data_dir: str,
        data_name: str,
        data_cols: Dict[str, str],
        transform: Union[A.Compose, None],
        mask_transform: Union[A.Compose, None] = None,
        channels_last: bool = False,
        segmentation: bool = True,
        image_only: bool = False,
        merge_labels: dict = {},
    ):
        """
        :param data_dir: hdf5 folder
        :param data_name: hdf5 filename
        :param data_cols: names of the columns in the file. One resolution uses the key "images", for example {"images":
            "tiles", "labels": {"images": "masks"}}. Several use "target" and other names, for example {"target": "x",
            "context": "x2", "labels": {"target": "y", "context": "y2"}}. With segmentation=False, "labels" is the name
            of one column. With image_only=True it is not needed. With several resolutions, the keys "image", "mask" and
            keys containing "_mask" raise ValueError; the names in the file are free.
        :param transform: albumentations Compose for the image and its mask, called before the conversion to tensors, so
            it must return NumPy arrays. With several resolutions it must declare the others, for example
            additional_targets={"context": "image", "context_mask": "mask"} (masks only if they are returned).
        :param mask_transform: albumentations Compose for the masks only, after transform. It gets each mask as `image`.
        :param channels_last: return images, and masks stored as (C,H,W), with the channels at the last index
        :param segmentation: True if the labels are masks, False if they are class labels: one label for the whole
            slide, or one for each image
        :param image_only: return only images
        :param merge_labels: segmentation only, new label for each old label, e.g. {4: 1, 3: 1}.
            All rules apply to the stored labels (as uint8), not to the result of another rule:
            {1: 2, 2: 3} changes 1 to 2 and 2 to 3, and {1: 2, 2: 1} swaps the two labels.
            If two old labels are the same as uint8, such as -1 and 255, the first rule is used
        :raises ValueError: if a name in data_cols is not allowed, the number of class labels is neither 1 nor the
            number of images, a class label has several values, or the transform would skip an image or a mask
        """
        self.h5_dataset = None
        self.images = None
        self.labels = None

        self.merge_labels = merge_labels

        self.data_cols = data_cols
        self.image_only = image_only
        self.segmentation = segmentation
        self.channels_last = channels_last
        self.h5_path = os.path.join(data_dir, data_name)

        self.multiresolution = (
            len(self.data_cols) > 2
            if "labels" in self.data_cols
            else len(self.data_cols) > 1
        )
        self.base_key = "target" if self.multiresolution else "images"
        if self.multiresolution:
            check_resolution_names(self.data_cols)

        assert os.path.isdir(data_dir), f"Directory {data_dir} does not exist"
        assert os.path.exists(self.h5_path), f"File {self.h5_path} does not exist"

        # determine dataset length and shape
        with h5py.File(self.h5_path, "r") as f:
            assert self.base_key in self.data_cols, "key `images` not in data_cols"
            self.dataset_size = f[self.data_cols[self.base_key]].shape[0]
            self.image_shape = f[self.data_cols[self.base_key]].shape[1:]
            if not self.image_only:
                assert "labels" in self.data_cols, "key `labels` not in data_cols"
                self.labels_shape = (
                    f[self.data_cols["labels"][self.base_key]].shape[1:] if self.segmentation else 1
                )
                if not self.segmentation:
                    self._check_class_labels(f)

        self.transform = transform
        self.mask_transform = mask_transform

    def _check_class_labels(self, file):
        """Raise unless there is one class label for the slide or one for each image, each of one value."""
        column = self.data_cols["labels"]
        if column is None:
            raise ValueError("Class labels need the name of a column in data_cols['labels'], or use image_only=True.")
        shape = file[column].shape
        if not shape or shape[0] not in (1, self.dataset_size):
            raise ValueError(
                f"The column {column!r} must have 1 label for the slide or {self.dataset_size} labels, one for each "
                f"image, but its shape is {shape}."
            )
        if any(size != 1 for size in shape[1:]):
            raise ValueError(
                f"Each class label must be one value, but the shape of the column {column!r} is {shape}. Store other "
                "kinds of labels in their own columns."
            )

    @property
    def transform(self):
        """The albumentations Compose, or None. A new one is checked when it is set."""
        return self._transform

    @transform.setter
    def transform(self, transform):
        """
        Set the transform.

        :param transform: albumentations Compose, or None for no changes
        :raises ValueError: with several resolutions, if it is not a Compose, or would skip an image or a mask
        """
        self._check_transform(transform)
        self._transform = transform

    def _check_transform(self, transform):
        """Raise if some images or masks of an item would not go through the transform."""
        if transform is None or not self.multiresolution:
            return
        if not isinstance(transform, A.Compose):
            raise ValueError(
                "Several resolutions need an albumentations.Compose transform, so that all images and masks are "
                "changed together."
            )
        needed = {}
        for key in self.data_cols:
            if key in ("labels", "target"):  # the target is the main input
                continue
            needed[key] = "image"
            if self.segmentation and not self.image_only:
                needed[f"{key}_mask"] = "mask"
        declared = transform.additional_targets or {}
        missing = {key: kind for key, kind in needed.items() if declared.get(key) != kind}
        if missing:
            raise ValueError(
                f"The transform would skip some inputs. Create it with additional_targets={needed}; "
                f"missing: {missing}."
            )

    def open_hdf5(self):
        """Open the file. Reading an item does this when needed."""
        self._open(self.h5_path)
        if self.multiresolution:
            self.images = dict()
            for key in self.data_cols:
                if key != "labels":
                    self.images[key] = self.h5_dataset[self.data_cols[key]]
        else:
            self.images = self.h5_dataset[self.data_cols[self.base_key]]
        if not self.image_only:
            if self.data_cols["labels"] is not None:
                if self.segmentation and self.multiresolution:
                    self.labels = dict()
                    for key in self.data_cols:
                        if key == "labels":
                            continue
                        self.labels[key] = self.h5_dataset[self.data_cols["labels"][key]]
                elif self.segmentation:
                    self.labels = self.h5_dataset[self.data_cols["labels"][self.base_key]]
                else:
                    self.labels = self.h5_dataset[self.data_cols["labels"]]

    def get_label_distribution(self):
        """
        Count the labels in the whole file; for masks, the pixels of each label, after `merge_labels`.

        :return: a tuple of arrays (values, counts) for class labels, a dictionary {name: (values, counts)} with one
            entry for each resolution for masks, or None if `data_cols` has no "labels"
        """
        columns = self.data_cols.get("labels")
        if columns is None:
            return None
        with h5py.File(self.h5_path, "r") as f:
            if not self.segmentation:
                return np.unique(f[columns][...], return_counts=True)
            return {
                key: self._count_pixels(f[columns[key]])
                for key in self.data_cols
                if key != "labels"
            }

    def _count_pixels(self, masks, batch=64):
        stored = np.zeros(256, dtype=np.int64)
        for start in range(0, len(masks), batch):
            pixels = masks[start : start + batch].astype(np.uint8)
            stored += np.bincount(pixels.ravel(), minlength=256)
        labels = torch.arange(256, dtype=torch.uint8)
        self._merge([labels])
        counts = np.zeros(256, dtype=np.int64)
        np.add.at(counts, labels.numpy(), stored)
        values = np.flatnonzero(counts)
        return values, counts[values]

    def _merge(self, masks):
        """Apply merge_labels in place. Every rule looks at the labels from before the merge."""
        if not self.merge_labels:
            return
        masks = list(masks)
        # Copy all masks before the first write: resolutions can share one mask.
        stored = [mask.clone() for mask in masks]
        # -1 and 255 are the same uint8 label; in reverse order, the first of two such rules wins.
        for old, new in reversed(list(self.merge_labels.items())):
            for mask, before in zip(masks, stored):
                mask[before == old] = new

    def get_item(self, i):
        """
        Return item number i, the same as `dataset[i]`.

        :param i: number of the item, from 0
        :return: a tuple (image, label), or only the image with `image_only=True`, see the class
        """
        return self.__getitem__(i)

    def _build_multires_kwargs(self, image, mask):
        """Build kwargs for self.transform in multiresolution mode."""
        kwargs = {"image": image["target"]}
        if mask is not None:
            kwargs["mask"] = mask["target"]

        for key in self.data_cols:
            if key in ("labels", "target"):
                continue
            kwargs[key] = image[key]
            if mask is not None:
                kwargs[f"{key}_mask"] = mask[key]

        return kwargs
    
    def _split_multires_output(self, transformed):
        """
        Split multires transform output into (image_dict, mask_dict or None),
        and apply self.mask_transform to all masks if present.
        """
        transformed = dict(transformed)  # copy so we can pop safely

        # normalize main mask to 'target_mask' so we can treat it uniformly
        if "mask" in transformed:
            transformed["target_mask"] = transformed.pop("mask")

        image_out = {"target": transformed["image"]}
        mask_out = {}

        for k, v in transformed.items():
            if k in ("image", "labels"):
                continue

            if k.endswith("_mask"):
                m = v
                if self.mask_transform is not None:
                    m = self.mask_transform(image=m)["image"]
                mask_out[k] = m
            else:
                image_out[k] = v

        if not mask_out:
            mask_out = None

        return image_out, mask_out
    
    def _apply_main_transform(self, image, mask):
        """Apply self.transform (and mask_transform if coupled), return (image, mask)."""
        if self.transform is None:
            return image, mask

        if self.multiresolution:
            kwargs = self._build_multires_kwargs(image, mask)
            transformed = self.transform(**kwargs)
            return self._split_multires_output(transformed)

        # single resolution
        if mask is None:
            out = self.transform(image=image)
            return out["image"], None

        out = self.transform(image=image, mask=mask)
        image, mask = out["image"], out["mask"]

        if self.mask_transform is not None and mask is not None:
            mask = self.mask_transform(image=mask)["image"]

        return image, mask
    
    def _apply_mask_transform_only(self, mask):
        """Apply self.mask_transform when no main transform is used."""
        if self.mask_transform is None or mask is None:
            return mask

        if not self.multiresolution:
            return self.mask_transform(image=mask)["image"]

        # multires: dict of masks
        out = {}
        for k, v in mask.items():
            out[k] = self.mask_transform(image=v)["image"]
        return out
    
    def _to_tensors(self, image, mask):
        """Final conversion: image -> float tensor, mask -> uint8 tensor."""
        to_tensor = T.ToTensor()

        if not self.multiresolution:
            image = to_tensor(image)
            if mask is not None:
                mask = torch.from_numpy(mask).to(torch.uint8)
            return image, mask

        # multires: dicts
        image = {k: to_tensor(v) for k, v in image.items()}

        if mask is not None:
            # remove `_mask` suffix when returning
            mask = {
                k.replace("_mask", ""): torch.from_numpy(v).to(torch.uint8)
                for k, v in mask.items()
            }

        return image, mask

    def transform_image_and_mask(self, image, mask=None):
        """
        Apply `transform` and `mask_transform`, and convert the result to tensors. Labels are not merged here.

        :param image: NumPy array (H,W,C), or a dictionary of them by name with several resolutions
        :param mask: the masks as NumPy arrays, in the same form, or None
        :return: a tuple (image, mask) in the same form: images as (C,H,W) tensors, masks as uint8 tensors with their
            layout unchanged, or None
        """
        # 1. main transform (albumentations-style)
        image, mask = self._apply_main_transform(image, mask)

        # 2. optional mask-only transform when no main transform was used
        if self.transform is None:
            mask = self._apply_mask_transform_only(mask)

        # 3. final tensor conversion
        image, mask = self._to_tensors(image, mask)

        return image, mask

    @staticmethod
    def _mask_channels_last(mask):
        """Return the mask as H,W,C; the shorter of the first and last axes is the channel axis."""
        return mask.permute(1, 2, 0) if mask.shape[0] < mask.shape[-1] else mask

    def __getitem__(self, i):
        """
        Read one image and its label, apply the transforms, and merge the labels of a mask.

        :param i: number of the item, from 0
        :return: a tuple (image, label), or only the image with `image_only=True`, see the class
        """
        self._ensure_open()

        if self.multiresolution:
            image = dict()
            for key in self.data_cols:
                if key != "labels":
                    image[key] = self.images[key][i]
        else:
            image = self.images[i]

        if not self.image_only:

            if self.segmentation:
                if self.multiresolution:
                    label = dict()
                    for key in self.data_cols:
                        if key == "labels":
                            continue
                        label[key] = self.labels[key][i]
                else:
                    label = self.labels[i]
            else:
                # One label belongs to the whole slide.
                label = np.array(self.labels[0 if len(self.labels) == 1 else i])

            if not self.segmentation and label.shape == ():
                label = label.reshape(-1)

        if not self.image_only and self.segmentation:
            if self.multiresolution:
                for key in label:
                    if len(label[key].shape) == 2:
                        label[key] = np.expand_dims(label[key], axis=-1)
            else:
                if len(label.shape) == 2:
                    label = np.expand_dims(label, axis=-1)

        if self.segmentation and not self.image_only:
            image, label = self.transform_image_and_mask(image, label)
            if self.multiresolution:
                for key in label:
                    if not isinstance(label[key], torch.Tensor):
                        label[key] = torch.from_numpy(label[key]).to(torch.uint8)
            else:
                if not isinstance(label, torch.Tensor):
                    label = torch.from_numpy(label).to(torch.uint8)
        else:
            image, _ = self.transform_image_and_mask(image)
            if not self.image_only:
                label = torch.from_numpy(label)  # keeps the stored dtype

        # Images are C,H,W here; masks are H,W,C unless they were stored as C,H,W.
        if self.channels_last:
            if self.multiresolution:
                for key in image:
                    if self.segmentation and not self.image_only:
                        label[key] = self._mask_channels_last(label[key])
                    image[key] = image[key].permute(1, 2, 0)
            else:
                if self.segmentation and not self.image_only:
                    label = self._mask_channels_last(label)
                image = image.permute(1, 2, 0)
        # else:
        #     if self.segmentation and not self.image_only:
        #         if self.multiresolution:
        #             for key in label:
        #                 label[key] = label[key].permute(2, 0, 1)
        #         else:
        #             label = label.permute(2, 0, 1)

        if self.image_only:
            return image

        if self.segmentation:
            self._merge(label.values() if self.multiresolution else [label])

        return image, label

    def __len__(self):
        """The number of images."""
        return self.dataset_size


class ImageOnlyDatasetHDF5(DatasetHDF5):
    """
    A DatasetHDF5 that returns only images, without labels. Use it to run a trained model on tiles.

    An item is the image alone, not a tuple.
    """

    def __init__(
        self,
        data_dir: str,
        data_name: str,
        data_cols: Dict[str, str],
        transform: Union[A.Compose, None],
        channels_last=False,
    ):
        """
        :param data_dir: hdf5 folder
        :param data_name: hdf5 filename
        :param data_cols: names of the image columns, for example {"images": "tiles"}, see DatasetHDF5
        :param transform: albumentations Compose for the images, or None, see DatasetHDF5
        :param channels_last: return images as (H,W,C) instead of (C,H,W)
        """
        super(ImageOnlyDatasetHDF5, self).__init__(
            data_dir=data_dir,
            data_name=data_name,
            data_cols=data_cols,
            transform=transform,
            channels_last=channels_last,
            image_only=True,
        )


class SegmentationDatasetHDF5(DatasetHDF5):
    """
    A DatasetHDF5 that returns images and masks. Use it to train a model that gives a label to each pixel.

    An item is a tuple (image, mask).
    """

    def __init__(
        self,
        data_dir: str,
        data_name: str,
        data_cols: Dict[str, str],
        transform: Union[A.Compose, None],
        mask_transform: Union[A.Compose, None] = None,
        channels_last=False,
        merge_labels: dict = {}
    ):
        """
        :param data_dir: hdf5 folder
        :param data_name: hdf5 filename
        :param data_cols: names of the columns, for example {"images": "tiles", "labels": {"images": "masks"}},
            see DatasetHDF5
        :param transform: albumentations Compose for images and masks, or None, see DatasetHDF5
        :param mask_transform: albumentations Compose for the masks only, after transform
        :param channels_last: return images, and masks stored as (C,H,W), with the channels at the last index
        :param merge_labels: new label for each old label, see DatasetHDF5
        """
        super(SegmentationDatasetHDF5, self).__init__(
            data_dir=data_dir,
            data_name=data_name,
            data_cols=data_cols,
            transform=transform,
            mask_transform=mask_transform,
            channels_last=channels_last,
            segmentation=True,
            merge_labels=merge_labels,
        )


class ClassificationDatasetHDF5(DatasetHDF5):
    """
    A DatasetHDF5 that returns images and class labels. Use it to train a model that gives one label to each tile.

    An item is a tuple (image, label). One label in the file is the label of the whole slide, and every image returns
    it. To label each image, store as many labels as images; any other number raises ValueError.
    """

    def __init__(
        self,
        data_dir: str,
        data_name: str,
        data_cols: Dict[str, str],
        transform: Union[A.Compose, None],
        channels_last=False,
    ):
        """
        :param data_dir: hdf5 folder
        :param data_name: hdf5 filename
        :param data_cols: names of the columns, for example {"images": "tiles", "labels": "labels"}, see DatasetHDF5
        :param transform: albumentations Compose for the images, or None, see DatasetHDF5
        :param channels_last: return images as (H,W,C) instead of (C,H,W)
        """
        super(ClassificationDatasetHDF5, self).__init__(
            data_dir=data_dir,
            data_name=data_name,
            data_cols=data_cols,
            transform=transform,
            channels_last=channels_last,
            segmentation=False,
        )

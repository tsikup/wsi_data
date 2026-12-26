"""Items and batches of the HDF5 image datasets, on synthetic 6x4 tiles."""
import itertools
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import albumentations as A
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from wsi_data.datasets.h5_datasets import ClassificationDatasetHDF5, DatasetHDF5

IMAGES = {
    1: {"images": "x_target"},
    2: {"target": "x_target", "context": "x_context"},
}
MASKS = {1: {"images": "y_target"}, 2: {"target": "y_target", "context": "y_context"}}

CLASS_LABELS = {"int64": [300, -1, 2], "int32": [-1, 300, 2], "uint8": [0, 1, 255], "float32": [0.5, -1.5, 2.0]}


class TestItems(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.data_dir = tmpdir.name
        rng = np.random.default_rng(0)
        self.stored = {}
        for name in ("target", "context"):
            self.stored[f"x_{name}"] = rng.integers(0, 256, (3, 6, 4, 3), dtype=np.uint8)
            self.stored[f"y_{name}"] = rng.choice(np.array([0, 2, 5], np.uint8), (3, 6, 4))
        with h5py.File(Path(self.data_dir) / "tiles.h5", "w") as f:
            for name, values in self.stored.items():
                f[name] = values
                if name.startswith("y_"):
                    f[f"{name}_hwc"] = values[..., None]
                    f[f"{name}_chw"] = values[:, None]
            for dtype, values in CLASS_LABELS.items():
                f[f"labels_{dtype}"] = np.array(values, dtype)
            f["labels_column"] = np.array([[300], [-1], [2]])

    def open(self, resolutions: int, labels=None, **settings) -> DatasetHDF5:
        columns = dict(IMAGES[resolutions])
        if labels is not None:
            columns["labels"] = labels
        dataset = DatasetHDF5(
            self.data_dir, "tiles.h5", columns, transform=None, image_only=labels is None, **settings
        )
        self.addCleanup(lambda: dataset.h5_dataset is not None and dataset.h5_dataset.close())
        return dataset

    def assert_images(self, images, resolutions: int, channels_last: bool, rows) -> None:
        """images: one tensor, or a dict of tensors; rows: a stored index or a slice."""
        if resolutions == 1:
            self.assertIsInstance(images, torch.Tensor)
            images = {"images": images}
        self.assertEqual(list(images), list(IMAGES[resolutions]))
        for key, column in IMAGES[resolutions].items():
            expected = self.stored[column][rows]
            if not channels_last:
                expected = np.moveaxis(expected, -1, -3)
            self.assertEqual(images[key].dtype, torch.float32)
            np.testing.assert_array_equal(np.rint(images[key].numpy() * 255), expected)

    def test_image_only(self) -> None:
        for resolutions in (1, 2):
            for last in (False, True):
                with self.subTest(resolutions=resolutions, channels_last=last):
                    dataset = self.open(resolutions, channels_last=last)
                    self.assert_images(dataset[1], resolutions, last, 1)
                    (batch,) = DataLoader(dataset, batch_size=3)
                    self.assert_images(batch, resolutions, last, slice(None))

    def test_reserved_image_names_are_rejected(self) -> None:
        for name in ("image", "mask", "target_mask", "context_mask", "foo_mask_bar"):
            columns = {**IMAGES[2], name: "x_context"}
            flip = A.Compose([A.HorizontalFlip(p=1)], additional_targets={"context": "image", name: "image"})
            for labels, transform in itertools.product(
                (None, "labels_uint8", {**MASKS[2], name: "y_context"}), (None, flip)
            ):
                with self.subTest(name, labels=labels, transform=transform is not None), \
                        self.assertRaisesRegex(ValueError, f"not allowed.*{name}"):
                    DatasetHDF5(
                        self.data_dir,
                        "tiles.h5",
                        columns if labels is None else {**columns, "labels": labels},
                        transform=transform,
                        image_only=labels is None,
                        segmentation=isinstance(labels, dict),
                    )

    def test_other_image_names_are_accepted(self) -> None:
        # Only the names (keys) count, not the columns in the file.
        with h5py.File(Path(self.data_dir) / "tiles.h5", "a") as f:
            f["image"], f["context_mask"] = self.stored["x_context"], self.stored["y_context"]
        for name in ("10x", "images", "masks", "mask2"):
            with self.subTest(name):
                columns = {"target": "x_target", name: "image",
                           "labels": {"target": "y_target", name: "context_mask"}}
                dataset = DatasetHDF5(self.data_dir, "tiles.h5", columns, transform=None)
                images, masks = dataset[1]
                dataset.h5_dataset.close()
                self.assertEqual((list(images), list(masks)), (["target", name], ["target", name]))
                np.testing.assert_array_equal(
                    np.rint(images[name].numpy() * 255), np.moveaxis(self.stored["x_context"][1], -1, 0)
                )
                np.testing.assert_array_equal(np.squeeze(masks[name].numpy()), self.stored["y_context"][1])

    def test_classification(self) -> None:
        for resolutions in (1, 2):
            for last in (False, True):
                with self.subTest(resolutions=resolutions, channels_last=last):
                    dataset = self.open(resolutions, "labels_int64", segmentation=False, channels_last=last)
                    image, label = dataset[1]
                    self.assert_images(image, resolutions, last, 1)
                    self.assertEqual((label.dtype, label.tolist()), (torch.int64, [-1]))
                    ((images, labels),) = DataLoader(dataset, batch_size=3)
                    self.assert_images(images, resolutions, last, slice(None))
                    self.assertEqual((labels.dtype, labels.tolist()), (torch.int64, [[300], [-1], [2]]))

    def test_class_labels_keep_the_stored_type(self) -> None:
        for dtype, values in CLASS_LABELS.items():
            with self.subTest(dtype=dtype):
                dataset = self.open(1, f"labels_{dtype}", segmentation=False)
                labels = [dataset[i][1] for i in range(3)]
                ((_, batch),) = DataLoader(dataset, batch_size=3)
                self.assertEqual((batch.dtype, batch.tolist()), (getattr(torch, dtype), [[v] for v in values]))
                self.assertEqual({label.dtype for label in labels}, {getattr(torch, dtype)})
                self.assertEqual([label.tolist() for label in labels], [[value] for value in values])

    def test_class_labels_stored_as_a_column(self) -> None:
        ((_, labels),) = DataLoader(self.open(1, "labels_column", segmentation=False), batch_size=3)
        self.assertEqual((labels.dtype, labels.tolist()), (torch.int64, [[300], [-1], [2]]))

    def test_one_label_belongs_to_the_whole_slide(self) -> None:
        self.add_labels([7])
        for resolutions in (1, 2):
            with self.subTest(resolutions=resolutions):
                dataset = self.open(resolutions, "classes", segmentation=False)
                ((_, labels),) = DataLoader(dataset, batch_size=3)
                self.assertEqual(labels.tolist(), [[7], [7], [7]])
                self.assertEqual(dataset[-1][1].tolist(), [7])

    def test_other_numbers_of_class_labels_are_rejected(self) -> None:
        for labels in ([], [1, 2], [1, 2, 3, 4], 5):  # there are 3 images
            self.add_labels(labels)
            columns = {**IMAGES[1], "labels": "classes"}
            message = f"'classes' must have 1 label for the slide or 3 labels.*{re.escape(str(np.shape(labels)))}"
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(ValueError, message):
                    self.open(1, "classes", segmentation=False)
                with self.assertRaisesRegex(ValueError, message):
                    ClassificationDatasetHDF5(self.data_dir, "tiles.h5", columns, transform=None)
        with self.assertRaisesRegex(ValueError, "name of a column"):
            ClassificationDatasetHDF5(self.data_dir, "tiles.h5", {**IMAGES[1], "labels": None}, transform=None)

    def test_a_class_label_is_one_value(self) -> None:
        for labels in ([[0, 1, 0]], [[0, 1], [1, 0], [1, 1]]):  # for the slide, and for each of the 3 images
            self.add_labels(labels)
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "one value.*'classes'"):
                self.open(1, "classes", segmentation=False)
        self.add_labels([[7]])
        self.assertEqual([label.tolist() for _, label in self.open(1, "classes", segmentation=False)], [[7]] * 3)

    def add_labels(self, labels) -> None:
        with h5py.File(Path(self.data_dir) / "tiles.h5", "a") as f:
            f.pop("classes", None)
            f["classes"] = np.array(labels, np.int64)

    def test_every_input_must_be_declared_in_the_transform(self) -> None:
        def flip(**targets):
            return A.Compose([A.HorizontalFlip(p=1)], additional_targets=targets)

        image, both = {"context": "image"}, {"context": "image", "context_mask": "mask"}
        for labels, settings, enough, wrong in (
            (MASKS[2], {}, both, ({}, image, {"context_mask": "mask"}, {**both, "context_mask": "image"})),
            ("labels_int64", {"segmentation": False}, image, ({}, {"context": "mask"})),
            (None, {}, image, ({}, {"context": "mask"})),
        ):
            dataset = self.open(2, labels, **settings)
            columns = dataset.data_cols
            for transform in (*(flip(**targets) for targets in wrong), A.HorizontalFlip(p=1)):
                with self.subTest(labels=labels, transform=transform):
                    with self.assertRaisesRegex(ValueError, "additional_targets|albumentations.Compose"):
                        DatasetHDF5(self.data_dir, "tiles.h5", columns, transform, image_only=labels is None, **settings)
                    with self.assertRaisesRegex(ValueError, "additional_targets|albumentations.Compose"):
                        dataset.transform = transform
                    self.assertIsNone(dataset.transform)
            with self.subTest(labels=labels, transform="enough"):
                dataset.transform = flip(**enough)
                item = dataset[1]
                images = item if labels is None else item[0]
                for key, column in IMAGES[2].items():
                    np.testing.assert_array_equal(
                        np.rint(images[key].numpy() * 255), np.moveaxis(self.stored[column][1][:, ::-1], -1, 0)
                    )
                if labels == MASKS[2]:
                    for key, column in MASKS[2].items():
                        np.testing.assert_array_equal(item[1][key].numpy()[..., 0], self.stored[column][1][:, ::-1])

    def test_one_resolution_accepts_any_transform(self) -> None:
        dataset = self.open(1, MASKS[1])
        dataset.transform = A.HorizontalFlip(p=1)
        image, mask = dataset[1]
        np.testing.assert_array_equal(mask.numpy()[..., 0], self.stored["y_target"][1][:, ::-1])
        np.testing.assert_array_equal(
            np.rint(image.numpy() * 255), np.moveaxis(self.stored["x_target"][1][:, ::-1], -1, 0)
        )

    def test_stored_mask_layouts(self) -> None:
        for resolutions in (1, 2):
            for layout in ("hwc", "chw"):
                for last in (False, True):
                    with self.subTest(resolutions=resolutions, layout=layout, channels_last=last):
                        columns = {key: f"{column}_{layout}" for key, column in MASKS[resolutions].items()}
                        dataset = self.open(resolutions, columns, channels_last=last)
                        for masks, rows in ((dataset[1][1], 1), (next(iter(DataLoader(dataset, 3)))[1], slice(None))):
                            masks = masks if resolutions == 2 else {"images": masks}
                            for key, column in MASKS[resolutions].items():
                                # Only channels_last=True turns a stored C,H,W mask into H,W,C.
                                axis = -3 if layout == "chw" and not last else -1
                                expected = np.expand_dims(self.stored[column][rows], axis)
                                np.testing.assert_array_equal(masks[key].numpy(), expected)

    def test_mask_transform_layouts(self) -> None:
        def channel_first(image):
            return {"image": np.moveaxis(image, -1, 0).copy()}

        def smaller(image):
            return {"image": image[::2, ::2].copy()}

        def smaller_channel_first(image):
            return channel_first(smaller(image)["image"])

        for transform, step in ((channel_first, 1), (smaller, 2), (smaller_channel_first, 2)):
            for resolutions in (1, 2):
                with self.subTest(transform=transform.__name__, resolutions=resolutions):
                    dataset = self.open(resolutions, MASKS[resolutions], channels_last=True, mask_transform=transform)
                    masks = next(iter(DataLoader(dataset, 3)))[1]
                    masks = masks if resolutions == 2 else {"images": masks}
                    for key, column in MASKS[resolutions].items():
                        expected = self.stored[column][:, ::step, ::step, None]
                        np.testing.assert_array_equal(masks[key].numpy(), expected)

    def test_masks_with_several_channels(self) -> None:
        values = torch.arange(6 * 4 * 3).reshape(6, 4, 3)
        for mask in (values, values.permute(2, 0, 1)):
            self.assertTrue(torch.equal(DatasetHDF5._mask_channels_last(mask), values))

    def test_segmentation_masks_keep_height_and_width(self) -> None:
        for resolutions in (1, 2):
            for last in (False, True):
                with self.subTest(resolutions=resolutions, channels_last=last):
                    dataset = self.open(resolutions, MASKS[resolutions], channels_last=last)
                    for item, rows in ((dataset[1], 1), (next(iter(DataLoader(dataset, 3))), slice(None))):
                        images, masks = item
                        self.assert_images(images, resolutions, last, rows)
                        masks = masks if resolutions == 2 else {"images": masks}
                        for key, column in MASKS[resolutions].items():
                            self.assertEqual(masks[key].dtype, torch.uint8)
                            np.testing.assert_array_equal(masks[key].numpy(), self.stored[column][rows][..., None])


if __name__ == "__main__":
    unittest.main()

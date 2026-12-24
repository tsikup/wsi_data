"""Transforms and open files of Single_H5_Image_Dataset and DatasetHDF5, on synthetic 6x4 tiles."""
import copy
import os
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import albumentations as A
import cv2
import h5py
import numpy as np
from torch.utils.data import DataLoader, Dataset

from wsi_data.datasets.h5_datasets import DatasetHDF5, Single_H5_Image_Dataset

IMAGES = ["x_context", "x_target"]
MARK = 12345  # a position that HDF5 never leaves a file at by itself


def setUpModule() -> None:
    # On macOS, OpenCV's threads crash in forked processes, with or without this package.
    unittest.addModuleCleanup(cv2.setNumThreads, cv2.getNumThreads())
    cv2.setNumThreads(0)


def flip(*names, kind="image") -> A.Compose:
    return A.Compose([A.HorizontalFlip(p=1.0)], additional_targets=dict.fromkeys(names, kind))


def position(dataset, new=None) -> int:
    """The position in the open file. Processes that share one open file also share it."""
    fd = dataset.h5_dataset.id.get_vfd_handle()
    return os.lseek(fd, 0, os.SEEK_CUR) if new is None else os.lseek(fd, new, os.SEEK_SET)


class InWorker(Dataset):
    """Reads an item and reports the process and whether it shares the parent's open file."""

    def __init__(self, dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        item = self.dataset[i]
        image = item["x_target"] if isinstance(item, dict) else item
        # Bytes, because workers that send tensors take 5 s each to stop on macOS.
        return os.getpid(), position(self.dataset) == MARK, np.asarray(image).tobytes()


class ImageFiles(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.path = Path(tmpdir.name) / "tiles.h5"
        rng = np.random.default_rng(0)
        self.stored = {name: rng.integers(0, 256, (4, 6, 4, 3), dtype=np.uint8) for name in IMAGES}
        self.stored["labels"] = np.array([3, 1, 2, 0])
        with h5py.File(self.path, "w") as f:
            for name, values in self.stored.items():
                f[name] = values

    def single(self, **settings) -> Single_H5_Image_Dataset:
        dataset = Single_H5_Image_Dataset(str(self.path), **settings)
        self.addCleanup(dataset.close)
        return dataset

    def base(self) -> DatasetHDF5:
        dataset = DatasetHDF5(
            str(self.path.parent), self.path.name, {"images": "x_target"}, transform=None, image_only=True
        )
        self.addCleanup(lambda: dataset.h5_dataset and dataset.h5_dataset.close())
        return dataset

    def assert_item(self, item, i, columns, flipped=False) -> None:
        self.assertEqual(list(item), list(columns))
        for name in columns:
            expected = self.stored[name][i]
            if flipped and name in IMAGES:
                expected = expected[:, ::-1]
            np.testing.assert_array_equal(item[name], expected, err_msg=name)


class TestTransforms(ImageFiles):
    def test_every_image_is_transformed(self) -> None:
        for columns in (None, IMAGES, ["x_target"], ["labels", "x_target"], ["x_target", "labels", "x_context"]):
            with self.subTest(columns=columns):
                names = columns or IMAGES
                images = [name for name in names if name in IMAGES]
                dataset = self.single(data_cols=columns, transform=flip(*images))
                self.assert_item(dataset[1], 1, names, flipped=True)
                self.assert_item(self.single(data_cols=columns)[1], 1, names)

    def test_columns_without_images(self) -> None:
        self.assert_item(self.single(data_cols=["labels"])[2], 2, ["labels"])
        with self.assertRaisesRegex(ValueError, "no image"):
            self.single(data_cols=["labels"], transform=flip(*IMAGES))
        for settings in ({"data_cols": []}, {"image_regex": "^z_"}):
            with self.subTest(settings), self.assertRaisesRegex(ValueError, "no image"):
                self.single(transform=flip(*IMAGES), **settings)

    def test_later_changes_to_the_given_columns_have_no_effect(self) -> None:
        columns = ["x_target"]
        dataset = self.single(data_cols=columns, transform=flip(*columns))
        columns.append("x_context")
        self.assert_item(dataset[1], 1, ["x_target"], flipped=True)

    def test_images_the_transform_would_skip_are_rejected(self) -> None:
        for transform, columns, missing in (
            (flip(), None, IMAGES),
            (flip("x_target"), None, ["x_context"]),
            (flip("x_context"), None, ["x_target"]),
            (flip(), ["x_target"], ["x_target"]),
            (flip(*IMAGES, kind="mask"), None, IMAGES),
        ):
            with self.subTest(declared=transform.additional_targets, columns=columns):
                with self.assertRaises(ValueError) as caught:
                    self.single(data_cols=columns, transform=transform)
                self.assertIn(f"missing: {missing}", str(caught.exception))

    def test_other_transforms_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "albumentations.Compose"):
            self.single(transform=lambda **images: images)

    def test_a_replaced_transform_is_checked_too(self) -> None:
        dataset = self.single()
        with self.assertRaises(ValueError):
            dataset.transform = flip("x_target")
        self.assert_item(dataset[0], 0, IMAGES)
        dataset.transform = flip(*IMAGES)
        self.assert_item(dataset[0], 0, IMAGES, flipped=True)

    def test_a_column_named_image(self) -> None:
        with h5py.File(self.path, "a") as f:
            f["image"] = self.stored["x_target"]
        dataset = self.single(image_regex="^image$", transform=flip())
        np.testing.assert_array_equal(dataset[1]["image"], self.stored["x_target"][1][:, ::-1])

    def test_channels_last_is_removed(self) -> None:
        with self.assertRaises(TypeError):
            self.single(channels_last=True)
        self.assertFalse(hasattr(self.single(), "channels_last"))


class TestOpenFiles(ImageFiles):
    def test_reading_after_close(self) -> None:
        dataset = self.single()
        dataset.close()
        for i in range(2):
            self.assert_item(dataset[i], i, IMAGES)
            dataset.close()
            self.assertFalse(dataset.h5_dataset)
        dataset.close()

    def test_copies_open_their_own_file(self) -> None:
        for kind in ("single", "base"):
            for name, duplicate in (("pickle", lambda d: pickle.loads(pickle.dumps(d))), ("deepcopy", copy.deepcopy)):
                with self.subTest(dataset=kind, copy=name):
                    dataset = getattr(self, kind)()
                    before = dataset[1]
                    copied = duplicate(dataset)
                    self.assertIsNone(copied.h5_dataset)
                    self.assertTrue(dataset.h5_dataset)  # the original stays open
                    after = copied[1]
                    copied.h5_dataset.close()
                    for item in (after, dataset[1]):
                        for key in before if kind == "single" else [...]:
                            np.testing.assert_array_equal(item[key], before[key])

    def test_workers_open_their_own_file(self) -> None:
        for kind in ("single", "base"):
            for method in ("fork", "spawn"):
                with self.subTest(dataset=kind, method=method):
                    dataset = getattr(self, kind)()
                    in_worker = InWorker(dataset)
                    expected = [in_worker[i][2] for i in range(4)]
                    position(dataset, MARK)
                    loader = DataLoader(in_worker, batch_size=None, collate_fn=list, num_workers=2,
                                        multiprocessing_context=method)
                    processes, shared, images = zip(*loader)
                    self.assertEqual(list(images), expected)
                    self.assertEqual(len({*processes, os.getpid()}), 3)
                    self.assertEqual(shared, (False,) * 4)
                    self.assertTrue(dataset.h5_dataset)  # still open here
                    self.assertEqual([in_worker[i][2] for i in range(4)], expected)

    def test_a_file_opened_by_another_dataset(self) -> None:
        for used_before in (False, True):
            with self.subTest(used_before=used_before):
                other, dataset = self.single(), self.base()
                other[0]
                position(other, MARK)
                if used_before:
                    dataset[0]
                    position(dataset, MARK)
                loader = DataLoader(InWorker(dataset), batch_size=None, collate_fn=list, num_workers=2,
                                    multiprocessing_context="fork")
                self.assertEqual([shared for _, shared, _ in loader], [False] * 4)
                self.assert_item(other[1], 1, IMAGES)


if __name__ == "__main__":
    unittest.main()

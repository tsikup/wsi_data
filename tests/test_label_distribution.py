"""Label counts of the HDF5 datasets, without any plotting library, and segmentation items."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import h5py
import numpy as np
import pandas  # noqa: F401  (loaded here so that block_seaborn does not unload it)
import torch

from wsi_data.datasets.h5_datasets import DatasetHDF5, FeatureDatasetHDF5


def block_seaborn(test: unittest.TestCase) -> None:
    """Make ``import seaborn`` fail during the test."""
    blocker = mock.patch.dict(sys.modules, {"seaborn": None})
    blocker.start()
    test.addCleanup(blocker.stop)


class TestFeatureDatasetLabelDistribution(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        for i, (label, group) in enumerate([(1, 0), (2, 1), (1, 0), (1, 1)]):
            with h5py.File(Path(tmpdir.name) / f"slide_{i}.h5", "w") as f:
                f["features"] = np.zeros((2, 3), dtype=np.float32)
                f["label"] = np.array([label], dtype=np.int64)
                f["group"] = np.array([group], dtype=np.int64)
        self.dataset = FeatureDatasetHDF5(
            tmpdir.name,
            {"features_target": "features", "labels": "label", "labels_group": "group"},
        )
        block_seaborn(self)

    def test_counts_one_label(self) -> None:
        (values, counts), labels = self.dataset.get_label_distribution("labels")

        np.testing.assert_array_equal(values, [1, 2])
        np.testing.assert_array_equal(counts, [3, 1])
        self.assertEqual(labels.tolist(), [1, 2, 1, 1])

    def test_counts_label_combinations(self) -> None:
        distribution, labels = self.dataset.get_label_distribution(
            ["labels", "labels_group"]
        )

        self.assertEqual(distribution.to_dict(), {(1, 0): 2, (1, 1): 1, (2, 1): 1})
        self.assertEqual(list(distribution.index), [(1, 0), (1, 1), (2, 1)])
        self.assertEqual(distribution.index.names, ["labels", "labels_group"])
        self.assertEqual(labels.tolist(), [[1, 0], [2, 1], [1, 0], [1, 1]])

    def test_figures_are_removed(self) -> None:
        with self.assertRaises(TypeError):
            self.dataset.get_label_distribution("labels", as_figure=True)


class TestImageDatasetLabelDistribution(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        with h5py.File(Path(tmpdir.name) / "tiles.h5", "w") as f:
            f["x"] = np.zeros((5, 4, 4, 3), dtype=np.uint8)
            f["y"] = np.array([1, 0, 1, 1, 0], dtype=np.int64)
        self.data_dir = tmpdir.name
        block_seaborn(self)

    def dataset(self, label_column: "str | None") -> DatasetHDF5:
        return DatasetHDF5(
            self.data_dir,
            "tiles.h5",
            {"images": "x", "labels": label_column},
            transform=None,
            segmentation=False,
            image_only=label_column is None,
        )

    def test_counts_labels(self) -> None:
        values, counts = self.dataset("y").get_label_distribution()

        np.testing.assert_array_equal(values, [0, 1])
        np.testing.assert_array_equal(counts, [2, 3])

    def test_unlabelled_data_returns_none(self) -> None:
        self.assertIsNone(self.dataset(None).get_label_distribution())

    def test_figures_are_removed(self) -> None:
        with self.assertRaises(TypeError):
            self.dataset("y").get_label_distribution(as_figure=True)


class TestSegmentation(unittest.TestCase):
    """Synthetic 6x4 tiles whose labels have gaps (0, 2, 5)."""

    def write(self, length: int, mask_dtype: type = np.uint8, extra: "int | None" = None) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.data_dir = tmpdir.name
        rng = np.random.default_rng(length)
        self.stored = {}
        with h5py.File(Path(tmpdir.name) / "tiles.h5", "w") as f:
            for name in ("target", "context"):
                images = rng.integers(0, 256, (length, 6, 4, 3), dtype=np.uint8)
                masks = rng.choice(np.array([0, 2, 5], mask_dtype), (length, 6, 4))
                if extra is not None:
                    masks[0, 0, 0] = extra
                f[f"x_{name}"], f[f"y_{name}"] = images, masks
                self.stored[name] = images, masks

    def single(self, **settings) -> DatasetHDF5:
        columns = {"images": "x_target", "labels": {"images": "y_target"}}
        return self.open(columns, **settings)

    def multires(self, **settings) -> DatasetHDF5:
        columns = {
            "target": "x_target",
            "context": "x_context",
            "labels": {"target": "y_target", "context": "y_context"},
        }
        return self.open(columns, **settings)

    def open(self, columns: dict, **settings) -> DatasetHDF5:
        dataset = DatasetHDF5(self.data_dir, "tiles.h5", columns, transform=None, **settings)
        self.addCleanup(lambda: dataset.h5_dataset is not None and dataset.h5_dataset.close())
        return dataset

    def test_single_resolution_items(self) -> None:
        self.write(3)
        dataset = self.single()
        for i in range(3):
            image, mask = dataset[i]
            np.testing.assert_array_equal(np.rint(image.numpy() * 255).transpose(1, 2, 0), self.stored["target"][0][i])
            np.testing.assert_array_equal(mask.numpy()[..., 0], self.stored["target"][1][i])

    def test_counts_known_values(self) -> None:
        self.write(1)
        with h5py.File(Path(self.data_dir) / "tiles.h5", "a") as f:
            f["y_target"][0] = np.repeat([[0], [2], [2], [5], [5], [5]], 4, axis=1)
        ((values, counts),) = self.single().get_label_distribution().values()
        self.assertEqual((values.tolist(), counts.tolist()), ([0, 2, 5], [4, 8, 12]))

    def test_counts_equal_item_labels(self) -> None:
        for length in (3, 64, 65):  # masks are read 64 at a time
            for merge in (
                {},
                {5: 2},
                {0: 2, 2: 5},  # 0 becomes 2, stored 2 becomes 5
                {0: -1, 255: 2},  # -1 becomes 255 in uint8 and stays 255
            ):
                self.write(length)
                for dataset, keys in (
                    (self.single(merge_labels=merge), ["images"]),
                    (self.multires(merge_labels=merge), ["target", "context"]),
                ):
                    counts = dataset.get_label_distribution()
                    self.assertEqual(list(counts), keys)
                    items = [dataset[i][1] for i in range(length)]
                    for key in keys:
                        with self.subTest(length=length, merge=merge, key=key):
                            labels = np.stack([(item[key] if len(keys) > 1 else item).numpy() for item in items])
                            expected = np.unique(labels, return_counts=True)
                            np.testing.assert_array_equal(counts[key], expected)

    def test_counts_follow_uint8_items(self) -> None:
        self.write(2, np.uint16, extra=300)
        dataset = self.single()
        values, counts = dataset.get_label_distribution()["images"]
        self.assertEqual(dataset[0][1][0, 0, 0], 44)  # items are uint8, so 300 wraps around
        self.assertEqual((44 in values, 300 in values, counts.sum()), (True, False, 48))

    def test_conversion_comes_before_merging(self) -> None:
        self.write(1, np.uint16, extra=300)
        dataset = self.single(merge_labels={44: 7, 7: 9})
        values, counts = dataset.get_label_distribution()["images"]
        self.assertEqual(dataset[0][1][0, 0, 0], 7)
        self.assertEqual((7 in values, 44 in values, 9 in values), (True, False, False))
        self.assertEqual(counts[values == 7], 1)

    def test_merge_rules_use_the_stored_labels(self) -> None:
        self.write(1)
        stored = [0, 1, 2, 3, 4, 255]  # one label per row of 4 pixels
        with h5py.File(Path(self.data_dir) / "tiles.h5", "a") as f:
            f["y_target"][0] = np.repeat(np.array(stored, np.uint8)[:, None], 4, axis=1)
            f["y_context"][0] = np.repeat(np.array(stored[::-1], np.uint8)[:, None], 4, axis=1)
        for merge, merged, values, counts in (
            ({1: 2, 2: 3}, [0, 2, 3, 3, 4, 255], [0, 2, 3, 4, 255], [4, 4, 8, 4, 4]),
            ({2: 3, 1: 2}, [0, 2, 3, 3, 4, 255], [0, 2, 3, 4, 255], [4, 4, 8, 4, 4]),
            ({1: 2, 2: 1}, [0, 2, 1, 3, 4, 255], [0, 1, 2, 3, 4, 255], [4, 4, 4, 4, 4, 4]),
            ({0: -1, 255: 2}, [255, 1, 2, 3, 4, 2], [1, 2, 3, 4, 255], [4, 8, 4, 4, 4]),
            ({4: 1, 3: 1}, [0, 1, 2, 1, 1, 255], [0, 1, 2, 255], [4, 12, 4, 4]),  # no label is both old and new
            ({255: 3, -1: 4}, [0, 1, 2, 3, 4, 3], [0, 1, 2, 3, 4], [4, 4, 4, 8, 4]),  # both mean 255: the first wins
            ({-1: 4, 255: 3}, [0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4], [4, 4, 4, 4, 8]),
        ):
            single, multires = self.single(merge_labels=merge), self.multires(merge_labels=merge)
            items = {"images": single[0][1], **multires[0][1]}
            distributions = {**single.get_label_distribution(), **multires.get_label_distribution()}
            self.assertEqual(list(distributions), ["images", "target", "context"])
            for key, rows in (("images", merged), ("target", merged), ("context", merged[::-1])):
                with self.subTest(merge=merge, key=key):
                    self.assertEqual(items[key][..., 0].tolist(), [[label] * 4 for label in rows])
                    self.assertEqual([part.tolist() for part in distributions[key]], [values, counts])

    def test_mask_shared_between_resolutions_is_merged_once(self) -> None:
        self.write(1)
        dataset = self.multires(merge_labels={0: 1, 2: 0})
        shared = torch.tensor([[[0], [2]]], dtype=torch.uint8)
        images = {"target": torch.zeros(3, 1, 2), "context": torch.zeros(3, 1, 2)}
        masks = {"target": shared, "context": shared}
        with mock.patch.object(dataset, "transform_image_and_mask", return_value=(images, masks)):
            _, labels = dataset[0]
        self.assertEqual(labels["context"].flatten().tolist(), [1, 0])

    def test_masks_are_read_in_batches(self) -> None:
        self.write(65)
        dataset = self.single()
        reads = []
        read = h5py.Dataset.__getitem__

        def record(column, key, *args, **kwargs):
            result = read(column, key, *args, **kwargs)
            if column.name == "/y_target":
                reads.append(len(result))
            return result

        with mock.patch.object(h5py.Dataset, "__getitem__", record):
            dataset.get_label_distribution()
        self.assertEqual(reads, [64, 1])

    def test_counts_without_masks(self) -> None:
        self.write(0)
        values, counts = self.single().get_label_distribution()["images"]
        self.assertEqual((len(values), len(counts)), (0, 0))

    def test_no_label_column_returns_none(self) -> None:
        self.write(1)
        self.assertIsNone(self.open({"images": "x_target"}, image_only=True).get_label_distribution())


if __name__ == "__main__":
    unittest.main()

"""Label counts of the HDF5 datasets, without any plotting library."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import h5py
import numpy as np
import pandas  # noqa: F401  (loaded here so that block_seaborn does not unload it)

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
        # Slides are listed in file-system order, so only the content is fixed.
        self.assertEqual(sorted(labels.tolist()), [1, 1, 1, 2])

    def test_counts_label_combinations(self) -> None:
        distribution, labels = self.dataset.get_label_distribution(
            ["labels", "labels_group"]
        )

        self.assertEqual(distribution.to_dict(), {(1, 0): 2, (1, 1): 1, (2, 1): 1})
        self.assertEqual(list(distribution.index), [(1, 0), (1, 1), (2, 1)])
        self.assertEqual(distribution.index.names, ["labels", "labels_group"])
        self.assertEqual(
            sorted(map(tuple, labels.tolist())), [(1, 0), (1, 0), (1, 1), (2, 1)]
        )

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


if __name__ == "__main__":
    unittest.main()

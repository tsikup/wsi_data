"""Weights of get_weighted_random_sampler, one per item, by label value."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from parity.cases_sampling import c_samp_01
from parity.runner import check_case
from wsi_data.datasets.h5_datasets import FeatureDatasetHDF5
from wsi_data.samplers.balanced import get_weighted_random_sampler


class Labels:
    def __init__(self, labels, distribution=None) -> None:
        self.labels = np.asarray(labels)
        self.distribution = distribution or np.unique(self.labels, return_counts=True)

    def get_label_distribution(self, label_key):
        return self.distribution, self.labels


class TestWeights(unittest.TestCase):
    def assert_weights(self, dataset, expected) -> None:
        sampler = get_weighted_random_sampler(dataset)
        self.assertEqual(sampler.weights.dtype, torch.float64)
        self.assertEqual(sampler.weights.tolist(), expected)
        self.assertEqual(sampler.num_samples, len(expected))

    def test_weights_follow_the_label_value(self) -> None:
        for labels, expected in (
            ([-1, 0, 0], [1, 0.5, 0.5]),
            ([2, 5, 5], [1, 0.5, 0.5]),
            ([5, 2, 5], [0.5, 1, 0.5]),
            ([0, 1, 1], [1, 0.5, 0.5]),
            ([0.2, 0.7, 0.7], [1, 0.5, 0.5]),
            ([7, 7], [0.5, 0.5]),
        ):
            for shape in ((-1,), (-1, 1)):
                with self.subTest(labels=labels, shape=shape):
                    self.assert_weights(Labels(np.reshape(labels, shape)), expected)

    def test_distribution_in_any_order(self) -> None:
        self.assert_weights(Labels([2, 5, 5], ([5, 2], [2, 1])), [1, 0.5, 0.5])

    def test_several_values_per_item_are_rejected(self) -> None:
        for labels in ([[0, 1], [1, 1]], [[0, 1]]):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "one label per item"):
                get_weighted_random_sampler(Labels(labels))

    def test_feature_files(self) -> None:
        with TemporaryDirectory() as folder:
            for name, label, group in (("a", 5, 1), ("b", 2, 1), ("c", 5, 0)):
                with h5py.File(Path(folder) / f"{name}.h5", "w") as f:
                    f["features"], f["label"], f["group"] = np.zeros((1, 2)), [label], [group]
            columns = {"features_target": "features", "labels": "label", "labels_group": "group"}
            dataset = FeatureDatasetHDF5(folder, columns)
            self.assert_weights(dataset, [0.5, 1, 0.5])
            groups = get_weighted_random_sampler(dataset, label_key="labels_group")
            self.assertEqual(groups.weights.tolist(), [0.5, 0.5, 1])
            with self.assertRaisesRegex(ValueError, "one label per item"):
                get_weighted_random_sampler(dataset, label_key=["labels", "labels_group"])


class TestParity(unittest.TestCase):
    def test_weights_and_draws(self) -> None:
        check_case(self, "C-SAMP-01", c_samp_01)


if __name__ == "__main__":
    unittest.main()

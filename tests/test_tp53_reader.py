from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from wsi_data.datasets.h5_reader import read_labeled_tp53


class TestReadLabeledTP53(unittest.TestCase):
    def test_reads_selected_datasets_spacings_and_present_y(self) -> None:
        expected_datasets = {
            "x_high": np.array(
                [
                    [[[210, 14, 77], [33, 199, 5]], [[88, 120, 41], [250, 19, 63]]],
                    [[[12, 95, 180], [144, 22, 201]], [[7, 64, 233], [111, 175, 29]]],
                    [[[190, 45, 11], [240, 102, 84]], [[56, 13, 222], [99, 188, 150]]],
                    [[[73, 204, 132], [18, 87, 245]], [[165, 39, 91], [4, 216, 118]]],
                ],
                dtype=np.uint8,
            ),
            "x_low": np.array(
                [
                    [
                        [[101, 20, 3], [44, 55, 66], [77, 88, 99]],
                        [[12, 23, 34], [45, 56, 67], [78, 89, 90]],
                        [[211, 122, 133], [144, 155, 166], [177, 188, 199]],
                    ],
                    [
                        [[5, 15, 25], [35, 45, 55], [65, 75, 85]],
                        [[95, 105, 115], [125, 135, 145], [155, 165, 175]],
                        [[185, 195, 205], [215, 225, 235], [245, 10, 20]],
                    ],
                    [
                        [[240, 220, 200], [180, 160, 140], [120, 100, 80]],
                        [[60, 40, 20], [19, 39, 59], [79, 99, 119]],
                        [[139, 159, 179], [199, 219, 239], [9, 29, 49]],
                    ],
                    [
                        [[64, 128, 192], [32, 96, 160], [224, 16, 80]],
                        [[144, 208, 8], [72, 136, 200], [40, 104, 168]],
                        [[232, 24, 88], [152, 216, 48], [112, 176, 240]],
                    ],
                ],
                dtype=np.uint8,
            ),
            "embeddings_uni_high": np.array(
                [
                    [0.75, -1.25, 3.5],
                    [-0.5, 2.25, -4.0],
                    [1.125, 0.0, 0.875],
                    [-2.75, 4.5, -0.125],
                ],
                dtype=np.float32,
            ),
            "embeddings_uni_low": np.array(
                [
                    [10.25, -3.5],
                    [-7.125, 0.75],
                    [2.5, 9.0],
                    [-0.25, -11.5],
                ],
                dtype=np.float64,
            ),
            "coords_x": np.array([410, 120, 890, 275], dtype=np.int64),
            "coords_y": np.array([730, 50, 310, 960], dtype=np.int64),
            "tp53_label": np.array([2, 0, 3, 1], dtype=np.int64),
            "y_high": np.array(
                [
                    [[5, 0], [2, 7]],
                    [[1, 4], [0, 3]],
                    [[7, 2], [6, 1]],
                    [[3, 5], [4, 0]],
                ],
                dtype=np.uint8,
            ),
        }
        expected_spacings = {
            "spacing_high": np.array(0.25, dtype=np.dtype("f4").newbyteorder("S")),
            "spacing_low": np.array([1.0, 1.25], dtype=np.float64),
        }

        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "tp53_multires.h5"
            with h5py.File(h5_path, "w") as h5f:
                for key, value in expected_datasets.items():
                    h5f.create_dataset(key, data=value)
                h5f.create_dataset("unrelated_dataset", data=np.array([9, 8, 7], dtype=np.int32))
                h5f.create_dataset("x_unused", data=np.zeros((4, 2, 2, 3), dtype=np.uint8))
                h5f.create_dataset("embeddings_other_high", data=np.ones((4, 3), dtype=np.float32))
                h5f.create_dataset("y_unused", data=np.ones((4, 2, 2), dtype=np.uint8))
                h5f.create_dataset("other_label", data=np.array([9, 9, 9, 9], dtype=np.int64))

                h5f.attrs.create(
                    "spacing_high",
                    expected_spacings["spacing_high"],
                    dtype=expected_spacings["spacing_high"].dtype,
                )
                h5f.attrs["spacing_low"] = expected_spacings["spacing_low"]
                h5f.attrs["unrelated_attr"] = "ignore-me"
                h5f.attrs["spacing_unused"] = np.float32(4.0)

            bytes_before = h5_path.read_bytes()
            h5_path.chmod(0o444)
            try:
                datasets, spacings = read_labeled_tp53(
                    h5_path,
                    resolutions=("high", "low"),
                    embedding_model="uni",
                    label_key="tp53_label",
                )
                self.assertEqual(h5_path.read_bytes(), bytes_before)
            finally:
                h5_path.chmod(0o644)

        self.assertFalse(h5_path.exists())
        self.assertEqual(
            set(datasets.keys()),
            {
                "x_high",
                "x_low",
                "embeddings_uni_high",
                "embeddings_uni_low",
                "coords_x",
                "coords_y",
                "tp53_label",
                "y_high",
            },
        )
        self.assertEqual(set(spacings.keys()), {"spacing_high", "spacing_low"})

        for key, expected in expected_datasets.items():
            actual = datasets[key]
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual, expected)

        for key, expected in expected_spacings.items():
            actual = spacings[key]
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual, expected)

    def test_omits_optional_y_when_absent(self) -> None:
        expected_datasets = {
            "x_high": np.array(
                [
                    [[[15, 240, 80], [90, 12, 177]], [[200, 44, 61], [3, 128, 255]]],
                    [[[140, 5, 199], [72, 183, 21]], [[38, 211, 94], [156, 67, 10]]],
                ],
                dtype=np.uint8,
            ),
            "embeddings_uni_high": np.array(
                [[1.5, -2.0], [-0.25, 3.75]],
                dtype=np.float32,
            ),
            "coords_x": np.array([512, 128], dtype=np.int64),
            "coords_y": np.array([64, 384], dtype=np.int64),
            "tp53_label": np.array([1, 0], dtype=np.int64),
        }
        expected_spacing = np.float64(0.5)

        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "tp53_no_y.h5"
            with h5py.File(h5_path, "w") as h5f:
                for key, value in expected_datasets.items():
                    h5f.create_dataset(key, data=value)
                h5f.attrs["spacing_high"] = expected_spacing

            datasets, spacings = read_labeled_tp53(
                h5_path,
                resolutions=("high",),
                embedding_model="uni",
                label_key="tp53_label",
            )

        self.assertEqual(
            set(datasets.keys()),
            {"x_high", "embeddings_uni_high", "coords_x", "coords_y", "tp53_label"},
        )
        self.assertEqual(set(spacings.keys()), {"spacing_high"})
        for key, expected in expected_datasets.items():
            actual = datasets[key]
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(spacings["spacing_high"].dtype, expected_spacing.dtype)
        self.assertEqual(spacings["spacing_high"].shape, expected_spacing.shape)
        np.testing.assert_array_equal(spacings["spacing_high"], expected_spacing)

    def test_missing_required_label_key_raises_key_error(self) -> None:
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "tp53_missing_label.h5"
            with h5py.File(h5_path, "w") as h5f:
                h5f.create_dataset("x_high", data=np.zeros((2, 2, 2, 3), dtype=np.uint8))
                h5f.create_dataset("embeddings_uni_high", data=np.ones((2, 3), dtype=np.float32))
                h5f.create_dataset("coords_x", data=np.array([20, 10], dtype=np.int64))
                h5f.create_dataset("coords_y", data=np.array([40, 30], dtype=np.int64))
                h5f.create_dataset("other_label", data=np.array([0, 1], dtype=np.int64))
                h5f.attrs["spacing_high"] = np.float32(0.25)

            with self.assertRaises(KeyError):
                read_labeled_tp53(
                    h5_path,
                    resolutions=("high",),
                    embedding_model="uni",
                    label_key="tp53_label",
                )


if __name__ == "__main__":
    unittest.main()

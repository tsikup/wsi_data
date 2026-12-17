from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np


class TestWriteTP53(unittest.TestCase):
    def test_writes_tp53_golden_datasets_spacings_and_nested_label(self) -> None:
        from wsi_data.datasets.h5_reader import read_tp53
        from wsi_data.datasets.h5_writer import write_hdf5

        x_target = np.array(
            [
                [
                    [[210, 14, 77], [33, 199, 5], [88, 120, 41]],
                    [[250, 19, 63], [12, 95, 180], [144, 22, 201]],
                ],
                [
                    [[7, 64, 233], [111, 175, 29], [190, 45, 11]],
                    [[240, 102, 84], [56, 13, 222], [99, 188, 150]],
                ],
            ],
            dtype=np.uint8,
        )
        x_context = np.array(
            [
                [
                    [[101, 20, 3], [44, 55, 66]],
                    [[77, 88, 99], [12, 23, 34]],
                    [[45, 56, 67], [78, 89, 90]],
                ],
                [
                    [[211, 122, 133], [144, 155, 166]],
                    [[177, 188, 199], [5, 15, 25]],
                    [[35, 45, 55], [65, 75, 85]],
                ],
            ],
            dtype=np.uint8,
        )
        y_target = np.array(
            [
                [[2, 0, 1], [1, 3, 0]],
                [[0, 4, 2], [3, 1, 5]],
            ],
            dtype=np.uint8,
        )
        embeddings_model_target = np.array(
            [
                [0.75, -1.25, 3.5],
                [-0.5, 2.25, -4.0],
            ],
            dtype=np.float32,
        )
        embeddings_model_context = np.array(
            [
                [10.25, -3.5, 0.125],
                [-7.125, 0.75, 6.0],
            ],
            dtype=np.float32,
        )
        coords_x = np.array([[512], [128]], dtype=np.uint64)
        coords_y = np.array([[768], [64]], dtype=np.uint64)
        spacing_target = np.float64(0.5)
        spacing_context = np.float64(2.0)
        tp53_label = np.array([1], dtype=np.uint8)

        with TemporaryDirectory() as tmpdir:
            expected_path = Path(tmpdir) / "expected.h5"
            actual_path = Path(tmpdir) / "actual.h5"

            with h5py.File(expected_path, "w") as h5f:
                h5f.create_dataset("x_target", data=x_target.copy())
                h5f.create_dataset("x_context", data=x_context.copy())
                h5f.create_dataset("y_target", data=y_target.copy())
                h5f.create_dataset(
                    "embeddings_model_target",
                    data=embeddings_model_target.copy(),
                )
                h5f.create_dataset(
                    "embeddings_model_context",
                    data=embeddings_model_context.copy(),
                )
                h5f.create_dataset("coords_x", data=coords_x.copy())
                h5f.create_dataset("coords_y", data=coords_y.copy())
                labels_group = h5f.create_group("labels")
                labels_group.create_dataset("tp53", data=tp53_label.copy())
                h5f.attrs["spacing_target"] = spacing_target
                h5f.attrs["spacing_context"] = spacing_context

            write_hdf5(
                actual_path,
                datasets={
                    "x_target": x_target.copy(),
                    "x_context": x_context.copy(),
                    "y_target": y_target.copy(),
                    "embeddings_model_target": embeddings_model_target.copy(),
                    "embeddings_model_context": embeddings_model_context.copy(),
                    "coords_x": coords_x.copy(),
                    "coords_y": coords_y.copy(),
                    "labels/tp53": tp53_label.copy(),
                },
                attrs={
                    "spacing_target": spacing_target,
                    "spacing_context": spacing_context,
                },
            )

            with (
                h5py.File(expected_path, "r") as expected_h5,
                h5py.File(actual_path, "r") as actual_h5,
            ):
                expected_groups: set[str] = set()
                expected_datasets: set[str] = set()
                actual_groups: set[str] = set()
                actual_datasets: set[str] = set()

                def collect(
                    groups: set[str],
                    dataset_names: set[str],
                ):
                    def visit(name: str, obj: h5py.HLObject) -> None:
                        if isinstance(obj, h5py.Group):
                            groups.add(name)
                        elif isinstance(obj, h5py.Dataset):
                            dataset_names.add(name)

                    return visit

                expected_h5.visititems(collect(expected_groups, expected_datasets))
                actual_h5.visititems(collect(actual_groups, actual_datasets))

                self.assertEqual(actual_groups, expected_groups)
                self.assertEqual(actual_groups, {"labels"})
                self.assertEqual(actual_datasets, expected_datasets)
                self.assertEqual(
                    actual_datasets,
                    {
                        "x_target",
                        "x_context",
                        "y_target",
                        "embeddings_model_target",
                        "embeddings_model_context",
                        "coords_x",
                        "coords_y",
                        "labels/tp53",
                    },
                )

                for name in sorted(expected_datasets):
                    expected_ds = expected_h5[name]
                    actual_ds = actual_h5[name]
                    self.assertEqual(actual_ds.dtype, expected_ds.dtype)
                    self.assertEqual(actual_ds.shape, expected_ds.shape)
                    np.testing.assert_array_equal(actual_ds[...], expected_ds[...])

                self.assertEqual(
                    set(actual_h5.attrs.keys()),
                    set(expected_h5.attrs.keys()),
                )
                self.assertEqual(
                    set(actual_h5.attrs.keys()),
                    {"spacing_target", "spacing_context"},
                )
                for attr_name in sorted(expected_h5.attrs.keys()):
                    expected_attr = expected_h5.attrs[attr_name]
                    actual_attr = actual_h5.attrs[attr_name]
                    self.assertEqual(actual_attr.dtype, expected_attr.dtype)
                    self.assertEqual(actual_attr.shape, expected_attr.shape)
                    self.assertEqual(actual_attr.shape, ())
                    np.testing.assert_array_equal(actual_attr, expected_attr)

            read_datasets, read_spacings = read_tp53(
                actual_path,
                resolutions=("target", "context"),
                embedding_model="model",
                label_key="labels/tp53",
            )
            expected_read_datasets = {
                "x_target": x_target,
                "x_context": x_context,
                "y_target": y_target,
                "embeddings_model_target": embeddings_model_target,
                "embeddings_model_context": embeddings_model_context,
                "coords_x": coords_x,
                "coords_y": coords_y,
                "labels/tp53": tp53_label,
            }
            expected_read_spacings = {
                "spacing_target": spacing_target,
                "spacing_context": spacing_context,
            }
            self.assertEqual(set(read_datasets.keys()), set(expected_read_datasets.keys()))
            for name, expected_array in expected_read_datasets.items():
                actual_array = read_datasets[name]
                self.assertEqual(actual_array.dtype, expected_array.dtype)
                self.assertEqual(actual_array.shape, expected_array.shape)
                np.testing.assert_array_equal(actual_array, expected_array)

            self.assertEqual(set(read_spacings.keys()), set(expected_read_spacings.keys()))
            for name, expected_spacing in expected_read_spacings.items():
                actual_spacing = read_spacings[name]
                self.assertEqual(actual_spacing.dtype, expected_spacing.dtype)
                self.assertEqual(actual_spacing.shape, expected_spacing.shape)
                np.testing.assert_array_equal(actual_spacing, expected_spacing)

    def test_writes_unlabeled_legacy_shaped_file_without_label_or_sentinel(self) -> None:
        from wsi_data.datasets.h5_reader import read_tp53
        from wsi_data.datasets.h5_writer import write_hdf5

        datasets = {
            "x_target": np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3),
            "x_context": np.arange(24, 48, dtype=np.uint8).reshape(2, 2, 2, 3),
            "embeddings_model_target": np.arange(6, dtype=np.float32).reshape(2, 3),
            "embeddings_model_context": np.arange(6, 12, dtype=np.float32).reshape(2, 3),
            "coords_x": np.array([[512], [128]], dtype=np.uint64),
            "coords_y": np.array([[768], [64]], dtype=np.uint64),
        }
        attrs = {
            "spacing_target": np.float64(0.5),
            "spacing_context": np.float64(2.0),
        }

        with TemporaryDirectory() as tmpdir:
            unlabeled_path = Path(tmpdir) / "unlabeled.h5"
            write_hdf5(unlabeled_path, datasets=datasets, attrs=attrs)

            with h5py.File(unlabeled_path, "r") as h5f:
                self.assertEqual(set(h5f.keys()), set(datasets.keys()))

            read_datasets, _ = read_tp53(
                unlabeled_path,
                resolutions=("target", "context"),
                embedding_model="model",
                label_key="labels/tp53",
                require_label=False,
            )
            self.assertIn("labels/tp53", read_datasets)
            self.assertIsNone(read_datasets["labels/tp53"])


if __name__ == "__main__":
    unittest.main()

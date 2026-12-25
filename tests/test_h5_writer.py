from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np


class TestWriteHdf5(unittest.TestCase):
    def test_writes_arbitrary_and_nested_datasets_with_root_attr(self) -> None:
        from wsi_data.datasets.h5_writer import write_hdf5

        signal = np.array(
            [[3.5, -1.25, 0.75], [-4.0, 2.25, 1.5]],
            dtype=np.float32,
        )
        nested_counts = np.array([42, 7, 19, 3], dtype=np.uint16)

        with TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "generic.h5"

            write_hdf5(
                out_path,
                datasets={
                    "signal": signal.copy(),
                    "nested/counts": nested_counts.copy(),
                },
                attrs={"custom_tag": "run-42"},
            )

            with h5py.File(out_path, "r") as h5f:
                groups: set[str] = set()
                dataset_names: set[str] = set()

                def visit(name: str, obj: h5py.HLObject) -> None:
                    if isinstance(obj, h5py.Group):
                        groups.add(name)
                    elif isinstance(obj, h5py.Dataset):
                        dataset_names.add(name)

                h5f.visititems(visit)

                self.assertEqual(groups, {"nested"})
                self.assertEqual(dataset_names, {"signal", "nested/counts"})

                for name, expected in (
                    ("signal", signal),
                    ("nested/counts", nested_counts),
                ):
                    ds = h5f[name]
                    self.assertEqual(ds.dtype, expected.dtype)
                    self.assertEqual(ds.shape, expected.shape)
                    np.testing.assert_array_equal(ds[...], expected)

                self.assertEqual(set(h5f.attrs.keys()), {"custom_tag"})
                self.assertEqual(h5f.attrs["custom_tag"], "run-42")

    def test_writes_datasets_when_attrs_omitted(self) -> None:
        from wsi_data.datasets.h5_writer import write_hdf5

        values = np.array([10, 20, 30], dtype=np.int32)

        with TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "no_attrs.h5"

            write_hdf5(out_path, datasets={"values": values.copy()})

            with h5py.File(out_path, "r") as h5f:
                self.assertEqual(set(h5f.keys()), {"values"})
                ds = h5f["values"]
                self.assertEqual(ds.dtype, values.dtype)
                self.assertEqual(ds.shape, values.shape)
                np.testing.assert_array_equal(ds[...], values)
                self.assertEqual(set(h5f.attrs.keys()), set())

    def test_writes_same_file_as_hand_built_legacy_layout(self) -> None:
        from wsi_data.datasets.h5_writer import write_hdf5

        datasets = {
            "x_target": np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3),
            "y_target": np.arange(8, dtype=np.uint8).reshape(2, 2, 2),
            "embeddings_model_target": np.arange(6, dtype=np.float32).reshape(2, 3),
            "coords_x": np.array([[512], [128]], dtype=np.uint64),
            "coords_y": np.array([[768], [64]], dtype=np.uint64),
            "labels/target": np.array([1], dtype=np.uint8),
        }
        spacing = np.float64(0.5)

        with TemporaryDirectory() as tmpdir:
            expected_path = Path(tmpdir) / "expected.h5"
            actual_path = Path(tmpdir) / "actual.h5"

            with h5py.File(expected_path, "w") as h5f:
                for name in (
                    "x_target",
                    "y_target",
                    "embeddings_model_target",
                    "coords_x",
                    "coords_y",
                ):
                    h5f.create_dataset(name, data=datasets[name])
                h5f.create_group("labels").create_dataset(
                    "target", data=datasets["labels/target"]
                )
                h5f.attrs["spacing_target"] = spacing

            write_hdf5(
                actual_path,
                datasets=datasets,
                attrs={"spacing_target": spacing},
            )

            with (
                h5py.File(expected_path, "r") as expected_h5,
                h5py.File(actual_path, "r") as actual_h5,
            ):
                expected_names: list[str] = []
                actual_names: list[str] = []
                expected_h5.visit(expected_names.append)
                actual_h5.visit(actual_names.append)
                self.assertEqual(actual_names, expected_names)

                for name in datasets:
                    expected_ds = expected_h5[name]
                    actual_ds = actual_h5[name]
                    self.assertEqual(actual_ds.dtype, expected_ds.dtype)
                    self.assertEqual(actual_ds.shape, expected_ds.shape)
                    np.testing.assert_array_equal(actual_ds[...], expected_ds[...])

                self.assertEqual(set(actual_h5.attrs), set(expected_h5.attrs))
                actual_spacing = actual_h5.attrs["spacing_target"]
                self.assertEqual(actual_spacing.dtype, spacing.dtype)
                self.assertEqual(actual_spacing.shape, ())
                self.assertEqual(actual_spacing, spacing)

    def test_unlabeled_layout_stores_no_label_or_placeholder(self) -> None:
        from wsi_data.datasets.h5_reader import _read_label
        from wsi_data.datasets.h5_writer import write_hdf5

        datasets = {
            "x_target": np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3),
            "embeddings_model_target": np.arange(6, dtype=np.float32).reshape(2, 3),
            "coords_x": np.array([[512], [128]], dtype=np.uint64),
            "coords_y": np.array([[768], [64]], dtype=np.uint64),
        }

        with TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "unlabeled.h5"

            write_hdf5(
                out_path,
                datasets=datasets,
                attrs={"spacing_target": np.float64(0.5)},
            )

            with h5py.File(out_path, "r") as h5f:
                names: list[str] = []
                h5f.visit(names.append)
                self.assertEqual(set(names), set(datasets))
                self.assertEqual(set(h5f.attrs), {"spacing_target"})
                self.assertIsNone(
                    _read_label(h5f, "labels/target", require_label=False)
                )
                with self.assertRaises(KeyError):
                    _read_label(h5f, "labels/target", require_label=True)

    def test_existing_destination_raises_and_leaves_bytes_unchanged(self) -> None:
        from wsi_data.datasets.h5_writer import write_hdf5

        first = np.array([1, 2, 3], dtype=np.uint8)
        second = np.array([9, 8, 7, 6], dtype=np.uint8)

        with TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "existing.h5"

            write_hdf5(
                out_path,
                datasets={"first": first.copy()},
                attrs={"tag": "initial"},
            )
            bytes_before = out_path.read_bytes()

            with self.assertRaises(FileExistsError):
                write_hdf5(
                    out_path,
                    datasets={"second": second.copy()},
                    attrs={"tag": "overwrite"},
                )

            self.assertEqual(out_path.read_bytes(), bytes_before)


if __name__ == "__main__":
    unittest.main()

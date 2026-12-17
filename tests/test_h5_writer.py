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

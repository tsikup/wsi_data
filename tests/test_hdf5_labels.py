from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest
from unittest import mock

import h5py
import numpy as np

from wsi_data.datasets.h5_reader import _read_label


def _read(h5_path: Path, label_key: str, require_label: bool) -> Any:
    with h5py.File(h5_path, "r") as h5f:
        return _read_label(h5f, label_key, require_label=require_label)


def _add_virtual(h5f: h5py.File, key: str) -> None:
    source = h5f.create_dataset(
        "virtual_source", data=np.array([0, 1], dtype=np.int32)
    )
    layout = h5py.VirtualLayout(shape=source.shape, dtype=source.dtype)
    layout[:] = h5py.VirtualSource(
        ".", source.name, shape=source.shape, dtype=source.dtype
    )
    h5f.create_virtual_dataset(key, layout)


class TestReadLabel(unittest.TestCase):
    def _assert_rejected(self, h5_path: Path, label_key: str) -> None:
        for require_label in (True, False):
            with self.subTest(require_label=require_label):
                with self.assertRaises(ValueError):
                    _read(h5_path, label_key, require_label)

    def _assert_label(
        self, h5_path: Path, label_key: str, expected: np.ndarray
    ) -> None:
        for require_label in (True, False):
            with self.subTest(require_label=require_label):
                actual = _read(h5_path, label_key, require_label)
                self.assertIsInstance(actual, np.ndarray)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                np.testing.assert_array_equal(actual, expected)

    def test_missing_label_raises_if_required_and_is_none_otherwise(self) -> None:
        cases = (
            ("top_level", "label", None),
            ("missing_parent", "labels/nested/target", None),
            ("missing_leaf", "labels/target", "labels"),
        )
        for case_name, label_key, group in cases:
            with self.subTest(case=case_name), TemporaryDirectory() as tmpdir:
                h5_path = Path(tmpdir) / "missing.h5"
                with h5py.File(h5_path, "w") as h5f:
                    h5f.create_dataset("other_label", data=np.array([0, 1]))
                    if group is not None:
                        h5f.create_group(group)

                with self.assertRaises(KeyError):
                    _read(h5_path, label_key, True)
                self.assertIsNone(_read(h5_path, label_key, False))

    def test_bad_stored_label_is_rejected(self) -> None:
        def soft_link(h5f: h5py.File, key: str) -> None:
            h5f[key] = h5py.SoftLink("/nonexistent_target")

        def external_link(h5f: h5py.File, key: str) -> None:
            h5f[key] = h5py.ExternalLink("missing_file.h5", "/target")

        def group(h5f: h5py.File, key: str) -> None:
            h5f.create_group(key)

        def null_dataspace(h5f: h5py.File, key: str) -> None:
            h5f.create_dataset(key, dtype=np.int64)

        def dataset(data: np.ndarray, dtype: Any = None):
            def add(h5f: h5py.File, key: str) -> None:
                h5f.create_dataset(key, data=data, dtype=dtype)

            return add

        cases = (
            ("soft_link", "label", soft_link),
            ("nested_soft_link", "labels/target", soft_link),
            ("external_link", "label", external_link),
            ("group", "label", group),
            ("null_dataspace", "label", null_dataspace),
            ("empty_1d", "label", dataset(np.array([], dtype=np.int64))),
            ("empty_2d", "label", dataset(np.empty((0, 2), dtype=np.float32))),
            (
                "utf8_string",
                "label",
                dataset(np.array(["a", "b"], dtype=object), h5py.string_dtype()),
            ),
            ("bytes", "label", dataset(np.array([b"0", b"1"], dtype="S1"))),
            ("complex", "label", dataset(np.array([1 + 2j], dtype=np.complex64))),
            (
                "compound",
                "label",
                dataset(np.array([(1, 0.5)], dtype=[("cls", "i4"), ("score", "f4")])),
            ),
        )
        for case_name, label_key, populate in cases:
            with self.subTest(case=case_name), TemporaryDirectory() as tmpdir:
                h5_path = Path(tmpdir) / "bad.h5"
                with h5py.File(h5_path, "w") as h5f:
                    populate(h5f, label_key)

                self._assert_rejected(h5_path, label_key)

    def test_valid_label_is_returned_unchanged(self) -> None:
        cases = (
            ("scalar_int", "label", np.array(1, dtype=np.int64)),
            ("scalar_minus_100", "label", np.array(-100, dtype=np.int64)),
            ("scalar_bool", "label", np.array(True)),
            ("singleton_minus_100", "label", np.array([-100], dtype=np.int32)),
            ("singleton_float", "label", np.array([0.75], dtype=np.float32)),
            ("vector_uint8", "label", np.array([0, 2, 1, 3, 4], dtype=np.uint8)),
            ("vector_bool", "label", np.array([True, False, True])),
            (
                "array_2d_float",
                "label",
                np.array([[0.25, -100.0], [1.0, 0.0]], dtype=np.float64),
            ),
            ("nested", "labels/target", np.array([-100, 1], dtype=np.int64)),
        )
        for case_name, label_key, expected in cases:
            with self.subTest(case=case_name), TemporaryDirectory() as tmpdir:
                h5_path = Path(tmpdir) / "valid.h5"
                with h5py.File(h5_path, "w") as h5f:
                    h5f.create_dataset(label_key, data=expected)

                self._assert_label(h5_path, label_key, expected)

    def test_fixed_size_array_dtype_is_accepted(self) -> None:
        expected = np.array([[-100, 1], [0, -100]], dtype=np.int32)
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "array_dtype.h5"
            with h5py.File(h5_path, "w") as h5f:
                dset = h5f.create_dataset(
                    "label", shape=(2,), dtype=np.dtype((np.int32, (2,)))
                )
                dset[...] = expected

            self._assert_label(h5_path, "label", expected)

    def test_empty_and_dot_path_parts_are_skipped(self) -> None:
        expected = np.array([-100, 1], dtype=np.int64)
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "nested.h5"
            with h5py.File(h5_path, "w") as h5f:
                h5f.create_dataset("labels/target", data=expected)

            for label_key in ("./labels/target", "labels//target"):
                with self.subTest(label_key=label_key):
                    self._assert_label(h5_path, label_key, expected)

    def test_malformed_path_is_rejected(self) -> None:
        cases = (
            ("root_only", "/"),
            ("root_as_dot", "./"),
            ("empty", ""),
            ("dataset_as_parent", "label/target"),
            ("nul_existing", "label\x00ignored"),
            ("nul_absent", "missing_label\x00ignored"),
            ("surrogate_leaf", "missing_parent/\ud800"),
            ("surrogate_parent", "missing_parent/\udfff/target"),
        )
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "bad_paths.h5"
            with h5py.File(h5_path, "w") as h5f:
                h5f.create_dataset("label", data=np.array([0, 1]))

            for case_name, label_key in cases:
                with self.subTest(case=case_name):
                    self._assert_rejected(h5_path, label_key)

    def test_virtual_and_external_datasets_are_rejected_before_reading(self) -> None:
        def external(h5f: h5py.File, key: str) -> None:
            h5f.create_dataset(
                key,
                shape=(2,),
                dtype=np.int32,
                external=[("missing_raw.bin", 0, 8)],
            )

        for storage, populate in (("virtual", _add_virtual), ("external", external)):
            with TemporaryDirectory() as tmpdir:
                h5_path = Path(tmpdir) / f"{storage}.h5"
                with h5py.File(h5_path, "w") as h5f:
                    populate(h5f, "label")
                    h5f["hard_link"] = h5f["label"]

                for label_key in ("label", "hard_link"):
                    with (
                        self.subTest(storage=storage, label_key=label_key),
                        mock.patch.object(
                            h5py.Dataset,
                            "__getitem__",
                            side_effect=AssertionError("unexpected data read"),
                        ),
                    ):
                        self._assert_rejected(h5_path, label_key)


if __name__ == "__main__":
    unittest.main()

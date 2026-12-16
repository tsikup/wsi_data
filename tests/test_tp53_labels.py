from __future__ import annotations

import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import h5py
import numpy as np

from wsi_data.datasets.h5_reader import read_labeled_tp53, read_tp53


def _base_fixture() -> tuple[dict[str, np.ndarray], dict[str, np.generic]]:
    datasets = {
        "x_target": np.array(
            [
                [[[12, 34, 56], [78, 90, 123]], [[45, 67, 89], [210, 15, 250]]],
                [[[9, 18, 27], [36, 45, 54]], [[63, 72, 81], [90, 99, 108]]],
            ],
            dtype=np.uint8,
        ),
        "embeddings_model_target": np.array(
            [
                [0.5, -1.25, 2.0],
                [-0.75, 3.5, 0.125],
            ],
            dtype=np.float32,
        ),
        "coords_x": np.array([128, 512], dtype=np.int64),
        "coords_y": np.array([256, 64], dtype=np.int64),
    }
    spacings = {
        "spacing_target": np.float32(0.25),
    }
    return datasets, spacings


def _write_base_tp53(
    h5_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.generic]]:
    datasets, spacings = _base_fixture()
    with h5py.File(h5_path, "w") as h5f:
        for key, value in datasets.items():
            h5f.create_dataset(key, data=value)
        for key, value in spacings.items():
            h5f.attrs[key] = value
    return datasets, spacings


class TestTP53Labels(unittest.TestCase):
    def _assert_base_preserved(
        self,
        actual_datasets: dict[str, object],
        actual_spacings: dict[str, object],
        expected_datasets: dict[str, np.ndarray],
        expected_spacings: dict[str, np.generic],
        label_key: str,
    ) -> None:
        self.assertEqual(
            set(actual_datasets.keys()),
            set(expected_datasets.keys()) | {label_key},
        )
        self.assertEqual(set(actual_spacings.keys()), set(expected_spacings.keys()))

        for key, expected in expected_datasets.items():
            actual = actual_datasets[key]
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual, expected)

        for key, expected in expected_spacings.items():
            actual = actual_spacings[key]
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual, expected)

    def test_signatures_and_strict_wrapper_contract(self) -> None:
        labeled_params = inspect.signature(read_labeled_tp53).parameters
        self.assertEqual(
            list(labeled_params.keys()),
            ["path", "resolutions", "embedding_model", "label_key"],
        )
        self.assertEqual(
            labeled_params["path"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        for name in ("resolutions", "embedding_model", "label_key"):
            self.assertEqual(labeled_params[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(labeled_params[name].default, inspect.Parameter.empty)

        tp53_params = inspect.signature(read_tp53).parameters
        self.assertEqual(
            list(tp53_params.keys()),
            ["path", "resolutions", "embedding_model", "label_key", "require_label"],
        )
        self.assertEqual(
            tp53_params["path"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        for name in ("resolutions", "embedding_model", "label_key"):
            self.assertEqual(tp53_params[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(tp53_params[name].default, inspect.Parameter.empty)
        self.assertEqual(
            tp53_params["require_label"].kind, inspect.Parameter.KEYWORD_ONLY
        )
        self.assertIs(tp53_params["require_label"].default, True)

        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "sig_check.h5"
            _write_base_tp53(h5_path)
            with self.assertRaises(TypeError):
                read_labeled_tp53(
                    h5_path,
                    resolutions=("target",),
                    embedding_model="model",
                    label_key="tp53_label",
                    require_label=False,  # type: ignore[call-arg]
                )

    def test_genuinely_absent_label_strict_raises_and_inference_returns_none(
        self,
    ) -> None:
        cases = (
            ("top_level_absent", "tp53_label", None),
            ("nested_missing_parent", "labels/nested/tp53_label", None),
            ("nested_existing_parent_missing_leaf", "labels/tp53_label", "labels"),
        )
        for case_name, label_key, create_group in cases:
            with self.subTest(case=case_name), TemporaryDirectory() as tmpdir:
                h5_path = Path(tmpdir) / f"{case_name}.h5"
                expected_datasets, expected_spacings = _write_base_tp53(h5_path)
                with h5py.File(h5_path, "a") as h5f:
                    h5f.create_dataset(
                        "other_label", data=np.array([0, 1], dtype=np.int64)
                    )
                    if create_group is not None:
                        h5f.create_group(create_group)

                bytes_before = h5_path.read_bytes()
                h5_path.chmod(0o444)
                try:
                    with self.assertRaises(KeyError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        )
                    with self.assertRaises(KeyError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=True,
                        )
                    with self.assertRaises(KeyError):
                        read_labeled_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        )

                    datasets, spacings = read_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                        require_label=False,
                    )
                    self.assertEqual(h5_path.read_bytes(), bytes_before)
                finally:
                    h5_path.chmod(0o644)

                self._assert_base_preserved(
                    datasets,
                    spacings,
                    expected_datasets,
                    expected_spacings,
                    label_key,
                )
                self.assertIsNone(datasets[label_key])

    def test_malformed_present_label_raises_value_error_in_both_modes(self) -> None:
        def _add_dangling_soft_link(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f[key] = h5py.SoftLink("/nonexistent_target")

        def _add_nested_dangling_soft_link(
            h5f: h5py.File, key: str, _tmpdir: Path
        ) -> None:
            parent, leaf = key.split("/", 1)
            grp = h5f.create_group(parent)
            grp[leaf] = h5py.SoftLink("/nonexistent_target")

        def _add_dangling_external_link(
            h5f: h5py.File, key: str, tmpdir: Path
        ) -> None:
            h5f[key] = h5py.ExternalLink(str(tmpdir / "missing_ext.h5"), "/target")

        def _add_group(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_group(key)

        def _add_null_dataspace(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(key, dtype=np.int64)

        def _add_empty_1d(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(key, data=np.array([], dtype=np.int64))

        def _add_empty_2d(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(key, data=np.empty((0, 2), dtype=np.float32))

        def _add_utf8_string(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(
                key,
                data=np.array(["wt", "mut"], dtype=h5py.string_dtype(encoding="utf-8")),
            )

        def _add_bytes(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(key, data=np.array([b"0", b"1"], dtype="S1"))

        def _add_complex(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(
                key, data=np.array([1.0 + 2.0j, 3.0 + 0.0j], dtype=np.complex64)
            )

        def _add_compound(h5f: h5py.File, key: str, _tmpdir: Path) -> None:
            h5f.create_dataset(
                key,
                data=np.array([(1, 0.5)], dtype=[("cls", "i4"), ("score", "f4")]),
            )

        cases = (
            ("dangling_soft_link", "tp53_label", _add_dangling_soft_link),
            (
                "nested_dangling_soft_link",
                "labels/tp53_label",
                _add_nested_dangling_soft_link,
            ),
            ("dangling_external_link", "tp53_label", _add_dangling_external_link),
            ("group", "tp53_label", _add_group),
            ("null_dataspace", "tp53_label", _add_null_dataspace),
            ("empty_1d", "tp53_label", _add_empty_1d),
            ("empty_2d", "tp53_label", _add_empty_2d),
            ("utf8_string_dtype", "tp53_label", _add_utf8_string),
            ("bytes_dtype", "tp53_label", _add_bytes),
            ("complex_dtype", "tp53_label", _add_complex),
            ("compound_dtype", "tp53_label", _add_compound),
        )

        for case_name, label_key, populate in cases:
            with self.subTest(case=case_name), TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)
                h5_path = tmpdir_path / f"{case_name}.h5"
                _write_base_tp53(h5_path)
                with h5py.File(h5_path, "a") as h5f:
                    populate(h5f, label_key, tmpdir_path)

                with self.assertRaises(ValueError):
                    read_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                        require_label=True,
                    )
                with self.assertRaises(ValueError):
                    read_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                        require_label=False,
                    )
                with self.assertRaises(ValueError):
                    read_labeled_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                    )

    def test_valid_labels_unchanged_and_strict_wrapper_parity(self) -> None:
        cases = (
            ("scalar_int", "tp53_label", np.array(1, dtype=np.int64)),
            ("scalar_minus_100", "tp53_label", np.array(-100, dtype=np.int64)),
            ("scalar_bool", "tp53_label", np.array(True, dtype=np.bool_)),
            ("singleton_minus_100", "tp53_label", np.array([-100], dtype=np.int32)),
            ("singleton_float", "tp53_label", np.array([0.75], dtype=np.float32)),
            (
                "vector_uint8_no_row_constraint",
                "tp53_label",
                np.array([0, 2, 1, 3, 4], dtype=np.uint8),
            ),
            (
                "vector_bool_no_row_constraint",
                "tp53_label",
                np.array([True, False, True], dtype=np.bool_),
            ),
            (
                "array_2d_float_with_minus_100",
                "tp53_label",
                np.array(
                    [[0.25, -100.0, 0.75], [1.0, 0.0, -100.0], [0.5, 0.5, 0.0]],
                    dtype=np.float64,
                ),
            ),
            (
                "nested_valid_with_minus_100",
                "labels/tp53",
                np.array([-100, 1], dtype=np.int64),
            ),
        )

        for case_name, label_key, expected_label in cases:
            with self.subTest(case=case_name), TemporaryDirectory() as tmpdir:
                h5_path = Path(tmpdir) / f"{case_name}.h5"
                expected_datasets, expected_spacings = _write_base_tp53(h5_path)
                with h5py.File(h5_path, "a") as h5f:
                    h5f.create_dataset(label_key, data=expected_label)

                calls = (
                    (
                        "read_tp53_default",
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        ),
                    ),
                    (
                        "read_tp53_strict",
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=True,
                        ),
                    ),
                    (
                        "read_tp53_inference",
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=False,
                        ),
                    ),
                    (
                        "read_labeled_tp53",
                        read_labeled_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        ),
                    ),
                )

                for call_name, (datasets, spacings) in calls:
                    with self.subTest(call=call_name):
                        self._assert_base_preserved(
                            datasets,
                            spacings,
                            expected_datasets,
                            expected_spacings,
                            label_key,
                        )
                        actual_label = datasets[label_key]
                        self.assertIsInstance(actual_label, np.ndarray)
                        self.assertEqual(actual_label.dtype, expected_label.dtype)
                        self.assertEqual(actual_label.shape, expected_label.shape)
                        np.testing.assert_array_equal(actual_label, expected_label)

    def test_local_nested_label_path_variants_accepted(self) -> None:
        expected_label = np.array([-100, 1], dtype=np.int64)
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "nested_variants.h5"
            expected_datasets, expected_spacings = _write_base_tp53(h5_path)
            with h5py.File(h5_path, "a") as h5f:
                h5f.create_dataset("labels/target", data=expected_label)

            for label_key in ("./labels/target", "labels//target"):
                with self.subTest(label_key=label_key):
                    calls = (
                        (
                            "read_tp53_strict",
                            read_tp53(
                                h5_path,
                                resolutions=("target",),
                                embedding_model="model",
                                label_key=label_key,
                                require_label=True,
                            ),
                        ),
                        (
                            "read_tp53_inference",
                            read_tp53(
                                h5_path,
                                resolutions=("target",),
                                embedding_model="model",
                                label_key=label_key,
                                require_label=False,
                            ),
                        ),
                        (
                            "read_labeled_tp53",
                            read_labeled_tp53(
                                h5_path,
                                resolutions=("target",),
                                embedding_model="model",
                                label_key=label_key,
                            ),
                        ),
                    )
                    for call_name, (datasets, spacings) in calls:
                        with self.subTest(call=call_name):
                            self._assert_base_preserved(
                                datasets,
                                spacings,
                                expected_datasets,
                                expected_spacings,
                                label_key,
                            )
                            actual_label = datasets[label_key]
                            self.assertIsInstance(actual_label, np.ndarray)
                            self.assertEqual(actual_label.dtype, expected_label.dtype)
                            self.assertEqual(actual_label.shape, expected_label.shape)
                            np.testing.assert_array_equal(actual_label, expected_label)

    def test_nul_in_label_path_rejected_in_strict_and_inference(self) -> None:
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "nul_paths.h5"
            _write_base_tp53(h5_path)
            with h5py.File(h5_path, "a") as h5f:
                h5f.create_dataset(
                    "tp53_label", data=np.array([0, 1], dtype=np.int64)
                )

            cases = (
                ("existing_path_with_nul", "tp53_label\x00ignored"),
                ("absent_path_with_nul", "missing_label\x00ignored"),
            )
            for case_name, label_key in cases:
                with self.subTest(case=case_name):
                    with self.assertRaises(ValueError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=True,
                        )
                    with self.assertRaises(ValueError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=False,
                        )
                    with self.assertRaises(ValueError):
                        read_labeled_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        )

    def test_external_storage_and_virtual_label_datasets_rejected_before_reading(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir).resolve()
            h5_path = tmpdir_path / "nonlocal_storage.h5"
            _write_base_tp53(h5_path)
            ext_raw_path = tmpdir_path / "missing_external_label.bin"
            with h5py.File(h5_path, "a") as h5f:
                h5f.create_dataset(
                    "ext_storage_label",
                    shape=(2,),
                    dtype=np.int32,
                    external=[(str(ext_raw_path), 0, 8)],
                )
                vds_source = h5f.create_dataset(
                    "_vds_inert_source",
                    data=np.array([0, 1], dtype=np.int32),
                )
                layout = h5py.VirtualLayout(
                    shape=vds_source.shape, dtype=vds_source.dtype
                )
                layout[:] = h5py.VirtualSource(
                    ".",
                    vds_source.name,
                    shape=vds_source.shape,
                    dtype=vds_source.dtype,
                )
                h5f.create_virtual_dataset("vds_label", layout)

            cases = (
                ("external_raw_storage", "ext_storage_label"),
                ("virtual_dataset", "vds_label"),
            )
            for case_name, label_key in cases:
                with self.subTest(case=case_name):
                    with self.assertRaises(ValueError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=True,
                        )
                    with self.assertRaises(ValueError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=False,
                        )
                    with self.assertRaises(ValueError):
                        read_labeled_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        )

    def test_fixed_size_hdf5_array_element_label_dtype_accepted(self) -> None:
        label_key = "tp53_label"
        expected_label = np.array([[-100, 1], [0, -100]], dtype=np.int32)
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "array_element_dtype.h5"
            expected_datasets, expected_spacings = _write_base_tp53(h5_path)
            with h5py.File(h5_path, "a") as h5f:
                dset = h5f.create_dataset(
                    label_key,
                    shape=(2,),
                    dtype=np.dtype((np.int32, (2,))),
                )
                dset[...] = expected_label

            calls = (
                (
                    "read_tp53_strict",
                    read_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                        require_label=True,
                    ),
                ),
                (
                    "read_tp53_inference",
                    read_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                        require_label=False,
                    ),
                ),
                (
                    "read_labeled_tp53",
                    read_labeled_tp53(
                        h5_path,
                        resolutions=("target",),
                        embedding_model="model",
                        label_key=label_key,
                    ),
                ),
            )
            for call_name, (datasets, spacings) in calls:
                with self.subTest(call=call_name):
                    self._assert_base_preserved(
                        datasets,
                        spacings,
                        expected_datasets,
                        expected_spacings,
                        label_key,
                    )
                    actual_label = datasets[label_key]
                    self.assertIsInstance(actual_label, np.ndarray)
                    self.assertEqual(actual_label.dtype, np.int32)
                    self.assertEqual(actual_label.shape, (2, 2))
                    np.testing.assert_array_equal(
                        actual_label,
                        np.array([[-100, 1], [0, -100]], dtype=np.int32),
                    )

    def test_nonlocal_coords_x_as_label_rejected_before_any_dataset_read(
        self,
    ) -> None:
        def _replace_coords_x_with_virtual(h5f: h5py.File, _tmpdir: Path) -> None:
            del h5f["coords_x"]
            vds_source = h5f.create_dataset(
                "_vds_coords_x_source",
                data=np.array([128, 512], dtype=np.int64),
            )
            layout = h5py.VirtualLayout(
                shape=vds_source.shape, dtype=vds_source.dtype
            )
            layout[:] = h5py.VirtualSource(
                ".",
                vds_source.name,
                shape=vds_source.shape,
                dtype=vds_source.dtype,
            )
            h5f.create_virtual_dataset("coords_x", layout)

        def _replace_coords_x_with_external(h5f: h5py.File, tmpdir: Path) -> None:
            del h5f["coords_x"]
            ext_raw_path = tmpdir / "unused_external_coords_x.bin"
            h5f.create_dataset(
                "coords_x",
                shape=(2,),
                dtype=np.int64,
                external=[(str(ext_raw_path), 0, 16)],
            )

        storage_cases = (
            ("virtual_coords_x", _replace_coords_x_with_virtual),
            ("external_coords_x", _replace_coords_x_with_external),
        )
        for storage_name, replace_coords_x in storage_cases:
            with TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir).resolve()
                h5_path = tmpdir_path / f"{storage_name}.h5"
                _write_base_tp53(h5_path)
                with h5py.File(h5_path, "a") as h5f:
                    replace_coords_x(h5f, tmpdir_path)
                    h5f["tp53_label"] = h5f["coords_x"]

                for link_kind, label_key in (
                    ("direct", "coords_x"),
                    ("hard_link", "tp53_label"),
                ):
                    with (
                        self.subTest(storage=storage_name, link=link_kind),
                        mock.patch.object(
                            h5py.Dataset,
                            "__getitem__",
                            side_effect=AssertionError(
                                "unexpected h5py.Dataset data read"
                            ),
                        ),
                    ):
                        with self.assertRaises(ValueError):
                            read_tp53(
                                h5_path,
                                resolutions=("target",),
                                embedding_model="model",
                                label_key=label_key,
                                require_label=True,
                            )
                        with self.assertRaises(ValueError):
                            read_tp53(
                                h5_path,
                                resolutions=("target",),
                                embedding_model="model",
                                label_key=label_key,
                                require_label=False,
                            )
                        with self.assertRaises(ValueError):
                            read_labeled_tp53(
                                h5_path,
                                resolutions=("target",),
                                embedding_model="model",
                                label_key=label_key,
                            )

    def test_missing_parent_with_unpaired_surrogate_rejected_in_strict_and_inference(
        self,
    ) -> None:
        with TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "surrogate_paths.h5"
            _write_base_tp53(h5_path)

            cases = (
                ("missing_parent_surrogate_leaf", "missing_parent/\ud800"),
                (
                    "missing_parent_surrogate_nested",
                    "missing_parent/\udfff/tp53_label",
                ),
            )
            for case_name, label_key in cases:
                with self.subTest(case=case_name):
                    with self.assertRaises(ValueError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=True,
                        )
                    with self.assertRaises(ValueError):
                        read_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                            require_label=False,
                        )
                    with self.assertRaises(ValueError):
                        read_labeled_tp53(
                            h5_path,
                            resolutions=("target",),
                            embedding_model="model",
                            label_key=label_key,
                        )


if __name__ == "__main__":
    unittest.main()

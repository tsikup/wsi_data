"""Slide order, labels and survival columns of FeatureDatasetHDF5."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from wsi_data.datasets.h5_datasets import FeatureDatasetHDF5

COLUMNS = {"features_target": "features", "labels": "label"}
FAIR = {**COLUMNS, "labels_group": "group"}
SURVIVAL = {**COLUMNS, "survtime": "time", "event": "event"}
COLLATES = {
    "collate": FeatureDatasetHDF5.collate,
    "collate_fair": FeatureDatasetHDF5.collate_fair,
    "surv_collate": FeatureDatasetHDF5.surv_collate,
}


class FeatureFiles(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.folder = Path(tmpdir.name)

    def write(self, name: str, value: float = 0, **columns) -> Path:
        path = self.folder / f"{name}.h5"
        with h5py.File(path, "w") as f:
            f["features"] = np.full((2, 3), value, dtype=np.float32)
            f["time"], f["event"] = np.array([1.5]), np.array([1])
            for column, data in columns.items():
                f[column] = data
        return path

    def dataset(self, columns=COLUMNS, **settings) -> FeatureDatasetHDF5:
        return FeatureDatasetHDF5(str(self.folder), dict(columns), **settings)


class TestSlides(FeatureFiles):
    def test_slides_are_sorted_whatever_the_creation_order(self) -> None:
        names = ["d", "a", "c", "b", "f", "e"]
        for name in names:
            self.write(name, ord(name), label=[ord(name)])
        dataset = self.dataset()

        self.assertEqual([Path(slide).stem for slide in dataset.slides], sorted(names))
        for i, name in enumerate(sorted(names)):
            item = dataset[i]
            self.assertEqual(item["slide_name"], f"{name}.h5")
            self.assertEqual(item["labels"].tolist(), [ord(name)])
            self.assertEqual(item["features"]["features"].unique().tolist(), [ord(name)])
        self.assertEqual(dataset.get_labels().tolist(), [ord(name) for name in sorted(names)])

    def test_load_ram_is_removed(self) -> None:
        path = self.write("a", label=[1])
        with self.assertRaises(TypeError):
            self.dataset(load_ram=True)
        with self.assertRaises(TypeError):
            self.dataset().read_hdf5(str(path), load_ram=False)

    def test_multiresolution_counts_feature_columns_only(self) -> None:
        self.write("a", label=[1], group=[0])
        context = {"features_context": "features"}
        for columns, expected in ((COLUMNS, False), (FAIR, False), (SURVIVAL, False),
                                  ({**COLUMNS, **context}, True), ({"features_target": "features", **context}, True)):
            with self.subTest(columns=list(columns)):
                self.assertEqual(self.dataset(columns).multiresolution, expected)

    def test_workers(self) -> None:
        for i in range(4):
            self.write(f"s{i}", i, label=[i])
        dataset = self.dataset()
        dataset[0]
        for method in ("fork", "spawn"):
            with self.subTest(method=method):
                loader = DataLoader(dataset, batch_size=2, num_workers=2, collate_fn=dataset.collate,
                                    multiprocessing_context=method)
                batches = list(loader)
                self.assertEqual([b["labels"].tolist() for b in batches], [[[0], [1]], [[2], [3]]])
                self.assertEqual([b["index"].tolist() for b in batches], [[[0], [1]], [[2], [3]]])


class TestLabels(FeatureFiles):
    def readers(self, dataset):
        """Every public way to read the labels of the first slide."""
        return {
            "item": lambda: dataset[0]["labels"],
            "by name": lambda: dataset.get_item_on_slide_name("a.h5")[1],
            "get_labels": dataset.get_labels,
            "distribution": dataset.get_label_distribution,
        }

    def test_values_and_dtypes(self) -> None:
        cases = [
            # stored dtype, value, base_label, expected value, expected dtype
            ("bool", 1, 0, 1, torch.int64), ("bool", 0, 1, -1, torch.int64),
            ("uint8", 0, 0, 0, torch.uint8), ("uint8", 0, 1, -1, torch.int64),
            ("int8", -128, 0, -128, torch.int8), ("int8", -128, 1, -129, torch.int64),
            ("int32", 3, 0, 3, torch.int32), ("int32", 3, 1, 2, torch.int64),
            ("int64", -100, 0, -100, torch.int64), ("int64", -100, 1, -101, torch.int64),
            ("float32", 1.5, 0, 1.5, torch.float32), ("float32", 1.5, 1, 0.5, torch.float32),
        ]
        for dtype, value, base_label, expected, expected_dtype in cases:
            for shape in ((), (1,), (3,)):
                with self.subTest(dtype=dtype, base_label=base_label, shape=shape):
                    self.write("a", label=np.full(shape, value, dtype), group=np.full(shape, value, dtype))
                    dataset = self.dataset(FAIR, base_label=base_label)
                    item = dataset[0]
                    self.assertEqual(item["labels"].tolist(), [expected])
                    self.assertEqual(item["labels"].dtype, expected_dtype)
                    # Neither groups nor the stored labels are shifted.
                    self.assertEqual(item["labels_group"].tolist(), [value])
                    self.assertEqual(item["labels_group"].dtype, torch.from_numpy(np.zeros(1, dtype)).dtype)
                    self.assertEqual(dataset.get_labels().tolist(), [value])
                    self.assertEqual(dataset.get_labels().dtype, np.dtype(dtype))
                    self.assertEqual(dataset.n_groups, 1)

    def test_one_label_per_row(self) -> None:
        for dtype in ("<i8", ">i8"):
            with self.subTest(dtype=dtype):
                self.write("a", label=np.array([[4], [9]], dtype), group=np.array([[7], [8]], "<i8"))
                item = self.dataset({**FAIR, "labels": "/./label"}, base_label=1)[0]
                self.assertEqual(item["labels"].tolist(), [[3]])
                self.assertEqual(item["labels"].dtype, torch.int64)
                self.assertEqual(item["labels_group"].tolist(), [[7]])

    def test_a_missing_label_is_an_error_that_names_the_file(self) -> None:
        self.write("a", group=[0])
        for name, read in self.readers(self.dataset()).items():
            with self.subTest(name), self.assertRaisesRegex(KeyError, r"'label'.*a\.h5"):
                read()

    def test_a_missing_label_can_be_allowed_for_items(self) -> None:
        self.write("a", group=[0])
        readers = self.readers(self.dataset(require_label=False))
        self.assertIsNone(readers["item"]())
        self.assertIsNone(readers["by name"]())
        for name in ("get_labels", "distribution"):
            with self.subTest(name), self.assertRaises(KeyError):
                readers[name]()

    def test_labels_and_groups_are_independent(self) -> None:
        self.write("a", label=[1])
        with self.assertRaisesRegex(KeyError, "group"):
            self.dataset(FAIR)[0]
        with self.assertRaisesRegex(KeyError, "group"):
            self.dataset(FAIR).n_groups
        item = self.dataset(FAIR, require_label=False)[0]
        self.assertEqual(item["labels"].tolist(), [1])
        self.assertIsNone(item["labels_group"])

    def test_unconfigured_labels_are_none(self) -> None:
        self.write("a", label=[1], group=[0])
        item = self.dataset({"features_target": "features"})[0]
        self.assertIsNone(item["labels"])
        self.assertIsNone(item["labels_group"])

    def test_malformed_labels_are_errors_even_if_labels_are_optional(self) -> None:
        malformed = {
            "bytes": np.array([b"x"]),
            "text": np.array(["x"], dtype=h5py.string_dtype()),
            "empty": np.array([], dtype=np.int64),
            "soft link": h5py.SoftLink("/event"),
            "broken link": h5py.SoftLink("/nothing"),
            "external link": h5py.ExternalLink("other.h5", "/label"),
        }
        for name in [*malformed, "group", "virtual"]:
            path = self.write("a", **({"label": malformed[name]} if name in malformed else {}))
            with h5py.File(path, "a") as f:
                if name == "group":
                    f["label/inner"] = [1]
                if name == "virtual":
                    layout = h5py.VirtualLayout(shape=(1,), dtype=np.int64)
                    layout[:] = h5py.VirtualSource(f["event"])
                    f.create_virtual_dataset("label", layout)
            for require_label in (True, False):
                for reader, read in self.readers(self.dataset(require_label=require_label)).items():
                    with self.subTest(name, reader=reader, require_label=require_label):
                        with self.assertRaises(ValueError):
                            read()
                groups = self.dataset(
                    {"features_target": "features", "labels_group": "label"}, require_label=require_label
                )
                for reader, read in (("item", lambda: groups[0]), ("n_groups", lambda: groups.n_groups)):
                    with self.subTest(name, group_reader=reader, require_label=require_label):
                        with self.assertRaises(ValueError):
                            read()


class TestBatches(FeatureFiles):
    def batch(self, collate: str, require_label: bool, *labeled: bool):
        for i, has_label in enumerate(labeled):
            self.write(f"s{i}", i, **({"label": [i + 5], "group": [i]} if has_label else {}))
        columns = {**FAIR, **SURVIVAL} if collate == "surv_collate" else FAIR
        dataset = self.dataset(columns, require_label=require_label)
        return COLLATES[collate]([dataset[i] for i in range(len(dataset))])

    def test_labeled(self) -> None:
        for collate in COLLATES:
            with self.subTest(collate):
                batch = self.batch(collate, True, True, True)
                self.assertEqual(batch["labels"].tolist(), [[5], [6]])
                if collate == "collate_fair":
                    self.assertEqual(batch["labels_group"].tolist(), [[0], [1]])

    def test_unlabeled(self) -> None:
        for collate in COLLATES:
            with self.subTest(collate):
                with self.assertRaises(KeyError):
                    self.batch(collate, True, False, False)
                batch = self.batch(collate, False, False, False)
                self.assertIsNone(batch["labels"])
                self.assertIsNone(batch.get("labels_group"))
                self.assertEqual(batch["slide_name"], ["s0.h5", "s1.h5"])

    def test_partly_labeled(self) -> None:
        for collate in COLLATES:
            with self.subTest(collate), self.assertRaisesRegex(ValueError, r"\['s1\.h5'\]"):
                self.batch(collate, False, True, False)


    def test_only_the_group_is_missing(self) -> None:
        self.write("s0", label=[5], group=[0])
        self.write("s1", label=[6])
        dataset = self.dataset(FAIR, require_label=False)
        items = [dataset[0], dataset[1]]
        with self.assertRaisesRegex(ValueError, r"\['s1\.h5'\]"):
            dataset.collate_fair(items)
        batch = dataset.collate_fair(items[1:])
        self.assertEqual(batch["labels"].tolist(), [[6]])
        self.assertIsNone(batch["labels_group"])


class TestSurvival(FeatureFiles):
    def test_items(self) -> None:
        self.write("a", label=[1], status=[7])
        for extra in ({}, {"status": "status"}):
            with self.subTest(extra=extra):
                item = self.dataset({**SURVIVAL, **extra})[0]
                self.assertEqual(item["survtime"].tolist(), [1.5])
                self.assertEqual(item["event"].tolist(), [1])
                self.assertEqual(set(item["features"]), {"features"})

    def test_both_columns_are_needed(self) -> None:
        self.write("a", label=[1])
        for keys in (["survtime"], ["event"], ["status"], ["survtime", "status"], ["event", "status"]):
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "survtime"):
                self.dataset({**COLUMNS, **{key: "event" for key in keys}})


if __name__ == "__main__":
    unittest.main()

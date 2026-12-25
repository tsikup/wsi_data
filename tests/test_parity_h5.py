"""HDF5 image dataset behaviour against the B5 references."""
import unittest
from unittest import mock

from parity.cases_h5 import c_h5_01, c_h5_02, c_h5_03, c_h5_04, c_h5_05
from parity.compare import compare_case
from parity.references import load_references
from parity.runner import check_case
from wsi_data.datasets.h5_datasets import DatasetHDF5


class TestFeatureDatasetParity(unittest.TestCase):
    def test_dataset(self) -> None:
        check_case(self, "C-H5-01", c_h5_01, ("read_hdf5_load_ram_false",))

    def test_collate(self) -> None:
        check_case(self, "C-H5-02", c_h5_02)


class TestImageDatasetParity(unittest.TestCase):
    def test_single_file(self) -> None:
        check_case(self, "C-H5-03", c_h5_03)

    def test_base_dataset(self) -> None:
        check_case(self, "C-H5-04", c_h5_04, ("single_res_cls.result.label_dist_fig",))

    def test_subclasses(self) -> None:
        check_case(self, "C-H5-05", c_h5_05)

    def test_a_changed_pixel_is_not_covered_by_the_approved_differences(self) -> None:
        to_tensors = DatasetHDF5._to_tensors

        def change_one_pixel(dataset, image, mask):
            image, mask = to_tensors(dataset, image, mask)
            for tile in image.values() if isinstance(image, dict) else [image]:
                tile[0, 0, 0] = 1 - tile[0, 0, 0]
            return image, mask

        reference = load_references()["C-H5-05"]["trials"]["seed0_a"]
        with mock.patch.object(DatasetHDF5, "_to_tensors", change_one_pixel):
            output = c_h5_05()
        actual = {"status": "ok", "output": output, "exception": None, "mutations": {}, "inplace_mutations": {}}
        failures = {f.path for f in compare_case("C-H5-05", "seed0_a", reference, actual).failures}
        for case in ("classification_single", "image_only_single", "image_only_multires"):
            self.assertTrue(any(path.startswith(f"output.{case}.result.item0") for path in failures), case)


if __name__ == "__main__":
    unittest.main()

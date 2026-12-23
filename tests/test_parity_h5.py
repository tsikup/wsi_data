"""HDF5 image dataset behaviour against the B5 references."""
import unittest

from parity.cases_h5 import c_h5_04, c_h5_05
from parity.runner import check_case


class TestImageDatasetParity(unittest.TestCase):
    def test_base_dataset(self) -> None:
        check_case(self, "C-H5-04", c_h5_04, ("single_res_cls.result.label_dist_fig",))

    def test_subclasses(self) -> None:
        check_case(self, "C-H5-05", c_h5_05)


if __name__ == "__main__":
    unittest.main()

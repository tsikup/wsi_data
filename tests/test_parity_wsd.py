"""Slide image and slide file behaviour against the B5 references."""
import unittest

from parity.cases_wsd import c_wsd_01, c_wsd_02
from parity.runner import check_case


class TestSlideParity(unittest.TestCase):
    def test_slide_images(self) -> None:
        check_case(self, "C-WSD-01", c_wsd_01)

    def test_slide_files(self) -> None:
        check_case(self, "C-WSD-02", c_wsd_02)


if __name__ == "__main__":
    unittest.main()

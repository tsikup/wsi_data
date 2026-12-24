"""Slide image and slide file behaviour against the B5 references."""
import unittest

from parity.cases_drawing import c_wsd_08
from parity.cases_wsd import c_wsd_01, c_wsd_02, c_wsd_03, c_wsd_05, c_wsd_07
from parity.runner import check_case


class TestSlideParity(unittest.TestCase):
    def test_slide_images(self) -> None:
        check_case(self, "C-WSD-01", c_wsd_01)

    def test_slide_files(self) -> None:
        check_case(self, "C-WSD-02", c_wsd_02)

    def test_patch_and_sample_samplers(self) -> None:
        check_case(self, "C-WSD-05", c_wsd_05)

    def test_file_selection(self) -> None:
        check_case(self, "C-WSD-07", c_wsd_07)

    def test_annotation_tiles(self) -> None:
        check_case(self, "C-WSD-03", c_wsd_03)

    def test_drawing_and_cropping(self) -> None:
        check_case(self, "C-WSD-08", c_wsd_08)


if __name__ == "__main__":
    unittest.main()

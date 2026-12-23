"""Tile dataset and augmentation behaviour against the B5 references."""
import unittest

from parity.cases_tiles import c_aug_01, c_aug_04, c_wsi_01
from parity.runner import check_case


class TestTileParity(unittest.TestCase):
    def test_replace_background(self) -> None:
        check_case(self, "C-AUG-01", c_aug_01)

    def test_augmentor(self) -> None:
        # These differ through albumentations 2, not he_preprocessing; Batch 4 ports them.
        excluded = ("train_stain_enabled", "train_no_stain", "train_no_stain_additional_targets")
        check_case(self, "C-AUG-04", c_aug_04, excluded)

    def test_tile_dataset(self) -> None:
        check_case(self, "C-WSI-01", c_wsi_01)


if __name__ == "__main__":
    unittest.main()

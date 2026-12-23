"""Slide image and slide file behaviour against the B5 references."""
import random
import unittest

import numpy as np
import torch

from parity.cases_wsd import c_wsd_01, c_wsd_02
from parity.compare import compare_case
from parity.references import load_references

SEEDS = {"seed0_a": 0, "seed0_b": 0, "seed1": 1}


class TestSlideParity(unittest.TestCase):
    def check(self, case: str, body) -> None:
        references = load_references()[case]["trials"]
        for trial, seed in SEEDS.items():
            with self.subTest(trial=trial):
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                actual = {
                    "status": "ok",
                    "output": body(),
                    "exception": None,
                    "mutations": {},
                    "inplace_mutations": {},
                }
                compare_case(case, trial, references[trial], actual).check()

    def test_slide_images(self) -> None:
        self.check("C-WSD-01", c_wsd_01)

    def test_slide_files(self) -> None:
        self.check("C-WSD-02", c_wsd_02)


if __name__ == "__main__":
    unittest.main()

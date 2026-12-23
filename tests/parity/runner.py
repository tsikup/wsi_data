"""Run a ported case body for each reference trial and compare it."""
from __future__ import annotations

import random
from typing import Any, Callable
import unittest

import numpy as np
import torch

from parity.compare import compare_case
from parity.references import load_references

SEEDS = {"seed0_a": 0, "seed0_b": 0, "seed1": 1}


def check_case(test: unittest.TestCase, case: str, body: Callable[[], Any], excluded: tuple[str, ...] = ()) -> None:
    """Compare body() with every trial; excluded names the top-level outputs that body() leaves out."""
    references = load_references()[case]["trials"]
    for trial, seed in SEEDS.items():
        with test.subTest(trial=trial):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            actual = {"status": "ok", "output": body(), "exception": None, "mutations": {}, "inplace_mutations": {}}
            reference = dict(references[trial])
            if excluded:
                output = dict(reference["output"])
                for name in excluded:
                    del output[name]
                reference["output"] = output
            compare_case(case, trial, reference, actual).check()

"""Run a ported case body for each reference trial and compare it."""
from __future__ import annotations

import copy
import random
from typing import Any, Callable
import unittest

import numpy as np
import torch

from parity.compare import compare_case
from parity.references import load_references

SEEDS = {"seed0_a": 0, "seed0_b": 0, "seed1": 1}


def check_case(test: unittest.TestCase, case: str, body: Callable[[], Any], excluded: tuple[str, ...] = ()) -> None:
    """Compare body() with every trial; excluded names the outputs (dotted paths) that body() leaves out."""
    references = load_references()[case]["trials"]
    for trial, seed in SEEDS.items():
        with test.subTest(trial=trial):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            actual = {"status": "ok", "output": body(), "exception": None, "mutations": {}, "inplace_mutations": {}}
            reference = dict(references[trial])
            if excluded:
                reference["output"] = copy.deepcopy(reference["output"])
                for name in excluded:
                    *parents, last = name.split(".")
                    output = reference["output"]
                    for parent in parents:
                        output = output[parent]
                    del output[last]
            compare_case(case, trial, reference, actual).check()

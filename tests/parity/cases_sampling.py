"""The C-SAMP-01 case body, ported unchanged from the frozen B5 capture script."""
from __future__ import annotations

from typing import Any

import numpy as np

from parity.cases_tiles import observe
from parity.cases_wsd import qualname, snap


class _LabelDistDataset:
    """Synthetic dataset exposing get_label_distribution(label_key=...)."""

    def __init__(self, counts: Any, labels: Any, expected_key: str = "labels") -> None:
        self._counts = counts
        self._labels = labels
        self._expected_key = expected_key

    def get_label_distribution(self, label_key: str = "labels") -> tuple[Any, Any]:
        if label_key != self._expected_key:
            raise KeyError(label_key)
        return self._counts, self._labels


class _IncompatibleDistDataset:
    """Synthetic dataset whose get_label_distribution takes no label_key argument."""

    def get_label_distribution(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0, 1]), np.array([2, 2])


def c_samp_01() -> dict[str, Any]:
    """C-SAMP-01: get_weighted_random_sampler."""
    from wsi_data.samplers.balanced import get_weighted_random_sampler

    def _run(counts: Any, labels: Any, label_key: str, replacement: bool, expected_key: str = "labels") -> dict[str, Any]:
        ds = _LabelDistDataset(counts, labels, expected_key=expected_key)
        s = get_weighted_random_sampler(ds, label_key=label_key, replacement=replacement)
        return {
            "sampler_type": qualname(s),
            "weights": snap(s.weights),
            "num_samples": int(s.num_samples),
            "replacement": bool(s.replacement),
            "drawn": [int(i) for i in s],
        }

    return {
        "imbalanced_replacement_true": observe(
            _run, (np.array([0, 1]), np.array([1, 4])), np.array([0, 1, 1, 1, 1]), "labels", True
        ),
        "imbalanced_replacement_false": observe(
            _run, (np.array([0, 1]), np.array([1, 4])), np.array([0, 1, 1, 1, 1]), "labels", False
        ),
        "list_counts_custom_key": observe(
            _run, ([0, 1], [2, 3]), [0, 1, 0, 1, 1], "target", True, "target"
        ),
        "single_class": observe(
            _run, (np.array([0]), np.array([4])), np.array([0, 0, 0, 0]), "labels", True
        ),
        "zero_count_class": observe(
            _run, (np.array([0, 1]), np.array([0, 3])), np.array([1, 1, 1]), "labels", True
        ),
        "empty_dataset": observe(
            _run, (np.array([]), np.array([])), np.array([]), "labels", True
        ),
        "incompatible_no_kwarg": observe(lambda: get_weighted_random_sampler(_IncompatibleDistDataset())),
        "missing_method": observe(lambda: get_weighted_random_sampler(123)),
    }

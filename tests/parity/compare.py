"""Exact comparison of a candidate trial with a B5 reference trial.

Everything is exact by default: types, dtypes, shapes, values, keys, lengths and order,
with NaN equal to NaN. The only relaxations are, per call and per exact path, an
absolute float tolerance and a validity mask; the approved C-WSD-07 order reversals;
and the entries in approved_differences.toml.
"""

from __future__ import annotations

import datetime
import hashlib
import math
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .references import REFERENCE_IDS, TRIALS

APPROVED_DIFFERENCES = Path(__file__).with_name("approved_differences.toml")
_STATUSES = ("ok", "exception")
_TRIAL_FIELDS = ("output", "exception", "mutations", "inplace_mutations")

_WSD07 = "C-WSD-07"
_WSD07_SLIDES = ("<TMP>/slides/case_a.synthetic", "<TMP>/slides/case_b.synthetic")
_WSD07_ANNOTATIONS = ("<TMP>/anns/case_a.geojson", "<TMP>/anns/case_b.geojson")
# Each group of file pairs may reverse as a whole, independently of the other group.
_WSD07_GROUPS = (
    (_WSD07_SLIDES, (
        "output.factory_sources_from_paths.all.result",
        "output.folder_factory.mrwsi_str.result",
        "output.get_files.matched.result[0]",
        "output.get_files.mismatched.result[0]",
    )),
    (_WSD07_ANNOTATIONS, (
        "output.folder_factory.wsa_str.result",
        "output.get_files.matched.result[1]",
    )),
)
_WSD07_ASSOCIATIONS = {
    case: {"wsi": [slide], "wsa": [annotation]}
    for case, slide, annotation in zip(("case_a", "case_b"), _WSD07_SLIDES, _WSD07_ANNOTATIONS)
}


class Difference(NamedTuple):
    """One mismatch. ``expected`` and ``actual`` identify the two values exactly."""

    path: str
    detail: str
    expected: str
    actual: str

    def __str__(self) -> str:
        return f"{self.path}: {self.detail}"


class ValidMask(NamedTuple):
    """Reference and candidate masks for one array path; True marks valid elements.

    A mask covers the leading axes of the array and applies to all trailing axes, so an
    (H, W) mask fits an (H, W, C) image. The two masks must be identical.
    """

    expected: np.ndarray
    actual: np.ndarray


class ApprovedDifference(NamedTuple):
    case: str
    trials: tuple[str, ...]
    path: str
    expected: str
    actual: str
    reason: str
    step: str
    approved: datetime.date


class Comparison(NamedTuple):
    """``raw`` keeps every mismatch in order; the other fields say how each was judged.

    ``failures`` also holds stale approvals, unused options and broken C-WSD-07 rules.
    """

    case: str
    trial: str
    raw: tuple[Difference, ...]
    reordered: tuple[Difference, ...]
    approved: tuple[Difference, ...]
    failures: tuple[Difference, ...]

    def check(self) -> None:
        if self.failures:
            lines = "\n".join(
                f"  {item}\n    expected = {item.expected}\n    actual   = {item.actual}"
                for item in self.failures
            )
            raise AssertionError(f"{self.case} {self.trial}: {len(self.failures)} difference(s)\n{lines}")


def compare_case(
    case: str,
    trial: str,
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    tolerances: Mapping[str, float] | None = None,
    masks: Mapping[str, ValidMask] | None = None,
    approved: Iterable[ApprovedDifference] | None = None,
) -> Comparison:
    """Compare two trial records; ``approved`` defaults to the versioned record."""
    if case not in REFERENCE_IDS or trial not in TRIALS:
        raise ValueError(f"Unknown reference trial: {case!r} {trial!r}")
    unused_tolerances, unused_masks = dict(tolerances or {}), dict(masks or {})
    # The comparison removes each option it uses, so a mistyped or unsuitable path cannot go unnoticed.
    raw = tuple(_compare_trials(expected, actual, unused_tolerances, unused_masks))
    reordered = _wsd07_reversals(raw) if case == _WSD07 else set()
    remaining = [item for item in raw if item not in reordered]

    if approved is None:
        approved = load_approved_differences()
    entries = {
        (entry.path, entry.expected, entry.actual)
        for entry in approved
        if entry.case == case and trial in entry.trials
    }
    accepted = [item for item in remaining if (item.path, item.expected, item.actual) in entries]
    failures = [item for item in remaining if item not in accepted]
    stale = entries - {(item.path, item.expected, item.actual) for item in accepted}
    failures += [
        Difference(path, "stale approved difference (it no longer occurs)", old, new)
        for path, old, new in sorted(stale)
    ]
    # Failures added from here on are not in ``raw`` and cannot be approved.
    failures += [
        Difference(path, "tolerance does not name a compared float", "float", "none") for path in unused_tolerances
    ]
    failures += [Difference(path, "mask does not name a compared array", "ndarray", "none") for path in unused_masks]
    if case == _WSD07:
        for label, record in (("expected", expected), ("actual", actual)):
            failures += _wsd07_invariant_failures(label, record)
    return Comparison(
        case, trial, raw, tuple(item for item in raw if item in reordered), tuple(accepted), tuple(failures)
    )


def _compare_trials(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    tolerances: dict[str, float],
    masks: dict[str, ValidMask],
) -> list[Difference]:
    for label, trial in (("expected", expected), ("actual", actual)):
        if set(trial) != {"status", *_TRIAL_FIELDS}:
            raise ValueError(f"{label} trial has unexpected fields: {sorted(trial)}")
        if type(trial["status"]) is not str or trial["status"] not in _STATUSES:
            raise ValueError(f"{label} trial status must be one of {_STATUSES}: {trial['status']!r}")
        for field in _TRIAL_FIELDS:
            describe(trial[field], field)  # Rejects unsupported values.
    for path, tolerance in tolerances.items():
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"{path}: tolerance must be finite and non-negative")

    out: list[Difference] = []
    fields: tuple[str, ...] = _TRIAL_FIELDS
    if expected["status"] != actual["status"]:
        outcomes = ([t["status"], t["output"], t["exception"]] for t in (expected, actual))
        detail = f"mismatch ({expected['status']!r} != {actual['status']!r})"
        out.append(_difference("status", detail, *outcomes))
        fields = ("mutations", "inplace_mutations")
    for field in fields:
        _compare(expected[field], actual[field], field, tolerances, masks, out)
    return out


def _child(path: str, key: str) -> str:
    # Quote keys containing path syntax so that two locations never share a path.
    # "#" is reserved for the "#mask" suffix of mask mismatches.
    return f"{path}[{key!r}]" if set(key) & set(".[]#") else f"{path}.{key}"


def describe(value: Any, path: str = "$") -> str:
    """Identify a supported value exactly; arrays by dtype, shape and SHA256."""
    if type(value) is np.ndarray and value.dtype.kind in "biuf":
        return f"ndarray {value.dtype.str} {value.shape} sha256:{hashlib.sha256(value.tobytes()).hexdigest()}"
    if type(value) is dict and all(type(key) is str for key in value):
        items = ", ".join(f"{key!r}: {describe(value[key], _child(path, key))}" for key in sorted(value))
        return "{" + items + "}"
    if type(value) in (list, tuple):
        items = ", ".join(describe(item, f"{path}[{index}]") for index, item in enumerate(value))
        return f"[{items}]" if type(value) is list else f"({items})"
    if value is None or type(value) in (bool, int, float, str):
        return repr(value)
    kind = f"ndarray of {value.dtype}" if type(value) is np.ndarray else type(value).__name__
    raise TypeError(f"{path}: unsupported value: {kind}")


def _difference(path: str, detail: str, expected: Any, actual: Any) -> Difference:
    return Difference(path, detail, describe(expected), describe(actual))


def _value_difference(path: str, expected: Any, actual: Any) -> Difference:
    return _difference(path, f"value mismatch ({expected!r} != {actual!r})", expected, actual)


def _compare(
    expected: Any,
    actual: Any,
    path: str,
    tolerances: dict[str, float],
    masks: dict[str, ValidMask],
    out: list[Difference],
) -> None:
    is_array = type(expected) is np.ndarray
    # A mask cannot apply when only one side is an array; it is then reported as unused.
    mask = masks.pop(path, None) if is_array and type(actual) is np.ndarray else None

    if type(expected) is not type(actual):
        detail = f"type mismatch ({type(expected).__name__} != {type(actual).__name__})"
        out.append(_difference(path, detail, expected, actual))
    elif is_array:
        _compare_arrays(expected, actual, path, tolerances, mask, out)
    elif type(expected) is float:
        tolerance = tolerances.pop(path, 0.0)
        if not _close(np.float64(expected), np.float64(actual), tolerance).all():
            out.append(_value_difference(path, expected, actual))
    elif type(expected) in (list, tuple):
        if len(expected) != len(actual):
            # Shared items are compared, and approved, on their own.
            shared = min(len(expected), len(actual))
            shown = (f"length {len(items)}, unmatched {describe(items[shared:])}" for items in (expected, actual))
            out.append(Difference(path, f"length mismatch ({len(expected)} != {len(actual)})", *shown))
        for index, (left, right) in enumerate(zip(expected, actual)):
            _compare(left, right, f"{path}[{index}]", tolerances, masks, out)
    elif type(expected) is dict:
        missing = {key: expected[key] for key in sorted(expected.keys() - actual.keys())}
        extra = {key: actual[key] for key in sorted(actual.keys() - expected.keys())}
        if missing or extra:
            detail = f"keys mismatch (missing={list(missing)}, extra={list(extra)})"
            out.append(_difference(path, detail, missing, extra))
        for key in sorted(expected.keys() & actual.keys()):
            _compare(expected[key], actual[key], _child(path, key), tolerances, masks, out)
    elif expected != actual:
        out.append(_value_difference(path, expected, actual))


def _compare_arrays(
    expected: np.ndarray,
    actual: np.ndarray,
    path: str,
    tolerances: dict[str, float],
    mask: ValidMask | None,
    out: list[Difference],
) -> None:
    valid: Any = np.True_
    scope = ""
    if mask is not None:
        _check_mask(mask.expected, expected, path)
        if describe(mask.expected) == describe(mask.actual):
            valid = mask.expected.reshape(mask.expected.shape + (1,) * (expected.ndim - mask.expected.ndim))
            scope = f" where {describe(mask.expected)}"
        else:  # Values are then compared everywhere.
            out.append(_difference(f"{path}#mask", "valid mask mismatch", mask.expected, mask.actual))
            scope = f" where {describe(mask.expected)} != {describe(mask.actual)}"
    same_layout = True
    for name in ("dtype", "shape"):
        left, right = getattr(expected, name), getattr(actual, name)
        if left != right:
            same_layout = False
            # Naming the property gives dtype and shape mismatches separate approvals. They identify
            # the whole arrays, because values are not compared once the layout differs.
            shown = (f"{name} of {describe(array)}{scope}" for array in (expected, actual))
            out.append(Difference(path, f"{name} mismatch ({left} != {right})", *shown))
    if not same_layout:
        return
    tolerance = tolerances.pop(path, 0.0) if expected.dtype.kind == "f" else 0.0
    if not (_close(expected, actual, tolerance) | ~valid).all():
        # Describe the valid elements and the mask, so that approvals depend on nothing else.
        shown = (describe(np.where(valid, array, 0).astype(array.dtype)) + scope for array in (expected, actual))
        out.append(Difference(path, "array value mismatch", *shown))


def _check_mask(mask: Any, array: np.ndarray, path: str) -> None:
    if type(mask) is not np.ndarray or mask.dtype != np.bool_:
        raise TypeError(f"{path}: valid mask must be a boolean ndarray")
    if mask.ndim == 0 or mask.shape != array.shape[: mask.ndim]:
        raise ValueError(f"{path}: mask shape {mask.shape} does not cover the leading axes of {array.shape}")
    if not mask.any():
        raise ValueError(f"{path}: valid mask selects no elements")


def _close(expected: Any, actual: Any, tolerance: float) -> Any:
    """Elementwise equality with NaN equal to NaN; infinities never fall within a tolerance."""
    equal = (expected == actual) | (np.isnan(expected) & np.isnan(actual))
    if tolerance:
        with np.errstate(invalid="ignore", over="ignore"):
            gap = np.abs(np.asarray(expected, np.longdouble) - np.asarray(actual, np.longdouble))
        equal = equal | (np.isfinite(expected) & np.isfinite(actual) & (gap <= tolerance))
    return equal


def _wsd07_reversals(raw: tuple[Difference, ...]) -> set[Difference]:
    """Return the raw differences explained by whole-group reversals of the known pairs."""
    accepted: set[Difference] = set()
    for known, pairs in _WSD07_GROUPS:
        for first, second in (known, known[::-1]):
            reversal = {_value_difference(f"{pair}[0].path", first, second) for pair in pairs}
            reversal |= {_value_difference(f"{pair}[1].path", second, first) for pair in pairs}
            if reversal <= set(raw):
                accepted |= reversal
    return accepted


def _wsd07_invariant_failures(label: str, trial: Mapping[str, Any]) -> list[Difference]:
    """Check one trial on its own, as B5 does; these failures cannot be approved."""
    failures = []
    if trial["status"] != "ok":
        failures.append(_difference("status", f"{label} trial did not succeed", "ok", trial["status"]))
    for known, pairs in _WSD07_GROUPS:
        orders = []
        for pair in pairs:
            items = _lookup(trial, pair)
            valid = type(items) is list and all(type(item) is dict for item in items)
            orders.append([item.get("path") for item in items] if valid else None)
        if orders[0] not in (list(known), list(known[::-1])) or orders.count(orders[0]) != len(orders):
            detail = f"{label} order is not one consistent order of the two known paths"
            failures.append(_difference(", ".join(pairs), detail, list(known), orders))

    matched = "output.create_batch_sampler.matched"
    status = _lookup(trial, f"{matched}.status")
    if status != "ok":
        failures.append(_difference(f"{matched}.status", f"{label} matched sampling did not succeed", "ok", status))
    path = f"{matched}.result.associations"
    try:
        found = {
            case: {
                kind: [item["path"] for item in items] if type(items) is list else None
                for kind, items in entry.items()
            }
            for case, entry in _lookup(trial, path).items()
        }
    except (AttributeError, KeyError, TypeError):
        found = None
    if found != _WSD07_ASSOCIATIONS:
        detail = f"{label} case_a/case_b associations are missing or changed"
        failures.append(_difference(path, detail, _WSD07_ASSOCIATIONS, found))
    return failures


def _lookup(value: Any, path: str) -> Any:
    """Return the value at a simple path such as ``output.a.b[0]``, or None if it is absent."""
    for part in path.replace("[", ".").replace("]", "").split("."):
        try:
            value = value[int(part) if part.isdigit() else part]
        except (IndexError, KeyError, TypeError):
            return None
    return value


def load_approved_differences(path: Path = APPROVED_DIFFERENCES) -> tuple[ApprovedDifference, ...]:
    """Read and strictly validate the approved-difference record."""
    record = tomllib.loads(path.read_text(encoding="utf-8"))
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError(f"{path}: schema_version must be 1")
    if not record.keys() <= {"schema_version", "difference"} or type(record.get("difference", [])) is not list:
        raise ValueError(f"{path}: only schema_version and [[difference]] tables are allowed")
    entries, seen = [], set()
    for number, table in enumerate(record.get("difference", []), start=1):
        where = f"{path}: difference {number}"
        if set(table) != set(ApprovedDifference._fields):
            raise ValueError(f"{where}: keys must be exactly {', '.join(ApprovedDifference._fields)}")
        for field in ("case", "path", "expected", "actual", "reason", "step"):
            if type(table[field]) is not str or not table[field].strip():
                raise ValueError(f"{where}: {field} must be a non-empty string")
        if type(table["approved"]) is not datetime.date:
            raise ValueError(f"{where}: approved must be a date")
        if table["case"] not in REFERENCE_IDS:
            raise ValueError(f"{where}: unknown case {table['case']!r}")
        trials = table["trials"]
        if type(trials) is not list or not trials or any(trial not in TRIALS for trial in trials):
            raise ValueError(f"{where}: trials must be a non-empty list from {TRIALS}")
        if table["expected"] == table["actual"]:
            raise ValueError(f"{where}: expected and actual are identical")
        for trial in trials:
            key = (table["case"], trial, table["path"], table["expected"], table["actual"])
            if key in seen:
                raise ValueError(f"{where}: duplicate of {key}")
            seen.add(key)
        entries.append(ApprovedDifference(**{**table, "trials": tuple(trials)}))
    return tuple(entries)

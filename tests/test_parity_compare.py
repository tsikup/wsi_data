import copy
import datetime
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from parity.compare import (
    ApprovedDifference,
    ValidMask,
    compare_case,
    load_approved_differences,
)

CASE = "C-H5-01"
SLIDES = ["<TMP>/slides/case_a.synthetic", "<TMP>/slides/case_b.synthetic"]
ANNOTATIONS = ["<TMP>/anns/case_a.geojson", "<TMP>/anns/case_b.geojson"]


def make_trial(output=None, **fields):
    trial = {"status": "ok", "output": output, "exception": None, "mutations": {}, "inplace_mutations": {}}
    return {**trial, **fields}


def make_output():
    return {
        "image": np.arange(12, dtype=np.float32).reshape(2, 2, 3),
        "labels": np.array([1, 2, 3], dtype=np.int64),
        "score": 0.5,
        "missing": float("nan"),
        "count": 3,
        "name": "tile",
        "flag": True,
        "nothing": None,
        "shape": (2, 2),
        "items": [1, 2],
    }


def make_wsd07(slides=SLIDES, annotations=ANNOTATIONS):
    def files(paths):
        return [{"mode": "default", "path": path} for path in paths]

    return make_trial(
        {
            "factory_sources_from_paths": {"all": {"result": files(slides)}},
            "folder_factory": {
                "mrwsi_str": {"result": files(slides)},
                "wsa_str": {"result": files(annotations)},
            },
            "get_files": {
                "matched": {"result": [files(slides), files(annotations)]},
                "mismatched": {"result": [files(slides), files(["<TMP>/other_c.geojson"])]},
            },
            "create_batch_sampler": {
                "matched": {
                    "status": "ok",
                    "result": {
                        "associations": {
                            "case_a": {"wsi": files(SLIDES[:1]), "wsa": files(ANNOTATIONS[:1])},
                            "case_b": {"wsi": files(SLIDES[1:]), "wsa": files(ANNOTATIONS[1:])},
                        }
                    },
                }
            },
        }
    )


class ParityTestCase(unittest.TestCase):
    def compare(self, expected, actual, case=CASE, approved=(), **options):
        return compare_case(case, "seed0_a", expected, actual, approved=approved, **options)

    def assertPasses(self, comparison):
        self.assertEqual(comparison.failures, ())
        comparison.check()

    def assertFails(self, comparison, *messages):
        self.assertEqual([str(item) for item in comparison.failures], list(messages))
        with self.assertRaises(AssertionError) as caught:
            comparison.check()
        for message in messages:
            self.assertIn(message, str(caught.exception))


class TestExactComparison(ParityTestCase):
    def test_equal_outputs_pass(self):
        result = self.compare(make_trial(make_output()), make_trial(make_output()))
        self.assertPasses(result)
        self.assertEqual(result.raw, ())

    def test_each_tampered_output_fails_at_its_path(self):
        image = make_output()["image"]
        changed = image.copy()
        changed[1, 0, 2] += 1
        cases = (
            ("image", changed, "output.image: array value mismatch"),
            ("image", image.astype(np.float64), "output.image: dtype mismatch (float32 != float64)"),
            ("image", image[:1], "output.image: shape mismatch ((2, 2, 3) != (1, 2, 3))"),
            ("image", image.tolist(), "output.image: type mismatch (ndarray != list)"),
            ("score", 0.5000001, "output.score: value mismatch (0.5 != 0.5000001)"),
            ("score", float("nan"), "output.score: value mismatch (0.5 != nan)"),
            ("count", 3.0, "output.count: type mismatch (int != float)"),
            ("flag", 1, "output.flag: type mismatch (bool != int)"),
            ("name", "Tile", "output.name: value mismatch ('tile' != 'Tile')"),
            ("nothing", 0, "output.nothing: type mismatch (NoneType != int)"),
            ("shape", [2, 2], "output.shape: type mismatch (tuple != list)"),
            ("items", [1, 2, 3], "output.items: length mismatch (2 != 3)"),
        )
        for key, value, message in cases:
            with self.subTest(message=message):
                self.assertFails(
                    self.compare(make_trial(make_output()), make_trial({**make_output(), key: value})), message
                )

    def test_reordered_list_and_dtype_with_shape_report_every_mismatch(self):
        actual = {**make_output(), "items": [2, 1], "labels": np.array([1, 2], dtype=np.int32)}
        self.assertFails(
            self.compare(make_trial(make_output()), make_trial(actual)),
            "output.items[0]: value mismatch (1 != 2)",
            "output.items[1]: value mismatch (2 != 1)",
            "output.labels: dtype mismatch (int64 != int32)",
            "output.labels: shape mismatch ((3,) != (2,))",
        )

    def test_missing_and_extra_keys_fail(self):
        actual = make_output()
        actual["renamed"] = actual.pop("count")
        self.assertFails(
            self.compare(make_trial(make_output()), make_trial(actual)),
            "output: keys mismatch (missing=['count'], extra=['renamed'])",
        )

    def test_status_exception_and_mutations_fail(self):
        error = {"type": "builtins.ValueError", "message": "bad"}
        failed = make_trial(status="exception", exception=error)
        array = np.zeros(2)
        cases = (
            (make_trial(1), failed, "status: mismatch ('ok' != 'exception')"),
            (
                failed,
                make_trial(status="exception", exception={**error, "message": "worse"}),
                "exception.message: value mismatch ('bad' != 'worse')",
            ),
            (
                failed,
                make_trial(status="exception", exception={**error, "type": "builtins.TypeError"}),
                "exception.type: value mismatch ('builtins.ValueError' != 'builtins.TypeError')",
            ),
            (
                make_trial(1),
                make_trial(1, mutations={"x": array}),
                "mutations: keys mismatch (missing=[], extra=['x'])",
            ),
            (
                make_trial(1, inplace_mutations={"x": array}),
                make_trial(1, inplace_mutations={"x": array + 1}),
                "inplace_mutations.x: array value mismatch",
            ),
        )
        for expected, actual, message in cases:
            with self.subTest(message=message):
                self.assertFails(self.compare(expected, actual), message)

    def test_mutations_are_compared_when_the_status_differs(self):
        actual = make_trial(
            status="exception", exception={"type": "ValueError", "message": "bad"}, mutations={"x": None}
        )
        self.assertFails(
            self.compare(make_trial(1), actual),
            "status: mismatch ('ok' != 'exception')",
            "mutations: keys mismatch (missing=[], extra=['x'])",
        )

    def test_invalid_records_are_rejected(self):
        incomplete = make_trial(1)
        del incomplete["inplace_mutations"]
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            self.compare(make_trial(1), incomplete)
        for status in (np.array(["ok"]), None, "error"):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "status must be one of"):
                self.compare(make_trial(status=status), make_trial(status=status))
        for value in (np.float32(1), np.array(["text"]), {1: "x"}, {1, 2}):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, r"output\.a\[0\]: unsupported"):
                self.compare(make_trial(1), make_trial({"a": [value]}))
        with self.assertRaisesRegex(ValueError, "Unknown reference trial"):
            self.compare(make_trial(1), make_trial(1), case="C-H5-99")

    def test_keys_containing_path_syntax_stay_distinct(self):
        self.assertFails(
            self.compare(make_trial({"a.b": 1, "a": {"b": 1}}), make_trial({"a.b": 2, "a": {"b": 1}})),
            "output['a.b']: value mismatch (1 != 2)",
        )

    def test_mask_mismatch_and_similar_key_stay_distinct(self):
        flags = np.array([True]), np.array([False])
        expected, actual = (make_trial({"x": np.array([1]), "x#mask": flag}) for flag in flags)
        self.assertFails(
            self.compare(expected, actual, masks={"output.x": ValidMask(*flags)}),
            "output.x#mask: valid mask mismatch",
            "output['x#mask']: array value mismatch",
        )


class TestTolerance(ParityTestCase):
    def test_applies_only_within_the_limit_at_the_named_path(self):
        expected, actual = make_output(), make_output()
        actual["image"] = actual["image"] + np.float32(0.25)
        actual["score"] += 0.25
        expected, actual = make_trial(expected), make_trial(actual)
        both = {"output.image": 0.25, "output.score": 0.25}
        self.assertPasses(self.compare(expected, actual, tolerances=both))
        self.assertFails(
            self.compare(expected, actual, tolerances=dict.fromkeys(both, 0.2)),
            "output.image: array value mismatch",
            "output.score: value mismatch (0.5 != 0.75)",
        )
        self.assertFails(
            self.compare(expected, actual, tolerances={"output.image": 0.25}),
            "output.score: value mismatch (0.5 != 0.75)",
        )

    def test_dtype_and_shape_stay_exact(self):
        image = make_output()["image"]
        for value in (image.astype(np.float64), image[:1]):
            result = self.compare(
                make_trial({"image": image}), make_trial({"image": value}), tolerances={"output.image": 100.0}
            )
            self.assertEqual(len(result.raw), 1)
            self.assertEqual(result.failures[:1], result.raw)

    def test_nan_and_infinity_positions_must_agree(self):
        expected = np.array([np.nan, np.inf, -np.inf, 1.0])
        limit = {"output": 1e300}
        self.assertPasses(self.compare(make_trial(expected), make_trial(expected + 1), tolerances=limit))
        for index, value in ((0, 0.0), (1, 0.0), (1, -np.inf), (2, np.nan), (3, np.nan), (3, np.inf)):
            actual = expected.copy()
            actual[index] = value
            with self.subTest(index=index, value=value):
                self.assertFails(
                    self.compare(make_trial(expected), make_trial(actual), tolerances=limit),
                    "output: array value mismatch",
                )

    def test_integer_unknown_path_and_invalid_limit_fail(self):
        trial = make_trial(make_output())
        for path in ("output.labels", "output.count", "output.typo"):
            with self.subTest(path=path):
                self.assertFails(
                    self.compare(trial, trial, tolerances={path: 1.0}),
                    f"{path}: tolerance does not name a compared float",
                )
        changed = make_trial({**make_output(), "count": 4})
        self.assertIn(
            "output.count: value mismatch (3 != 4)",
            [str(item) for item in self.compare(trial, changed, tolerances={"output.count": 1.0}).failures],
        )
        for limit in (-1.0, float("nan"), float("inf")):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "tolerance"):
                self.compare(trial, trial, tolerances={"output.score": limit})


class TestMask(ParityTestCase):
    def setUp(self):
        self.valid = np.array([[True, True], [True, False]])
        self.image = make_output()["image"]

    def compare_masked(self, actual, actual_mask=None, **options):
        mask = ValidMask(self.valid, self.valid.copy() if actual_mask is None else actual_mask)
        return self.compare(make_trial(self.image), make_trial(actual), masks={"output": mask}, **options)

    def test_only_valid_elements_are_compared(self):
        outside, inside = self.image.copy(), self.image.copy()
        outside[1, 1] = np.nan
        inside[1, 0, 2] += 1
        self.assertPasses(self.compare_masked(outside))
        self.assertFails(self.compare_masked(inside), "output: array value mismatch")
        self.assertPasses(self.compare_masked(inside, tolerances={"output": 1.0}))
        self.assertFails(
            self.compare(make_trial(self.image), make_trial(outside)), "output: array value mismatch"
        )

    def test_elementwise_mask(self):
        self.valid = np.ones(self.image.shape, dtype=bool)
        self.valid[0, 0, 0] = False
        outside, inside = self.image.copy(), self.image.copy()
        outside[0, 0, 0] += 1
        inside[0, 0, 1] += 1
        self.assertPasses(self.compare_masked(outside))
        self.assertFails(self.compare_masked(inside), "output: array value mismatch")

    def test_changed_mask_fails_and_exposes_values(self):
        outside = self.image.copy()
        outside[1, 1] += 1
        self.assertFails(
            self.compare_masked(outside, ~self.valid),
            "output#mask: valid mask mismatch",
            "output: array value mismatch",
        )
        self.assertFails(
            self.compare_masked(self.image, self.valid.astype(np.uint8)), "output#mask: valid mask mismatch"
        )

    def test_dtype_and_shape_stay_exact(self):
        self.assertFails(
            self.compare_masked(self.image.astype(np.float64)), "output: dtype mismatch (float32 != float64)"
        )
        self.assertFails(
            self.compare_masked(self.image[:, :, :2]), "output: shape mismatch ((2, 2, 3) != (2, 2, 2))"
        )

    def test_unusable_masks_are_rejected(self):
        for valid, error, message in (
            (np.zeros((2, 2), dtype=bool), ValueError, "selects no elements"),
            (np.ones((2, 3), dtype=bool), ValueError, "leading axes"),
            (np.ones((2, 2, 3, 1), dtype=bool), ValueError, "leading axes"),
            (np.ones((2, 2), dtype=np.uint8), TypeError, "boolean"),
        ):
            self.valid = valid
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                self.compare_masked(self.image)
        mask = ValidMask(np.ones(1, dtype=bool), np.ones(1, dtype=bool))
        self.assertFails(
            self.compare(make_trial(1), make_trial(1), masks={"output": mask}),
            "output: mask does not name a compared array",
        )


class TestWsd07Order(ParityTestCase):
    def compare_wsd07(self, actual, expected=None):
        return self.compare(expected or make_wsd07(), actual, case="C-WSD-07")

    def test_whole_group_reversals_pass_and_keep_raw_differences(self):
        for name, slides, annotations, count in (
            ("none", SLIDES, ANNOTATIONS, 0),
            ("slides", SLIDES[::-1], ANNOTATIONS, 8),
            ("annotations", SLIDES, ANNOTATIONS[::-1], 4),
            ("both", SLIDES[::-1], ANNOTATIONS[::-1], 12),
        ):
            reordered = make_wsd07(slides, annotations)
            for expected, actual in ((make_wsd07(), reordered), (reordered, make_wsd07())):
                with self.subTest(name=name):
                    result = self.compare_wsd07(actual, expected)
                    self.assertPasses(result)
                    self.assertEqual(len(result.raw), count)
                    self.assertEqual(result.reordered, result.raw)

    def test_reversed_groups_in_opposite_directions_pass(self):
        result = self.compare_wsd07(
            make_wsd07(SLIDES, ANNOTATIONS[::-1]), make_wsd07(SLIDES[::-1], ANNOTATIONS)
        )
        self.assertPasses(result)
        self.assertEqual(len(result.reordered), 12)

    def test_partial_reversals_fail(self):
        def pairs(output):
            return (
                output["factory_sources_from_paths"]["all"]["result"],
                output["folder_factory"]["mrwsi_str"]["result"],
                output["get_files"]["matched"]["result"][0],
                output["get_files"]["mismatched"]["result"][0],
                output["folder_factory"]["wsa_str"]["result"],
                output["get_files"]["matched"]["result"][1],
            )

        for index in range(6):
            # One pair reversed alone, then every pair of both groups except one.
            for start, count in ((make_wsd07(), 2), (make_wsd07(SLIDES[::-1], ANNOTATIONS[::-1]), None)):
                actual = copy.deepcopy(start)
                pairs(actual["output"])[index].reverse()
                result = self.compare_wsd07(actual)
                with self.subTest(index=index, count=count):
                    # Each path mismatch, plus the inconsistent order of the actual trial.
                    self.assertEqual(len(result.failures), 1 + (count or (6 if index < 4 else 2)))
                    self.assertIn("actual order is not one consistent order", str(result.failures[-1]))
                    self.assertEqual(len(result.reordered), 0 if count else (4 if index < 4 else 8))

    def test_other_changes_alongside_a_reversal_fail(self):
        actual = make_wsd07(SLIDES[::-1])
        actual["output"]["folder_factory"]["mrwsi_str"]["result"][0]["mode"] = "mask"
        self.assertFails(
            self.compare_wsd07(actual),
            "output.folder_factory.mrwsi_str.result[0].mode: value mismatch ('default' != 'mask')",
        )
        duplicated = self.compare_wsd07(make_wsd07([SLIDES[1], SLIDES[1]]))
        self.assertEqual((len(duplicated.failures), duplicated.reordered), (5, ()))

    def test_invalid_order_or_status_fails_even_when_both_sides_agree(self):
        partial, unknown, missing, failed, raised, retyped = (make_wsd07() for _ in range(6))
        raised.update(status="exception", exception={"type": "ValueError", "message": "bad"})
        pairing = retyped["output"]["create_batch_sampler"]["matched"]["result"]["associations"]["case_a"]
        pairing["wsa"] = tuple(pairing["wsa"])
        partial["output"]["folder_factory"]["mrwsi_str"]["result"].reverse()
        for item in unknown["output"]["get_files"]["matched"]["result"][1]:
            item["path"] = "<TMP>/other"
        del missing["output"]["folder_factory"]["wsa_str"]
        failed["output"]["create_batch_sampler"]["matched"]["status"] = "exception"
        order = "order is not one consistent order of the two known paths"
        for name, trial, message in (
            ("partial", partial, order),
            ("unknown", unknown, order),
            ("missing", missing, order),
            ("failed", failed, "matched sampling did not succeed"),
            ("raised", raised, "trial did not succeed"),
            ("retyped", retyped, "case_a/case_b associations are missing or changed"),
        ):
            with self.subTest(name=name):
                details = [item.detail for item in self.compare_wsd07(trial, trial).failures]
                self.assertEqual(details, [f"expected {message}", f"actual {message}"])

    def test_changed_and_missing_associations_fail_in_every_mode(self):
        message = "output.create_batch_sampler.matched.result.associations: {} case_a/case_b associations are"
        for slides, annotations in ((SLIDES, ANNOTATIONS), (SLIDES[::-1], ANNOTATIONS[::-1])):
            swapped, missing = make_wsd07(slides, annotations), make_wsd07(slides, annotations)
            result = swapped["output"]["create_batch_sampler"]["matched"]["result"]
            result["associations"]["case_a"]["wsa"], result["associations"]["case_b"]["wsa"] = (
                result["associations"]["case_b"]["wsa"],
                result["associations"]["case_a"]["wsa"],
            )
            del missing["output"]["create_batch_sampler"]["matched"]["result"]["associations"]
            for actual in (swapped, missing):
                failures = [str(item) for item in self.compare_wsd07(actual).failures]
                self.assertGreater(len(failures), 1)
                self.assertTrue(failures[-1].startswith(message.format("actual")), failures)
                # Agreement between both sides does not make a wrong association acceptable.
                failures = [str(item) for item in self.compare_wsd07(actual, actual).failures]
                self.assertEqual(len(failures), 2)
                self.assertTrue(failures[0].startswith(message.format("expected")), failures)

    def test_same_reversal_in_another_case_fails(self):
        result = self.compare(make_wsd07(), make_wsd07(SLIDES[::-1]), case="C-WSD-05")
        self.assertEqual((len(result.failures), result.reordered), (8, ()))


class TestApprovedDifferences(ParityTestCase):
    def setUp(self):
        self.expected = make_trial(make_output())
        output = make_output()
        output["image"] = output["image"] + 1
        self.actual = make_trial(output)
        self.raw = self.compare(self.expected, self.actual).raw
        self.assertEqual(len(self.raw), 1)

    def entry(self, **changes):
        fields = {
            "case": CASE,
            "trials": ("seed0_a",),
            "path": self.raw[0].path,
            "expected": self.raw[0].expected,
            "actual": self.raw[0].actual,
            "reason": "synthetic",
            "step": "S08",
            "approved": datetime.date(2026, 12, 20),
        }
        return ApprovedDifference(**{**fields, **changes})

    def test_exact_entry_is_accepted_and_stays_visible(self):
        result = self.compare(self.expected, self.actual, approved=[self.entry()])
        self.assertPasses(result)
        self.assertEqual((result.raw, result.approved), (self.raw, self.raw))

    def test_near_miss_is_rejected(self):
        self.actual["output"]["image"][0, 0, 0] += 1
        self.assertFails(
            self.compare(self.expected, self.actual, approved=[self.entry()]),
            "output.image: array value mismatch",
            "output.image: stale approved difference (it no longer occurs)",
        )

    def test_status_approval_covers_only_the_approved_exception(self):
        def failed(message):
            return make_trial(status="exception", exception={"type": "ValueError", "message": message})

        difference, = self.compare(make_trial(1), failed("bad")).raw
        entry = self.entry(path="status", expected=difference.expected, actual=difference.actual)
        self.assertPasses(self.compare(make_trial(1), failed("bad"), approved=[entry]))
        self.assertEqual(len(self.compare(make_trial(1), failed("worse"), approved=[entry]).failures), 2)

    def compare_approved(self, expected, actual, raw, **options):
        entries = [self.entry(path=item.path, expected=item.expected, actual=item.actual) for item in raw]
        return self.compare(make_trial(expected), make_trial(actual), approved=entries, **options)

    def test_masked_approval_ignores_masked_values_but_requires_the_same_mask(self):
        def masks(*valid):
            return {"output": ValidMask(np.array(valid), np.array(valid))}

        expected, actual, first = np.array([1, 0]), np.array([2, 0]), masks(True, False)
        raw = self.compare(make_trial(expected), make_trial(actual), masks=first).raw
        self.assertEqual(len(raw), 1)
        self.assertPasses(self.compare_approved(np.array([1, 5]), np.array([2, 6]), raw, masks=first))
        for options in ({}, {"masks": masks(True, True)}):
            with self.subTest(options=options):
                self.assertFails(
                    self.compare_approved(expected, actual, raw, **options),
                    "output: array value mismatch",
                    "output: stale approved difference (it no longer occurs)",
                )

    def test_masked_dtype_and_shape_approvals_require_the_same_mask(self):
        valid = np.array([True, False])
        expected = np.array([1, 0], np.int32)
        for actual in (expected.astype(np.int64), np.array([1, 0, 3], np.int32)):
            with self.subTest(actual=actual):
                same = {"masks": {"output": ValidMask(valid, valid)}}
                raw = self.compare(make_trial(expected), make_trial(actual), **same).raw
                self.assertEqual(len(raw), 1)
                self.assertPasses(self.compare_approved(expected, actual, raw, **same))
                other = {"masks": {"output": ValidMask(~valid, ~valid)}}
                for options in ({}, other):
                    self.assertEqual(len(self.compare_approved(expected, actual, raw, **options).failures), 2)

    def test_mask_on_an_array_that_changed_type_cannot_be_approved(self):
        expected, valid = np.array([1, 0]), np.array([True, False])
        masks = {"output": ValidMask(valid, valid)}
        for actual in (None, [1, 0]):
            with self.subTest(actual=actual):
                raw = self.compare(make_trial(expected), make_trial(actual), masks=masks).raw
                self.assertEqual(len(raw), 1)
                self.assertPasses(self.compare_approved(expected, actual, raw))
                self.assertFails(
                    self.compare_approved(expected, actual, raw, masks=masks),
                    "output: mask does not name a compared array",
                )

    def test_dtype_and_shape_need_separate_approvals(self):
        expected, actual = np.zeros(2, np.int32), np.zeros(3, np.int64)
        raw = self.compare(make_trial(expected), make_trial(actual)).raw
        self.assertEqual(len(raw), 2)
        self.assertPasses(self.compare_approved(expected, actual, raw))
        for approved, other in (raw, raw[::-1]):
            with self.subTest(approved=str(approved)):
                self.assertFails(self.compare_approved(expected, actual, [approved]), str(other))

    def test_tolerance_unused_because_of_another_mismatch_cannot_be_approved(self):
        array = np.zeros(1)
        for expected, actual in ((1.0, 1), (array, None), (array, np.zeros(2)), (array, np.zeros(1, np.float32))):
            with self.subTest(expected=expected, actual=actual):
                raw = self.compare(make_trial(expected), make_trial(actual)).raw
                self.assertEqual(len(raw), 1)
                self.assertPasses(self.compare_approved(expected, actual, raw))
                self.assertFails(
                    self.compare_approved(expected, actual, raw, tolerances={"output": 0.1}),
                    "output: tolerance does not name a compared float",
                )

    def test_approvals_under_unequal_masks_require_the_same_masks(self):
        valid = np.array([True, False])
        expected = np.array([1, 0])
        for actual in (np.array([2, 0]), np.array([1, 0], np.int32), np.array([1, 0, 3])):
            with self.subTest(actual=actual):
                masks = {"output": ValidMask(valid, ~valid)}
                raw = self.compare(make_trial(expected), make_trial(actual), masks=masks).raw
                self.assertEqual(len(raw), 2)
                self.assertPasses(self.compare_approved(expected, actual, raw, masks=masks))
                everywhere = np.array([True, True])
                for other in (None, (~valid, valid), (valid, everywhere), (everywhere, ~valid)):
                    options = {"masks": {"output": ValidMask(*other)}} if other else {}
                    result = self.compare_approved(expected, actual, raw[1:], **options)
                    self.assertEqual(result.approved, ())

    def test_length_approval_covers_only_the_lengths_and_unmatched_items(self):
        valid = np.array([True, False])
        masks = {"output[0]": ValidMask(valid, valid)}
        expected = [np.array([1, 0])]
        raw = self.compare(make_trial(expected), make_trial([np.array([1, 0]), 3]), masks=masks).raw
        self.assertEqual(len(raw), 1)
        self.assertPasses(self.compare_approved(expected, [np.array([1, 9]), 3], raw, masks=masks))
        for actual in ([np.array([1, 0]), 4], [np.array([1, 0]), 3, 3], [np.array([2, 0]), 3]):
            with self.subTest(actual=actual):
                self.assertTrue(self.compare_approved(expected, actual, raw, masks=masks).failures)
        # The same unmatched item after a different number of shared items.
        raw = self.compare(make_trial([1]), make_trial([1, 3])).raw
        self.assertEqual(self.compare_approved([1, 1], [1, 1, 3], raw).approved, ())

    def test_options_on_unmatched_items_cannot_be_approved(self):
        array, valid = np.array([1.0]), np.array([True])
        for name, item, options in (
            ("tolerance", 2.0, {"tolerances": {"output[1]": 0.1}}),
            ("mask", array, {"masks": {"output[1]": ValidMask(valid, valid)}}),
        ):
            for expected, actual in (([1.0], [1.0, item]), ([1.0, item], [1.0])):
                with self.subTest(name=name, expected=expected):
                    raw = self.compare(make_trial(expected), make_trial(actual)).raw
                    result = self.compare_approved(expected, actual, raw, **options)
                    self.assertEqual(len(result.failures), 1)
                    self.assertIn(f"output[1]: {name} does not name", str(result.failures[0]))

    def test_unused_options_cannot_be_approved(self):
        valid = np.array([True])
        for options in (
            {"tolerances": {"output.typo": 1.0}},
            {"masks": {"output.typo": ValidMask(valid, valid)}},
        ):
            with self.subTest(options=options):
                unused, = self.compare(make_trial(1), make_trial(1), **options).failures
                result = self.compare_approved(1, 1, [unused], **options)
                self.assertEqual(result.approved, ())
                self.assertIn(unused, result.failures)

    def test_stale_entry_fails_only_its_own_case_and_trial(self):
        stale = "output.image: stale approved difference (it no longer occurs)"
        self.assertFails(self.compare(self.expected, self.expected, approved=[self.entry()]), stale)
        for other in ({"case": "C-H5-02"}, {"trials": ("seed0_b", "seed1")}):
            entry = self.entry(**other)
            self.assertPasses(self.compare(self.expected, self.expected, approved=[entry]))
            self.assertFails(
                self.compare(self.expected, self.actual, approved=[entry]), "output.image: array value mismatch"
            )

    def test_changed_wsd07_association_cannot_be_approved(self):
        actual = make_wsd07()
        associations = actual["output"]["create_batch_sampler"]["matched"]["result"]["associations"]
        associations["case_a"]["wsi"][0]["path"] = SLIDES[1]
        difference, = self.compare(make_wsd07(), actual).raw
        entry = self.entry(
            case="C-WSD-07", path=difference.path, expected=difference.expected, actual=difference.actual
        )
        result = self.compare(make_wsd07(), actual, case="C-WSD-07", approved=[entry])
        self.assertEqual(len(result.approved), 1)
        self.assertEqual(len(result.failures), 1)


    def test_wsd07_invariant_violations_cannot_be_approved(self):
        partial, failed, raised = make_wsd07(), make_wsd07(), make_wsd07()
        raised.update(status="exception", exception={"type": "ValueError", "message": "bad"})
        partial["output"]["folder_factory"]["mrwsi_str"]["result"].reverse()
        failed["output"]["create_batch_sampler"]["matched"]["status"] = "exception"
        for name, actual, count in (("partial", partial, 2), ("failed", failed, 1), ("raised", raised, 1)):
            raw = self.compare(make_wsd07(), actual, case="C-WSD-07").raw
            entries = [
                self.entry(case="C-WSD-07", path=item.path, expected=item.expected, actual=item.actual)
                for item in raw
            ]
            with self.subTest(name=name):
                result = self.compare(make_wsd07(), actual, case="C-WSD-07", approved=entries)
                self.assertEqual((len(result.approved), len(result.failures)), (count, 1))


class TestApprovedDifferenceFile(unittest.TestCase):
    ENTRY = """
[[difference]]
case = "C-H5-01"
trials = ["seed0_a", "seed1"]
path = "output.count"
expected = "3"
actual = "4"
reason = "synthetic"
step = "S08"
approved = 2026-12-20
"""

    def load(self, text):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "approved.toml"
            path.write_text(text, encoding="utf-8")
            return load_approved_differences(path)

    def test_shipped_record_is_valid(self):
        load_approved_differences()

    def test_loads_a_complete_entry_that_approves_its_difference(self):
        entry, = self.load("schema_version = 1\n" + self.ENTRY)
        self.assertEqual(entry.trials, ("seed0_a", "seed1"))
        result = compare_case(
            CASE, "seed1", make_trial({"count": 3}), make_trial({"count": 4}), approved=[entry]
        )
        result.check()
        self.assertEqual(len(result.approved), 1)

    def test_one_path_may_have_entries_for_different_mismatches(self):
        for old, new in (('"3"', '"shape of 3"'), ('"4"', '"shape of 4"')):
            with self.subTest(new=new):
                other = self.ENTRY.replace(old, new)
                self.assertEqual(len(self.load("schema_version = 1\n" + self.ENTRY + other)), 2)

    def test_malformed_records_are_rejected(self):
        good = "schema_version = 1\n" + self.ENTRY
        cases = (
            ("no version", self.ENTRY, "schema_version"),
            ("wrong version", good.replace("version = 1", "version = 2"), "schema_version"),
            ("boolean version", good.replace("version = 1", "version = true"), "schema_version"),
            ("unknown top-level key", "extra = 1\n" + good, "only schema_version"),
            ("single table", good.replace("[[difference]]", "[difference]"), "only schema_version"),
            ("unknown entry key", good + "note = 1\n", "keys must be exactly"),
            ("missing field", good.replace('reason = "synthetic"\n', ""), "keys must be exactly"),
            ("blank reason", good.replace('"synthetic"', '" "'), "reason must be"),
            ("wrong type", good.replace('expected = "3"', "expected = 3"), "expected must be"),
            ("unknown case", good.replace("C-H5-01", "C-H5-99"), "unknown case"),
            ("unknown trial", good.replace("seed1", "seed2"), "trials must be"),
            ("no trials", good.replace('["seed0_a", "seed1"]', "[]"), "trials must be"),
            ("text date", good.replace("2026-12-20", '"2026-12-20"'), "approved must be"),
            ("no difference", good.replace('"4"', '"3"'), "identical"),
            ("duplicate", good + self.ENTRY, "duplicate"),
            ("repeated trial", good.replace("seed1", "seed0_a"), "duplicate"),
        )
        for name, text, message in cases:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                self.load(text)


if __name__ == "__main__":
    unittest.main()

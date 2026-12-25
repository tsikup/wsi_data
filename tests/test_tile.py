import unittest
import warnings

from wsi_data.wholeslidedata.tile import TilePlan, plan_tile

SPACINGS = (0.25, 0.5, 1.0, 2.0)
DOWNSAMPLINGS = (1.0, 2.0, 4.0, 8.0)


class TestPlanTile(unittest.TestCase):
    def test_plan_tile_selects_native_level_for_point_four_spacing(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plan = plan_tile(
                32,
                32,
                8,
                8,
                0.4,
                spacings=SPACINGS,
                downsamplings=DOWNSAMPLINGS,
            )

        self.assertEqual(caught, [])
        self.assertIsInstance(plan, TilePlan)
        self.assertEqual(plan.level, 1)
        self.assertEqual(plan.native_spacing, 0.5)
        self.assertEqual(plan.read_width, 8)
        self.assertEqual(plan.read_height, 8)
        self.assertEqual(plan.x0, 24)
        self.assertEqual(plan.y0, 24)
        self.assertEqual(plan.width0, 16)
        self.assertEqual(plan.height0, 16)

    def test_plan_tile_center_and_relative_coordinates(self):
        cases = (
            (
                "exact_0.5_center",
                (32, 32, 8, 8, 0.5),
                True,
                False,
                TilePlan(1, 0.5, 8, 8, 24, 24, 16, 16),
            ),
            (
                "exact_0.5_top_left",
                (32, 32, 8, 8, 0.5),
                False,
                False,
                TilePlan(1, 0.5, 8, 8, 32, 32, 16, 16),
            ),
            (
                "exact_0.5_relative_center",
                (16, 16, 8, 8, 0.5),
                True,
                True,
                TilePlan(1, 0.5, 8, 8, 24, 24, 16, 16),
            ),
            (
                "odd_7x5_spacing_1_relative_center_negative_origin",
                (2, 3, 7, 5, 1.0),
                True,
                True,
                TilePlan(2, 1.0, 7, 5, -4, 4, 28, 20),
            ),
            (
                "odd_7x5_spacing_1_relative_top_left",
                (2, 3, 7, 5, 1.0),
                False,
                True,
                TilePlan(2, 1.0, 7, 5, 8, 12, 28, 20),
            ),
        )

        for name, args, center, relative, expected in cases:
            with self.subTest(name):
                plan = plan_tile(
                    *args,
                    spacings=SPACINGS,
                    downsamplings=DOWNSAMPLINGS,
                    center=center,
                    relative=relative,
                )
                self.assertEqual(plan, expected)

    def test_plan_tile_outside_margin_warns_and_scales_read_size(self):
        cases = (
            (
                "0.76_outside_margin",
                0.76,
                TilePlan(1, 0.5, 12, 7, 20, 15, 24, 14),
            ),
            (
                "0.75_outside_margin",
                0.75,
                TilePlan(1, 0.5, 12, 7, 20, 15, 24, 14),
            ),
            (
                "0.37_outside_margin",
                0.37,
                TilePlan(0, 0.25, 11, 7, 27, 18, 11, 7),
            ),
        )

        for name, spacing, expected in cases:
            with self.subTest(name):
                with self.assertWarnsRegex(UserWarning, "outside margin"):
                    plan = plan_tile(
                        32,
                        21,
                        8,
                        5,
                        spacing,
                        spacings=SPACINGS,
                        downsamplings=DOWNSAMPLINGS,
                    )
                self.assertEqual(plan, expected)

    def test_plan_tile_negative_spacing_warns_then_raises_assertion_error(self):
        with self.assertWarnsRegex(UserWarning, "outside margin"):
            with self.assertRaisesRegex(AssertionError, "Scaling factor must be > 1"):
                plan_tile(
                    32,
                    21,
                    8,
                    5,
                    -1.0,
                    spacings=SPACINGS,
                    downsamplings=DOWNSAMPLINGS,
                )


if __name__ == "__main__":
    unittest.main()

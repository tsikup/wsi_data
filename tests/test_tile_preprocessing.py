"""Tile preprocessing of Single_WSI_Dataset: legacy results, and the approved changes."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from he_preprocessing.normalization import StainNormalizerBase, create_normalizer

from tile_cases import BLOCK_SETTINGS, FILTERS, black_block, black_block_multires, cases, dataset, digest, run, tissue
from wsi_data.augmentations import get_augmentor
from wsi_data.datasets.wsi_datasets import Single_WSI_Dataset

# Measured on the frozen legacy code (environment wsi-legacy), one process per case, two equal runs each.
LEGACY = {
    "pad (50, 64)": "uint8 (64, 64, 3) b17cd30702eae855",
    "pad (64, 51)": "uint8 (64, 64, 3) dcf0059cab1d9369",
    "pad (33, 47)": "uint8 (64, 64, 3) 2a767265350fbf29",
    "tissue filter tissue 32 0.1": "uint8 (32, 32, 3) 91710a55adab5a5f",
    "tissue filter tissue 32 0.99": "rejected",
    "tissue filter zeros 32 0.1": "uint8 (32, 32, 3) db23c22bfa630cd3",
    "tissue filter zeros 32 0.99": "rejected",
    "tissue filter white 32 0.1": "rejected",
    "tissue filter white 32 0.99": "rejected",
    "tissue filter black 32 0.1": "rejected",
    "tissue filter black 32 0.99": "rejected",
    "tissue filter tissue 64 0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "tissue filter tissue 64 0.99": "rejected",
    "tissue filter zeros 64 0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "tissue filter zeros 64 0.99": "rejected",
    "tissue filter white 64 0.1": "rejected",
    "tissue filter white 64 0.99": "rejected",
    "tissue filter black 64 0.1": "rejected",
    "tissue filter black 64 0.99": "rejected",
    "tissue filter (20, 21)": "uint8 (21, 21, 3) 7c1c118dd8042f82",
    "tissue filter (21, 20)": "uint8 (21, 21, 3) 97f75db634aa1614",
    "tissue filter (21, 21)": "uint8 (21, 21, 3) 9737a4d968dd49cc",
    "zero padding blur None": "uint8 (64, 64, 3) 19f0213e66a4fc61",
    "zero padding blur normalized": "uint8 (64, 64, 3) 7a9ed2f3c8de145d",
    "zero padding blur masked": "uint8 (64, 64, 3) 7a9ed2f3c8de145d",
    "zero padding tissue filter": "uint8 (64, 64, 3) 7a9ed2f3c8de145d",
    "blur None 10 plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur None 10000 plain tissue=None": "rejected",
    "blur None 14300 plain tissue=None": "rejected",
    "blur None 100000 plain tissue=None": "rejected",
    "blur normalized 10 plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur normalized 10000 plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur normalized 14300 plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur normalized 100000 plain tissue=None": "rejected",
    "blur masked 10 plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur masked 10000 plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur masked 14300 plain tissue=None": "rejected",
    "blur masked 100000 plain tissue=None": "rejected",
    "filters off plain tissue=None": "uint8 (64, 64, 3) 333783b6f5913f43",
    "filters green plain tissue=None": "uint8 (64, 64, 3) b4dc21dbc2a2a13a",
    "filters red pen plain tissue=None": "uint8 (64, 64, 3) f32024f8f1104a7c",
    "filters green pen plain tissue=None": "uint8 (64, 64, 3) 68173645dc370ee6",
    "filters blue pen plain tissue=None": "uint8 (64, 64, 3) d16bdff46d907695",
    "filters pens plain tissue=None": "uint8 (64, 64, 3) 4df8832a1e401057",
    "filters small objects plain tissue=None": "uint8 (64, 64, 3) 699e40390355d45b",
    "blur None 10 plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur None 10000 plain tissue=0.1": "rejected",
    "blur None 14300 plain tissue=0.1": "rejected",
    "blur None 100000 plain tissue=0.1": "rejected",
    "blur normalized 10 plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur normalized 10000 plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur normalized 14300 plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur normalized 100000 plain tissue=0.1": "rejected",
    "blur masked 10 plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur masked 10000 plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "blur masked 14300 plain tissue=0.1": "rejected",
    "blur masked 100000 plain tissue=0.1": "rejected",
    "filters off plain tissue=0.1": "uint8 (64, 64, 3) 333783b6f5913f43",
    "filters green plain tissue=0.1": "uint8 (64, 64, 3) b4dc21dbc2a2a13a",
    "filters red pen plain tissue=0.1": "uint8 (64, 64, 3) f32024f8f1104a7c",
    "filters green pen plain tissue=0.1": "uint8 (64, 64, 3) 68173645dc370ee6",
    "filters blue pen plain tissue=0.1": "uint8 (64, 64, 3) d16bdff46d907695",
    "filters pens plain tissue=0.1": "uint8 (64, 64, 3) 4df8832a1e401057",
    "filters small objects plain tissue=0.1": "uint8 (64, 64, 3) 699e40390355d45b",
    "blur None 10 zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur None 10000 zeros tissue=None": "rejected",
    "blur None 17000 zeros tissue=None": "rejected",
    "blur None 100000 zeros tissue=None": "rejected",
    "blur normalized 10 zeros tissue=None": "uint8 (64, 64, 3) a9fe043446534543",
    "blur normalized 10000 zeros tissue=None": "uint8 (64, 64, 3) a9fe043446534543",
    "blur normalized 17000 zeros tissue=None": "uint8 (64, 64, 3) a9fe043446534543",
    "blur normalized 100000 zeros tissue=None": "rejected",
    "blur masked 10 zeros tissue=None": "uint8 (64, 64, 3) a9fe043446534543",
    "blur masked 10000 zeros tissue=None": "uint8 (64, 64, 3) a9fe043446534543",
    "blur masked 17000 zeros tissue=None": "rejected",
    "blur masked 100000 zeros tissue=None": "rejected",
    "filters off zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "filters green zeros tissue=None": "uint8 (64, 64, 3) 3466a24aa0bdebd8",
    "filters red pen zeros tissue=None": "uint8 (64, 64, 3) e89882a8b0f14e8b",
    "filters green pen zeros tissue=None": "uint8 (64, 64, 3) bae557409c507c50",
    "filters blue pen zeros tissue=None": "uint8 (64, 64, 3) e81487d6a2474d00",
    "filters pens zeros tissue=None": "uint8 (64, 64, 3) aae9beadec4d6489",
    "filters small objects zeros tissue=None": "uint8 (64, 64, 3) 91f88daf954389d1",
    "blur None 10 zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "blur None 10000 zeros tissue=0.1": "rejected",
    "blur None 17000 zeros tissue=0.1": "rejected",
    "blur None 100000 zeros tissue=0.1": "rejected",
    "blur normalized 10 zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "blur normalized 10000 zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "blur normalized 17000 zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "blur normalized 100000 zeros tissue=0.1": "rejected",
    "blur masked 10 zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "blur masked 10000 zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "blur masked 17000 zeros tissue=0.1": "rejected",
    "blur masked 100000 zeros tissue=0.1": "rejected",
    "filters off zeros tissue=0.1": "uint8 (64, 64, 3) a9fe043446534543",
    "filters green zeros tissue=0.1": "uint8 (64, 64, 3) 1a2f273593777bf5",
    "filters red pen zeros tissue=0.1": "uint8 (64, 64, 3) 59c9c23479edaa9f",
    "filters green pen zeros tissue=0.1": "uint8 (64, 64, 3) 5c1c9dc85dface5c",
    "filters blue pen zeros tissue=0.1": "uint8 (64, 64, 3) 270c1ec3533b7801",
    "filters pens zeros tissue=0.1": "uint8 (64, 64, 3) cdd26bd4f1014362",
    "filters small objects zeros tissue=0.1": "uint8 (64, 64, 3) a585e832ce55a42b",
    "checkerboard": "rejected",
    "green quadrants tissue=None": "uint8 (32, 32, 3) 401be809d94420af",
    "green quadrants tissue=0": "uint8 (32, 32, 3) 5b9bf17798f0901d",
    "black block no check": "uint8 (32, 32, 3) e54deb2d6ba512b5",
    "black block tissue": "uint8 (32, 32, 3) ff63c5695e37c9d5",
    "black block plain blur": "uint8 (32, 32, 3) e54deb2d6ba512b5",
    "black block normalized blur": "uint8 (32, 32, 3) ff63c5695e37c9d5",
    "black block masked blur": "uint8 (32, 32, 3) ff63c5695e37c9d5",
}
# Change 8 (S10c): new results where legacy changed zeros to 1. All other LEGACY cases still apply.
ZEROS_KEPT = {
    "tissue filter zeros 32 0.1": "uint8 (32, 32, 3) 76192c53392a2195",
    "tissue filter zeros 64 0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "zero padding blur normalized": "uint8 (64, 64, 3) 19f0213e66a4fc61",
    "zero padding blur masked": "uint8 (64, 64, 3) 19f0213e66a4fc61",
    "zero padding tissue filter": "uint8 (64, 64, 3) 19f0213e66a4fc61",
    "blur normalized 10 zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur normalized 10000 zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur normalized 17000 zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur masked 10 zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur masked 10000 zeros tissue=None": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur None 10 zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur normalized 10 zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur normalized 10000 zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur normalized 17000 zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur masked 10 zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "blur masked 10000 zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "filters off zeros tissue=0.1": "uint8 (64, 64, 3) 1f24c2bd95a31e20",
    "filters green zeros tissue=0.1": "uint8 (64, 64, 3) 3466a24aa0bdebd8",
    "filters red pen zeros tissue=0.1": "uint8 (64, 64, 3) e89882a8b0f14e8b",
    "filters green pen zeros tissue=0.1": "uint8 (64, 64, 3) bae557409c507c50",
    "filters blue pen zeros tissue=0.1": "uint8 (64, 64, 3) e81487d6a2474d00",
    "filters pens zeros tissue=0.1": "uint8 (64, 64, 3) aae9beadec4d6489",
    "filters small objects zeros tissue=0.1": "uint8 (64, 64, 3) 91f88daf954389d1",
    "checkerboard": "uint8 (32, 32, 3) 8ceb1cd0084543f6",
    "green quadrants tissue=0": "uint8 (32, 32, 3) 401be809d94420af",
    "black block tissue": "uint8 (32, 32, 3) e54deb2d6ba512b5",
    "black block normalized blur": "uint8 (32, 32, 3) e54deb2d6ba512b5",
    "black block masked blur": "uint8 (32, 32, 3) e54deb2d6ba512b5",
}
# Changed by he_preprocessing v2: legacy result, then the new one.
STAIN_MASK_ZEROS = ("uint8 (64, 64, 3) 165189596f438ae2", "uint8 (64, 64, 3) 9a40f63ad7c7549e")
MICROTOME = ("uint8 (64, 64, 3) 79c8d3a385b5234e", "uint8 (64, 64, 3) c05eae280b669096")


class Unchanged(StainNormalizerBase):
    """A normaliser that returns its input, so that only the stain mask acts on the tile."""

    stain_vectors = None

    def fit(self, reference):
        return self

    def transform(self, tile):
        return tile.copy()


def process(tile: np.ndarray, **settings) -> np.ndarray:
    return dataset(Single_WSI_Dataset, tile, tile.shape[0], **settings)[0]["target"]["img_array"]


def result_of(name: str) -> np.ndarray:
    tile, size, settings = cases()[name]
    return dataset(Single_WSI_Dataset, tile, size, **settings)[0]["target"]["img_array"]


class TestLegacyResults(unittest.TestCase):
    def test_cases_equal_legacy(self) -> None:
        self.assertEqual(LEGACY.keys() | {"microtome"}, cases().keys())
        for name, expected in {**LEGACY, **ZEROS_KEPT}.items():
            with self.subTest(case=name):
                self.assertEqual(run(Single_WSI_Dataset, name), expected)

    def test_kept_zeros_are_the_only_difference(self) -> None:
        self.assertLessEqual(ZEROS_KEPT.keys(), LEGACY.keys())
        # Elsewhere, changing the zeros to 1 gives the legacy tile again. With filters this does not hold,
        # because they write zeros of their own.
        for name in ZEROS_KEPT:
            if name.startswith(("filters", "green quadrants", "checkerboard")):
                continue
            with self.subTest(case=name):
                result = result_of(name)
                self.assertTrue((result == 0).any())
                self.assertEqual(digest(np.maximum(result, 1)), LEGACY[name])

    def test_microtome_pixels_change(self) -> None:
        legacy, new = MICROTOME
        self.assertNotEqual(legacy, new)
        self.assertEqual(run(Single_WSI_Dataset, "microtome"), new)


class TestChanges(unittest.TestCase):
    """Behaviour that he_preprocessing v2 changes; numbers refer to the Batch 2 list."""

    def test_1_small_tiles_raise(self) -> None:
        tile = tissue(20, 20)
        for settings in (
            {"tissue_percentage": 0.1},
            {"blurriness_threshold": 10, "bluriness_mode": "normalized"},
            {"blurriness_threshold": 10, "bluriness_mode": "masked"},
        ):
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "at least 21x21"):
                process(tile, **settings)
        np.testing.assert_array_equal(process(tile, blurriness_threshold=10), tile)

    def test_2_source_tile_is_unchanged(self) -> None:
        for name, (tile, size, settings) in cases().items():
            with self.subTest(case=name):
                before = tile.copy()
                dataset(Single_WSI_Dataset, tile, size, **settings)[0]
                np.testing.assert_array_equal(tile, before)

    def test_3_oversized_tile_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            dataset(Single_WSI_Dataset, tissue(33, 32), 32)[0]

    def test_4_filter_settings_must_be_complete(self) -> None:
        tile = tissue(32, 32)
        for key in FILTERS:
            filters = {name: value for name, value in FILTERS.items() if name != key}
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, f"missing keys: {key}$"):
                process(tile, filters2apply=filters)
        with self.assertRaisesRegex(ValueError, "unknown keys: extra"):
            process(tile, filters2apply={**FILTERS, "extra": 1})

    def test_5_stain_normaliser_must_be_fitted_v2(self) -> None:
        tile = tissue(32, 32)
        filters = {**FILTERS, "stain_norm": True}
        # Legacy returned a brightness-adjusted tile here, sha256 73fabc268fab6cef.
        no_reference = {"stain_norm_reference": {"dataset_level": None, "slide_level": None}}
        with self.assertRaisesRegex(RuntimeError, "fit"):
            process(tile, filters2apply={**filters, **no_reference})
        with self.assertRaisesRegex(TypeError, "stain_normalizer must be"):
            process(tile, filters2apply={**filters, "stain_normalizer": object()})
        # A valid checkpoint, so that only its name can be the reason for the error.
        normaliser = create_normalizer("macenko").fit(tissue(48, 48))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "normaliser.npz"
            normaliser.save(path)
            process(tile, filters2apply={**filters, "stain_normalizer": path})
            path = path.rename(path.with_suffix(".pickle"))
            with self.assertRaisesRegex(ValueError, "Convert legacy checkpoints"):
                process(tile, filters2apply={**filters, "stain_normalizer": path})

    def test_stain_mask(self) -> None:
        filters = {**FILTERS, "stain_norm": True, "stain_norm_mask": True, "stain_normalizer": Unchanged()}
        with self.assertRaisesRegex(ValueError, "at least 21x21"):  # legacy returned the tile
            process(tissue(20, 20), filters2apply=filters)
        # Without zeros, as in legacy.
        self.assertEqual(digest(process(tissue(64, 64), filters2apply=filters)), "uint8 (64, 64, 3) a2a1a31d5821414c")
        # Legacy changed zeros in the normalised tile to 1; now they stay 0.
        legacy, new = STAIN_MASK_ZEROS
        result = process(tissue(64, 64, zeros=True), filters2apply=filters)
        self.assertEqual(digest(result), new)
        self.assertEqual(digest(np.maximum(result, 1)), legacy)

    def test_5_fitted_stain_normaliser_is_used(self) -> None:
        # Shows that the settings reach the normaliser; it was not compared with legacy.
        tile = tissue(32, 32)
        reference = np.clip(tissue(48, 48).astype(int) - 25, 0, 255).astype(np.uint8)
        normaliser = create_normalizer("macenko", luminosity=True).fit(reference)
        expected = normaliser.transform(tile)
        self.assertNotEqual(digest(expected), digest(tile))
        result = process(tile, filters2apply={**FILTERS, "stain_norm": True, "stain_normalizer": normaliser})
        np.testing.assert_array_equal(result, expected)

    def test_7_gray_filter_works(self) -> None:
        tile = np.empty((32, 32, 3), np.uint8)
        tile[:, :16] = (120, 125, 130)  # channels within 15 of each other: gray
        tile[:, 16:] = (150, 60, 130)
        result = process(tile, filters2apply={**FILTERS, "grays": True, "mask_background": 230})
        self.assertTrue((result[:, :16] == 230).all())
        self.assertTrue((result[:, 16:] == (150, 60, 130)).all())

    def test_7_filter_padding_works(self) -> None:
        tile = tissue(32, 32)
        result = process(tile, filters2apply={**FILTERS, "tileSize": 40, "constant_pad_value": 7})
        expected = np.full((40, 40, 3), 7, np.uint8)
        expected[4:36, 4:36] = tile
        np.testing.assert_array_equal(result, expected)


class TestZeroValues(unittest.TestCase):
    """Change 8: checks no longer change 0 to 1. Legacy values were measured on the frozen code."""

    def test_checkerboard_is_kept(self) -> None:
        # Plain blur score against the threshold of 260000: legacy 258064 (values 1 and 128), now 262144.
        self.assertEqual(LEGACY["checkerboard"], "rejected")
        np.testing.assert_array_equal(result_of("checkerboard"), cases()["checkerboard"][0])

    def test_green_filter_sees_zero_green(self) -> None:
        # Legacy with the tissue filter: (131, 1, 52), (1, 60, 52), (131, 60, 52), (230, 230, 230).
        # A green value of 0 is background to the filter; 1 was tissue.
        expected = ((230, 230, 230), (0, 60, 52), (131, 60, 52), (230, 230, 230))
        for percentage in (None, 0):
            result = result_of(f"green quadrants tissue={percentage}")
            corners = (result[:16, :16], result[:16, 16:], result[16:, :16], result[16:, 16:])
            for corner, colour in zip(corners, expected):
                with self.subTest(tissue=percentage, colour=colour):
                    self.assertTrue((corner == colour).all())

    def test_black_block_single_resolution(self) -> None:
        # Legacy: 1 after the tissue, normalized and masked checks, 0 otherwise. The transform is never applied here.
        source = cases()["black block tissue"][0]
        transform = get_augmentor(split="val", patch_size=32)
        for name, settings in BLOCK_SETTINGS.items():
            for value in (None, transform):
                with self.subTest(check=name, transform=value is not None):
                    result = dataset(Single_WSI_Dataset, source.copy(), 32, transform=value, **settings)[0]
                    np.testing.assert_array_equal(result["target"]["img_array"], source)

    def test_black_block_multiresolution(self) -> None:
        # Legacy: 1 after the tissue, normalized and masked checks, so the transform did not replace it.
        kept = {"target": black_block(5), "context": black_block(6)}
        replaced = {key: tile.copy() for key, tile in kept.items()}
        for tile in replaced.values():
            tile[:8, :8] = 230
        both = get_augmentor(split="val", patch_size=32, additional_targets={"context": "image"})
        target_only = get_augmentor(split="val", patch_size=32)  # the context is not transformed
        for name in BLOCK_SETTINGS:
            for label, transform, expected in (
                ("none", None, kept),
                ("both", both, replaced),
                ("target only", target_only, {**replaced, "context": kept["context"]}),
            ):
                results = black_block_multires(Single_WSI_Dataset, name, transform)
                for key, result in results.items():
                    with self.subTest(check=name, transform=label, resolution=key):
                        np.testing.assert_array_equal(result, expected[key])


if __name__ == "__main__":
    unittest.main()

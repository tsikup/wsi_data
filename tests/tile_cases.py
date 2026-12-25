"""Synthetic tiles and settings for the tile dataset, shared with the legacy measurement.

This module needs only NumPy and the dataset class, so the same cases run on the frozen
legacy code and on the package. LEGACY in test_tile_preprocessing.py holds the legacy results.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

FILTERS = {
    "green": False,
    "grays": False,
    "redPen": False,
    "greenPen": False,
    "bluePen": False,
    "remove_microtome_artifacts": False,
    "stain_norm": False,
    "stain_norm_mask": False,
    "stain_norm_luminosity": True,
    "stain_norm_method": "macenko",
    "remove_small_objects": False,
    "apply_mask": False,
    "mask_background": None,
    "constant_pad_value": 230,
    "tileSize": None,
}

# Settings that run each check on a tile and accept it.
BLOCK_SETTINGS = {
    "no check": {},
    "tissue": {"tissue_percentage": 0.1},
    "plain blur": {"blurriness_threshold": 1},
    "normalized blur": {"blurriness_threshold": 1, "bluriness_mode": "normalized"},
    "masked blur": {"blurriness_threshold": 1, "bluriness_mode": "masked"},
}


def tissue(height: int, width: int, *, zeros: bool = False) -> np.ndarray:
    """Coloured discs on a bright background; zeros adds a black block and a zero-green stripe."""
    rng = np.random.default_rng(3)
    image = np.full((height, width, 3), 240, np.uint8)
    rows, cols = np.mgrid[:height, :width]
    for _ in range(8):
        row, col = rng.integers(0, height), rng.integers(0, width)
        radius = rng.integers(3, 10)
        image[(rows - row) ** 2 + (cols - col) ** 2 < radius**2] = rng.integers([90, 30, 90], [200, 120, 200])
    image = np.clip(image + rng.integers(-8, 9, image.shape), 0, 255).astype(np.uint8)
    if zeros:
        image[: height // 4, : width // 4] = 0
        image[height // 2, :, 1] = 0
    return image


def pens(image: np.ndarray) -> np.ndarray:
    """Add red, green and blue ink stripes, each wide enough to survive the filter's closing."""
    image = image.copy()
    for start, colour in ((20, (200, 20, 40)), (36, (40, 150, 120)), (52, (40, 60, 160))):
        image[start : start + 8] = colour
    return image


def checkerboard() -> np.ndarray:
    """Single pixels of 0 and 128, for which the plain blur score depends on the zeros."""
    rows, cols = np.mgrid[:32, :32]
    return np.repeat(((rows + cols) % 2 * 128).astype(np.uint8)[..., None], 3, axis=2)


def quadrants() -> np.ndarray:
    """Four 16x16 colours: zero green, zero red, tissue without zeros, background."""
    image = np.empty((32, 32, 3), np.uint8)
    image[:16, :16] = (131, 0, 52)
    image[:16, 16:] = (0, 60, 52)
    image[16:, :16] = (131, 60, 52)
    image[16:, 16:] = (240, 240, 240)
    return image


def black_block(seed: int = 5) -> np.ndarray:
    """Noise without zeros, except for a black 8x8 corner."""
    image = np.random.default_rng(seed).integers(60, 200, (32, 32, 3)).astype(np.uint8)
    image[:8, :8] = 0
    return image


def dataset(cls: type, tile: Any, tile_size: int, **settings: Any) -> Any:
    """A one-tile dataset whose slide returns the given array (or dict of arrays) itself, not a copy."""
    slide = SimpleNamespace(get_data=lambda **kwargs: tile)
    image_file = SimpleNamespace(path=Path("slide.synthetic"), open=lambda: slide)
    annotation = SimpleNamespace(center=(5, 5))
    return cls(image_file, [annotation], tile_size=tile_size, **{"spacing": 0.5, **settings})


def digest(image: Any) -> str:
    if image is None:
        return "rejected"
    image = np.asarray(image)
    return f"{image.dtype} {image.shape} {hashlib.sha256(image.tobytes()).hexdigest()[:16]}"


def cases() -> dict[str, tuple[np.ndarray, int, dict[str, Any]]]:
    """Case name to (tile, tile size, dataset settings)."""
    out = {}
    for shape in ((50, 64), (64, 51), (33, 47)):
        out[f"pad {shape}"] = (tissue(*shape), 64, {})
    for size in (32, 64):
        tiles = {
            "tissue": tissue(size, size),
            "zeros": tissue(size, size, zeros=True),
            "white": np.full((size, size, 3), 245, np.uint8),
            "black": np.zeros((size, size, 3), np.uint8),
        }
        for kind, tile in tiles.items():
            for threshold in (0.1, 0.99):
                out[f"tissue filter {kind} {size} {threshold}"] = (tile, size, {"tissue_percentage": threshold})
    for shape in ((20, 21), (21, 20), (21, 21)):
        out[f"tissue filter {shape}"] = (tissue(*shape), 21, {"tissue_percentage": 0.1})
    # A pad value of 0 puts zeros in the border.
    for mode in (None, "normalized", "masked"):
        blur = {"blurriness_threshold": 10, "bluriness_mode": mode}
        out[f"zero padding blur {mode}"] = (tissue(50, 64), 64, {"constant_pad_value": 0, **blur})
    out["zero padding tissue filter"] = (tissue(50, 64), 64, {"constant_pad_value": 0, "tissue_percentage": 0.1})
    both = {"plain": tissue(64, 64), "zeros": tissue(64, 64, zeros=True)}
    for kind, tile in both.items():
        for percentage in (None, 0.1):
            for mode in (None, "normalized", "masked"):
                # The two middle thresholds separate the modes: plain < masked < normalized scores.
                for threshold in (10, 10_000, 14_300 if kind == "plain" else 17_000, 100_000):
                    out[f"blur {mode} {threshold} {kind} tissue={percentage}"] = (
                        tile,
                        64,
                        {"blurriness_threshold": threshold, "bluriness_mode": mode, "tissue_percentage": percentage},
                    )
            for name, on in {
                "off": (),
                "green": ("green",),
                "red pen": ("redPen",),
                "green pen": ("greenPen",),
                "blue pen": ("bluePen",),
                "pens": ("redPen", "greenPen", "bluePen"),
                "small objects": ("remove_small_objects",),
            }.items():
                filters = {**FILTERS, **dict.fromkeys(on, True)}
                out[f"filters {name} {kind} tissue={percentage}"] = (
                    pens(tile) if "pen" in name else tile,
                    64,
                    {"filters2apply": filters, "tissue_percentage": percentage},
                )
    # Zero values, which legacy changed to 1 after the tissue filter and the normalized and masked blur checks.
    blur = {"blurriness_threshold": 260_000}
    out["checkerboard"] = (checkerboard(), 32, {"tissue_percentage": 0, **blur})
    green = {**FILTERS, "green": True, "mask_background": 230}
    for percentage in (None, 0):
        out[f"green quadrants tissue={percentage}"] = (
            quadrants(),
            32,
            {"filters2apply": green, "tissue_percentage": percentage},
        )
    for name, settings in BLOCK_SETTINGS.items():
        out[f"black block {name}"] = (black_block(), 32, settings)
    dark = tissue(64, 64)
    dark[12:52, 12:52] = (150, 60, 130)  # wider than the filter's 30-pixel closing
    out["microtome"] = (dark, 64, {"filters2apply": {**FILTERS, "remove_microtome_artifacts": True}})
    return out


def run(cls: type, name: str) -> str:
    tile, size, settings = cases()[name]
    return digest(dataset(cls, tile.copy(), size, **settings)[0]["target"]["img_array"])


def black_block_multires(cls: type, name: str, transform: Any) -> dict[str, np.ndarray]:
    """Target (seed 5) and context (seed 6) results for black_block tiles with one entry of BLOCK_SETTINGS."""
    settings = {
        key: value if key == "bluriness_mode" else {"target": value, "context": value}
        for key, value in BLOCK_SETTINGS[name].items()
    }
    tiles = {"target": black_block(5), "context": black_block(6)}
    item = dataset(cls, tiles, 32, spacing={"target": 0.5, "context": 2.0}, transform=transform, **settings)[0]
    return {key: np.asarray(item[key]["img_array"]) for key in tiles}

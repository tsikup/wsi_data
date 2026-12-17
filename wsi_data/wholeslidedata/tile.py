from collections.abc import Sequence
from dataclasses import dataclass
import warnings


@dataclass(frozen=True)
class TilePlan:
    level: int
    native_spacing: float
    read_width: int
    read_height: int
    x0: int
    y0: int
    width0: int
    height0: int


def plan_tile(
    x: int,
    y: int,
    width: int,
    height: int,
    spacing: float,
    *,
    spacings: Sequence[float],
    downsamplings: Sequence[float],
    center: bool = True,
    relative: bool = False,
) -> TilePlan:
    """Plan a single-level tile read and its level-0 bounding box.

    Assumes a valid pyramid: ``spacings`` is a non-empty, positive, sorted
    sequence with matching backend ``downsamplings`` of the same length.

    Coordinate convention:
    - Selects the level with spacing closest to ``spacing`` (breaking ties in
      favor of the lower level index).
    - If ``abs(spacings[level] - spacing) > spacing * 0.3``, decrements
      ``level`` by 1 when ``spacings[level] > spacing`` (clamped to 0), emits a
      ``UserWarning``, computes ``factor = spacing / native_spacing`` (raising
      ``AssertionError('Scaling factor must be > 1')`` unless ``factor > 1``),
      and scales the read size to ``(int(width * factor), int(height * factor))``
      before applying centering and computing the level-0 footprint. Otherwise,
      keeps ``(width, height)`` unchanged at the selected native level.
    - If ``relative`` is True, ``(x, y)`` are in the selected native level and
      are converted to level-0 by multiplying by ``int(downsamplings[level])``;
      otherwise ``(x, y)`` are already in level-0 coordinates.
    - If ``center`` is True, ``(x, y)`` denotes the tile center, so
      ``(read_width // 2) * int(downsamplings[level])`` and
      ``(read_height // 2) * int(downsamplings[level])`` are subtracted to
      produce the top-left level-0 origin ``(x0, y0)``; otherwise ``(x0, y0)``
      is already the top-left origin.
    - ``(width0, height0)`` follow the integer level-0 coordinate convention
      ``(read_width * int(downsamplings[level]), read_height * int(downsamplings[level]))``
      rather than exact physical fractional coverage.
    """
    level = min(range(len(spacings)), key=lambda idx: abs(spacings[idx] - spacing))
    read_width = width
    read_height = height
    if abs(spacings[level] - spacing) > spacing * 0.3:
        if spacings[level] > spacing:
            level = max(0, level - 1)
        native_spacing = float(spacings[level])
        # Legacy wording says "0.3%", though the threshold multiplier is actually 30% (0.3).
        warnings.warn(
            f"spacing {spacing} outside margin (0.3%) for {list(spacings)}, "
            "returning left bisected spacing.",
            UserWarning,
            stacklevel=2,
        )
        factor = spacing / native_spacing
        if not (factor > 1):
            raise AssertionError("Scaling factor must be > 1")
        read_width = int(width * factor)
        read_height = int(height * factor)
    else:
        native_spacing = float(spacings[level])

    downsample = int(downsamplings[level])
    x0 = x * downsample if relative else x
    y0 = y * downsample if relative else y
    if center:
        x0 -= (read_width // 2) * downsample
        y0 -= (read_height // 2) * downsample
    return TilePlan(
        level=level,
        native_spacing=native_spacing,
        read_width=read_width,
        read_height=read_height,
        x0=x0,
        y0=y0,
        width0=read_width * downsample,
        height0=read_height * downsample,
    )

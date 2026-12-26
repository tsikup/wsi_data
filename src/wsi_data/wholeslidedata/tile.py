"""Plan which pixels of a slide to read for a tile at a given spacing."""
from collections.abc import Sequence
from dataclasses import dataclass
import warnings


@dataclass(frozen=True)
class TilePlan:
    """
    What to read from a slide for one tile. `plan_tile` and `plan_tile_at_level` return it.

    :ivar level: level to read
    :ivar native_spacing: spacing of this level, in µm per pixel
    :ivar read_width: width to read, in pixels of this level
    :ivar read_height: height to read, in pixels of this level
    :ivar x0: left side of the tile, in pixels of level 0
    :ivar y0: upper side of the tile, in pixels of level 0
    :ivar width0: width of the tile, in pixels of level 0
    :ivar height0: height of the tile, in pixels of level 0
    """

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
    """
    Plan a single-level tile read and its level-0 bounding box.

    The level with the spacing closest to ``spacing`` is read; if two are equally close, the finer one. If it differs by
    more than 30%, a warning is given and the tile must be resized after reading: a level that is coarser than
    ``spacing`` is replaced by the next finer one, and ``read_width`` and ``read_height`` are ``width`` and ``height``
    multiplied by ``spacing / native_spacing``, rounded down. Otherwise they are ``width`` and ``height``.

    Positions and sizes at level 0 use the downsampling of the level rounded down to a whole number, so they can differ
    a little from the exact physical size.

    :param x: horizontal position of the tile
    :param y: vertical position of the tile
    :param width: width of the tile, in pixels at ``spacing``
    :param height: height of the tile, in pixels at ``spacing``
    :param spacing: µm per pixel of the tile
    :param spacings: spacing of each level of the slide, sorted from fine to coarse
    :param downsamplings: downsampling of each level compared with level 0, in the same order
    :param center: True if ``(x, y)`` is the centre of the tile, False if it is the upper left corner
    :param relative: False if ``(x, y)`` is in pixels of level 0, True if it is in pixels of the level that is read
    :return: the plan
    :raises AssertionError: if the tile must be resized but the slide has no finer level
    """
    level = min(range(len(spacings)), key=lambda idx: abs(spacings[idx] - spacing))
    rescale = abs(spacings[level] - spacing) > spacing * 0.3
    if rescale:
        if spacings[level] > spacing:
            level = max(0, level - 1)
        # Legacy wording says "0.3%", though the threshold multiplier is actually 30% (0.3).
        warnings.warn(
            f"spacing {spacing} outside margin (0.3%) for {list(spacings)}, "
            "returning left bisected spacing.",
            UserWarning,
            stacklevel=2,
        )
        if not (spacing / float(spacings[level]) > 1):
            raise AssertionError("Scaling factor must be > 1")
    return plan_tile_at_level(
        x,
        y,
        width,
        height,
        spacing,
        level,
        rescale,
        spacings=spacings,
        downsamplings=downsamplings,
        center=center,
        relative=relative,
    )


def plan_tile_at_level(
    x: int,
    y: int,
    width: int,
    height: int,
    spacing: float,
    level: int,
    rescale: bool,
    *,
    spacings: Sequence[float],
    downsamplings: Sequence[float],
    center: bool = True,
    relative: bool = False,
) -> TilePlan:
    """
    Plan a tile read as in `plan_tile`, for a level that is already chosen.

    :param x: horizontal position of the tile
    :param y: vertical position of the tile
    :param width: width of the tile, in pixels at ``spacing``
    :param height: height of the tile, in pixels at ``spacing``
    :param spacing: µm per pixel of the tile
    :param level: level to read
    :param rescale: True if the tile will be resized after reading, so that more pixels are read. If False, ``width``
        and ``height`` are read as they are.
    :param spacings: spacing of each level of the slide
    :param downsamplings: downsampling of each level compared with level 0, in the same order
    :param center: True if ``(x, y)`` is the centre of the tile, False if it is the upper left corner
    :param relative: False if ``(x, y)`` is in pixels of level 0, True if it is in pixels of ``level``
    :return: the plan
    :raises AssertionError: if ``rescale`` is True but the level is not finer than ``spacing``
    """
    native_spacing = float(spacings[level])
    read_width = width
    read_height = height
    if rescale:
        factor = spacing / native_spacing
        assert factor > 1, "Scaling factor must be > 1"
        read_width = int(width * factor)
        read_height = int(height * factor)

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

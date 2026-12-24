"""The C-WSD-08 case body, ported from the frozen B5 capture script. The images and annotations are synthetic.

Ported: "mutated" compares descriptions of the images, because the frozen comparison helper is not in this package.
"""
from __future__ import annotations

from typing import Any

from PIL import Image

from parity.cases_tiles import observe
from parity.cases_wsd import _capture, _make_annotation, make_image_and_mask, snap
from parity.compare import describe


def c_wsd_08() -> dict[str, Any]:
    """C-WSD-08: get_annotation_mask, draw_tiles, draw_relative_annotations, crop_data."""
    from wsi_data.wholeslidedata import utils as wsd_utils

    base_rgb, _ = make_image_and_mask(16, 16, seed=0)
    base_2d = base_rgb[:, :, 0].copy()

    def _make_anns() -> list[Any]:
        return [
            _make_annotation(0, (2, 2, 10, 10), "tissue", 1),
            _make_annotation(1, (8, 8, 14, 14), "tumor", 2),
        ]

    # 1. crop_data (fully snappable via observe)
    crop_results = {
        "rgb_8x8": observe(wsd_utils.crop_data, base_rgb.copy(), (8, 8)),
        "rgb_same": observe(wsd_utils.crop_data, base_rgb.copy(), (16, 16)),
        "rgb_asym": observe(wsd_utils.crop_data, base_rgb.copy(), (10, 6)),
        "gray_8x8": observe(wsd_utils.crop_data, base_2d.copy(), (8, 8)),
        "oob_32x32": observe(wsd_utils.crop_data, base_rgb.copy(), (32, 32)),
        "zero_0x0": observe(wsd_utils.crop_data, base_rgb.copy(), (0, 0)),
        "neg_shape": observe(wsd_utils.crop_data, base_rgb.copy(), (-4, 4)),
    }

    # 2. draw_tiles (PIL Image & ndarray inputs)
    draw_tiles_results = {
        "pil_valid": observe(wsd_utils.draw_tiles, Image.fromarray(base_rgb.copy()), [(4, 4), (12, 12)], 4),
        "pil_empty": observe(wsd_utils.draw_tiles, Image.fromarray(base_rgb.copy()), [], 4),
        "pil_oob": observe(wsd_utils.draw_tiles, Image.fromarray(base_rgb.copy()), [(-4, -4)], 4),
        "pil_zero_size": observe(wsd_utils.draw_tiles, Image.fromarray(base_rgb.copy()), [(8, 8)], 0),
        "ndarray_input": observe(wsd_utils.draw_tiles, base_rgb.copy(), [(4, 4), (12, 12)], 4),
    }

    # 3. draw_relative_annotations (check image mutation explicitly)
    def _obs_draw_rel(img_in: Any, anns: list[Any], scale: float = 1.0, rel_bounds: list[int] | None = None) -> dict[str, Any]:
        rb = [0, 0] if rel_bounds is None else list(rel_bounds)
        before_img = snap(img_in)
        call = _capture(lambda: wsd_utils.draw_relative_annotations(img_in, anns, scale=scale, relative_bounds=rb))
        after_img = snap(img_in)
        return {
            "before_image": before_img,
            "after_image": after_img,
            "mutated": describe(before_img) != describe(after_img),
            "call": call,
        }

    draw_rel_results = {
        "pil_default": _obs_draw_rel(Image.fromarray(base_rgb.copy()), _make_anns(), scale=1.0, rel_bounds=[0, 0]),
        "pil_scaled_shifted": _obs_draw_rel(Image.fromarray(base_rgb.copy()), _make_anns(), scale=0.5, rel_bounds=[2, 2]),
        "pil_empty_anns": _obs_draw_rel(Image.fromarray(base_rgb.copy()), [], scale=1.0, rel_bounds=[0, 0]),
        "ndarray_input": _obs_draw_rel(base_rgb.copy(), _make_anns(), scale=1.0, rel_bounds=[0, 0]),
    }

    # 4. get_annotation_mask (check image mutation explicitly)
    def _obs_ann_mask(img_in: Any, anns: list[Any]) -> dict[str, Any]:
        before_img = snap(img_in)
        call = _capture(lambda: wsd_utils.get_annotation_mask(img_in, anns))
        after_img = snap(img_in)
        return {
            "before_image": before_img,
            "after_image": after_img,
            "mutated": describe(before_img) != describe(after_img),
            "call": call,
        }

    mask_results = {
        "ndarray_valid": _obs_ann_mask(base_rgb.copy(), _make_anns()),
        "pil_valid": _obs_ann_mask(Image.fromarray(base_rgb.copy()), _make_anns()),
        "ndarray_empty": _obs_ann_mask(base_rgb.copy(), []),
    }

    return {
        "crop_data": crop_results,
        "draw_tiles": draw_tiles_results,
        "draw_relative_annotations": draw_rel_results,
        "get_annotation_mask": mask_results,
    }

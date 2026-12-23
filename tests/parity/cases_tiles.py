"""C-AUG-01, C-AUG-04 (subset) and C-WSI-01 case bodies, ported from the frozen B5 capture scripts.

Slides and annotations are synthetic; the package code and he_preprocessing are real.
Differences from the frozen bodies are marked "Ported:".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock

import numpy as np

from parity.cases_wsd import (
    _capture,
    _make_annotation,
    _proj_value,
    derive_seed,
    make_image_and_mask,
    normalize_temp_paths,
    qualname,
    snap,
)
from parity.compare import describe


def observe(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run fn(*args, **kwargs) and record before/after inputs, result, or exception."""
    if not callable(fn):
        raise TypeError(f"fn must be callable, got {qualname(fn)}")
    before = {"args": [snap(a) for a in args], "kwargs": {k: snap(v) for k, v in kwargs.items()}}
    status, raw_result, exc_info = "ok", None, None
    try:
        raw_result = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        status = "exception"
        exc_info = {"type": qualname(exc), "message": normalize_temp_paths(str(exc))}
    after = {"args": [snap(a) for a in args], "kwargs": {k: snap(v) for k, v in kwargs.items()}}
    return {
        "status": status, "before": before, "after": after,
        "mutated": describe(before) != describe(after),
        "result": snap(raw_result) if status == "ok" else None,
        "exception": exc_info,
    }


class FakeSlide:
    """Deterministic in-memory slide object implementing legacy get_data."""

    __module__ = "fixtures"  # Ported: the references record the frozen module name of this class.

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)

    def _tile(self, x: int | float, y: int | float, width: int, height: int, spacing: float, center: bool) -> tuple[np.ndarray, np.ndarray]:
        tile_seed = derive_seed(self.seed, float(x), float(y), int(width), int(height), float(spacing), bool(center))
        return make_image_and_mask(height=int(height), width=int(width), seed=tile_seed)

    def get_data(
        self, x: int | float, y: int | float, width: int, height: int,
        spacing: float | dict[str, float], center: bool = True, with_mask: bool = False,
    ) -> Any:
        if isinstance(spacing, dict):
            imgs, masks = {}, {}
            for key, sp_val in spacing.items():
                imgs[key], masks[key] = self._tile(x, y, width, height, float(sp_val), center)
            return (imgs, masks) if with_mask else imgs
        img, mask = self._tile(x, y, width, height, float(spacing), center)
        return (img, mask) if with_mask else img

    def close(self) -> None:
        pass


class FakeImageFile:
    """Fake image file wrapper exposing .path and .open()."""

    def __init__(self, path: str | Path, seed: int = 0) -> None:
        self.path = Path(path)
        self.seed = int(seed)

    def open(self) -> FakeSlide:
        return FakeSlide(seed=self.seed)


def _make_rgb_tile(height: int = 8, width: int = 8, seed: int = 0) -> np.ndarray:
    img, _ = make_image_and_mask(height=height, width=width, seed=seed)
    return img.copy()


def _describe_compose(comp: Any) -> dict[str, Any]:
    def _desc(transform: Any) -> dict[str, Any]:
        info: dict[str, Any] = {"type": qualname(transform), "p": float(transform.p)}
        if hasattr(transform, "transforms"):
            info["transforms"] = [_desc(sub) for sub in transform.transforms]
        return info

    return {
        "type": qualname(comp),
        "p": float(comp.p),
        "transforms": [_desc(t) for t in comp.transforms],
        "additional_targets": dict(getattr(comp, "additional_targets", None) or {}),
    }


def c_aug_01() -> dict[str, Any]:
    import albumentations as A
    from wsi_data.augmentations import ReplaceBackgroundColor

    tile_match = _make_rgb_tile(8, 8, seed=0)
    tile_match[0:2, 0:2] = 0
    tile_match[2:4, 2:4] = [10, 20, 30]

    tile_no_match = np.clip(_make_rgb_tile(8, 8, seed=1), 15, 250).astype(np.uint8)
    gray_tile = tile_match[:, :, 0].copy()
    gray_tile[0:2, 0:2] = 0

    def _meta(old_c: Any, new_c: Any, rgb: bool) -> dict[str, Any]:
        t = ReplaceBackgroundColor(old_color=old_c, new_color=new_c, rgb=rgb)
        return {
            "old_color": t.old_color,
            "new_color": t.new_color,
            # Ported: albumentations 2 has no always_apply; None keeps the other fields compared.
            "always_apply": getattr(t, "always_apply", None),
            "p": float(t.p),
            "init_args_names": t.get_transform_init_args_names(),
        }

    def _apply(img: np.ndarray, old_c: Any, new_c: Any, rgb: bool) -> np.ndarray:
        t = ReplaceBackgroundColor(old_color=old_c, new_color=new_c, rgb=rgb, always_apply=True, p=1.0)
        return t.apply(img)

    def _compose_apply(img: np.ndarray) -> np.ndarray:
        comp = A.Compose([ReplaceBackgroundColor(old_color=0, new_color=230, rgb=True, always_apply=True, p=1.0)])
        return comp(image=img)["image"]

    def _compose_roundtrip(img: np.ndarray) -> np.ndarray:
        comp = A.Compose([ReplaceBackgroundColor(old_color=0, new_color=230, rgb=True, always_apply=True, p=1.0)])
        rebuilt = A.from_dict(A.to_dict(comp))
        return rebuilt(image=img)["image"]

    return {
        "meta_scalar_rgb": observe(_meta, 0, 230, True),
        "meta_tuple_rgb": observe(_meta, (10, 20, 30), (200, 210, 220), True),
        "meta_rgb_false": observe(_meta, 0, 128, False),
        "apply_scalar_rgb_match": observe(_apply, tile_match.copy(), 0, 230, True),
        "apply_scalar_rgb_no_match": observe(_apply, tile_no_match.copy(), 0, 230, True),
        "apply_tuple_rgb": observe(_apply, tile_match.copy(), (10, 20, 30), (200, 210, 220), True),
        "apply_rgb_false_gray": observe(_apply, gray_tile.copy(), 0, 128, False),
        "compose_apply": observe(_compose_apply, tile_match.copy()),
        "compose_roundtrip": observe(_compose_roundtrip, tile_match.copy()),
        "invalid_shape_1d": observe(_apply, np.zeros((8,), dtype=np.uint8), 0, 230, True),
        "invalid_dtype_float32": observe(_apply, np.zeros((4, 4, 3), dtype=np.float32), 0, 230, True),
        "missing_required_args": observe(lambda: ReplaceBackgroundColor()),
    }


def c_aug_04() -> dict[str, Any]:
    from wsi_data.augmentations import get_augmentor

    tile_a = _make_rgb_tile(32, 32, seed=0)
    tile_a[0:4, 0:4] = 0

    def _build_and_apply(
        img: np.ndarray,
        split: str,
        enable_aug: bool,
        enable_stain: bool,
        replace_bg: bool,
        patch_size: int = 16,
        constant_pad_value: int = 230,
    ) -> dict[str, Any]:
        comp = get_augmentor(
            patch_size=patch_size,
            enable_augmentation=enable_aug,
            enable_stain_augmentation=enable_stain,
            replace_background=replace_bg,
            constant_pad_value=constant_pad_value,
            split=split,
            additional_targets=None,
        )
        out = comp(image=img)
        return {"compose": _describe_compose(comp), "out": {k: snap(v) for k, v in out.items()}}

    return {
        # Ported: the three other train_* subcases differ through albumentations 2 (Batch 4).
        # Their second image and additional_targets are left out too.
        "train_aug_disabled": observe(_build_and_apply, tile_a.copy(), "train", False, True, True),
        "val_default": observe(_build_and_apply, tile_a.copy(), "val", True, True, True),
        "test_no_replace_bg": observe(_build_and_apply, tile_a.copy(), "test", True, False, False),
        "invalid_split": observe(lambda: get_augmentor(split="invalid")),
    }


def c_wsi_01() -> dict[str, Any]:
    """C-WSI-01: Single_WSI_Dataset (__init__, collate_fn, __len__, assert_validity, get_item, open_wsi, __getitem__)."""
    import wsi_data.datasets.wsi_datasets as wsi_ds_mod

    WholeSlideAnnotation = wsi_ds_mod.WholeSlideAnnotation
    WholeSlideAnnotationFile = wsi_ds_mod.WholeSlideAnnotationFile
    Single_WSI_Dataset = wsi_ds_mod.Single_WSI_Dataset

    def _make_anns() -> list[Any]:
        return [
            _make_annotation(0, (8, 8, 16, 16), "tissue", 1),
            _make_annotation(1, (24, 24, 32, 32), "tissue", 1),
            _make_annotation(2, (40, 40, 48, 48), "tumor", 2),
        ]

    def _make_wsa_mock(anns: list[Any]) -> MagicMock:
        wsa_file = MagicMock(spec=WholeSlideAnnotationFile)
        wsa_opened = MagicMock(spec=WholeSlideAnnotation)
        wsa_opened.annotations = list(anns)
        wsa_file.open.return_value = wsa_opened
        return wsa_file

    results: dict[str, Any] = {}

    # 1. Single-resolution, segmentation=False
    anns_single = _make_anns()
    img_file_single = FakeImageFile(Path("slide_single.synthetic"), seed=0)
    ds_single = Single_WSI_Dataset(
        image_file=img_file_single,
        annotations=anns_single,
        tile_size=8,
        spacing=0.5,
        segmentation=False,
    )
    open_ret = ds_single.open_wsi()
    item0 = ds_single[0]
    item1 = ds_single[1]
    results["single_res"] = {
        "len": len(ds_single),
        "assert_validity": _capture(lambda: ds_single.assert_validity()),
        "open_wsi_return": _proj_value(open_ret),
        "wsi_assigned": getattr(ds_single, "wsi", None) is not None,
        "wsi_type": qualname(ds_single.wsi) if getattr(ds_single, "wsi", None) is not None else None,
        "getitem_0": _proj_value(item0),
        "get_item_0": _capture(lambda: ds_single.get_item(0)),
        "getitem_1": _proj_value(item1),
        "getitem_oob": _capture(lambda: ds_single[99]),
    }

    # 2. Multi-resolution, segmentation=False
    anns_multi = _make_anns()
    ds_multi = Single_WSI_Dataset(
        image_file=FakeImageFile(Path("slide_multi.synthetic"), seed=1),
        annotations=anns_multi,
        tile_size=8,
        spacing={"target": 0.5, "context": 2.0},
        segmentation=False,
    )
    results["multi_res"] = {
        "len": len(ds_multi),
        "getitem_0": _capture(lambda: ds_multi[0]),
    }

    # 3. Single-resolution, segmentation=True with mocked WholeSlideAnnotationFile
    anns_seg_s = _make_anns()
    wsa_s = _make_wsa_mock(anns_seg_s)
    ds_seg_s = Single_WSI_Dataset(
        image_file=FakeImageFile(Path("slide_seg_s.synthetic"), seed=2),
        annotations=anns_seg_s,
        tile_size=8,
        spacing=0.5,
        segmentation=True,
        wsa=wsa_s,
    )
    results["single_res_seg"] = {
        "open_wsi": _capture(lambda: ds_seg_s.open_wsi()),
        "wsa_open_called": wsa_s.open.called,
        "getitem_0": _capture(lambda: ds_seg_s[0]),
    }

    # 4. Multi-resolution, segmentation=True with mocked WholeSlideAnnotationFile
    anns_seg_m = _make_anns()
    wsa_m = _make_wsa_mock(anns_seg_m)
    ds_seg_m = Single_WSI_Dataset(
        image_file=FakeImageFile(Path("slide_seg_m.synthetic"), seed=3),
        annotations=anns_seg_m,
        tile_size=8,
        spacing={"target": 0.5, "context": 2.0},
        segmentation=True,
        wsa=wsa_m,
    )
    results["multi_res_seg"] = {
        "getitem_0": _capture(lambda: ds_seg_m[0]),
    }

    # 5. Preprocessing filters: blurriness_threshold & tissue_percentage
    ds_blur_strict = Single_WSI_Dataset(
        image_file=FakeImageFile(Path("slide_blur.synthetic"), seed=4),
        annotations=_make_anns(),
        tile_size=8,
        spacing=0.5,
        blurriness_threshold=1_000_000_000,
        tissue_percentage=None,
    )
    ds_tissue_strict = Single_WSI_Dataset(
        image_file=FakeImageFile(Path("slide_tissue.synthetic"), seed=4),
        annotations=_make_anns(),
        tile_size=8,
        spacing=0.5,
        blurriness_threshold=None,
        tissue_percentage=0.99,
    )
    ds_filters_pass = Single_WSI_Dataset(
        image_file=FakeImageFile(Path("slide_pass.synthetic"), seed=4),
        annotations=_make_anns(),
        tile_size=8,
        spacing=0.5,
        blurriness_threshold=0,
        tissue_percentage=0.0,
    )
    results["filters"] = {
        "blur_strict": _capture(lambda: ds_blur_strict[0]),
        "tissue_strict": _capture(lambda: ds_tissue_strict[0]),
        "filters_pass": _capture(lambda: ds_filters_pass[0]),
    }

    # 6. collate_fn with valid items, mixed None items, all None, filtered items, and empty list
    filtered_sample = ds_blur_strict[0]
    results["collate_fn"] = {
        "valid": _capture(lambda: Single_WSI_Dataset.collate_fn([ds_single[0], ds_single[1]])),
        "with_none": _capture(lambda: Single_WSI_Dataset.collate_fn([ds_single[0], None, ds_single[1]])),
        "all_none": _capture(lambda: Single_WSI_Dataset.collate_fn([None, None])),
        "with_filtered": _capture(
            lambda: Single_WSI_Dataset.collate_fn([ds_single[0], filtered_sample, ds_single[1]])
        ),
        "all_filtered": _capture(lambda: Single_WSI_Dataset.collate_fn([filtered_sample, ds_blur_strict[1]])),
        "empty": _capture(lambda: Single_WSI_Dataset.collate_fn([])),
    }

    # 7. assert_validity failure cases
    results["invalid_configs"] = {
        "seg_without_wsa": _capture(
            lambda: Single_WSI_Dataset(
                image_file=FakeImageFile(Path("bad1.synthetic"), seed=0),
                annotations=_make_anns(),
                tile_size=8,
                spacing=0.5,
                segmentation=True,
                wsa=None,
            )
        ),
        "bad_spacing_type": _capture(
            lambda: Single_WSI_Dataset(
                image_file=FakeImageFile(Path("bad2.synthetic"), seed=0),
                annotations=_make_anns(),
                tile_size=8,
                spacing="invalid",
            )
        ),
        "empty_spacing_dict": _capture(
            lambda: Single_WSI_Dataset(
                image_file=FakeImageFile(Path("bad3.synthetic"), seed=0),
                annotations=_make_anns(),
                tile_size=8,
                spacing={},
            )
        ),
        "zero_tile_size": _capture(
            lambda: Single_WSI_Dataset(
                image_file=FakeImageFile(Path("bad4.synthetic"), seed=0),
                annotations=_make_anns(),
                tile_size=0,
                spacing=0.5,
            )
        ),
        "empty_annotations": _capture(
            lambda: Single_WSI_Dataset(
                image_file=FakeImageFile(Path("bad5.synthetic"), seed=0),
                annotations=[],
                tile_size=8,
                spacing=0.5,
            )
        ),
        "float_blurriness_threshold": _capture(
            lambda: Single_WSI_Dataset(
                image_file=FakeImageFile(Path("bad6.synthetic"), seed=0),
                annotations=_make_anns(),
                tile_size=8,
                spacing=0.5,
                blurriness_threshold=0.5,
            )
        ),
    }

    return results

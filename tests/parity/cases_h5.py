"""The C-H5-01, C-H5-02, C-H5-03, C-H5-04 and C-H5-05 case bodies, ported from the frozen B5 capture script.

The HDF5 files are synthetic; the dataset code under test is real. The bodies follow the
frozen ones so that the results stay comparable. Differences are marked "Ported:".
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from typing import Any

import albumentations as A
import h5py
import numpy as np
import torch

from parity.cases_tiles import observe
from parity.cases_wsd import derive_seed, make_image_and_mask, normalize_temp_paths, qualname, snap


def _write_synthetic_h5(
    path: str | Path, *, n_samples: int = 4, height: int = 16, width: int = 16, feature_dim: int = 8, seed: int = 0
) -> Path:
    """Write a small deterministic synthetic HDF5 dataset matching legacy schema."""
    if min(n_samples, height, width, feature_dim) <= 0:
        raise ValueError("n_samples, height, width, and feature_dim must be positive")
    out_path = Path(path)
    rng = np.random.default_rng(int(seed))
    x_target = np.empty((n_samples, height, width, 3), dtype=np.uint8)
    x_context = np.empty((n_samples, height, width, 3), dtype=np.uint8)
    for idx in range(n_samples):
        x_target[idx], _ = make_image_and_mask(height, width, derive_seed(seed, "target", idx))
        x_context[idx], _ = make_image_and_mask(height, width, derive_seed(seed, "context", idx))
    features_target = rng.standard_normal((n_samples, feature_dim)).astype(np.float32)
    labels = rng.integers(0, 3, size=(n_samples,), dtype=np.int64)
    with h5py.File(out_path, "x") as handle:
        handle.create_dataset("x_target", data=x_target, dtype=np.uint8)
        handle.create_dataset("x_context", data=x_context, dtype=np.uint8)
        handle.create_dataset("features_target", data=features_target, dtype=np.float32)
        handle.create_dataset("labels", data=labels, dtype=np.int64)
    return out_path


def _write_dataset_hdf5_fixtures(root: Path) -> tuple[str, str]:
    n_samples, h, w = 3, 16, 16
    imgs = np.empty((n_samples, h, w, 3), dtype=np.uint8)
    masks = np.empty((n_samples, h, w), dtype=np.uint8)
    ctx_imgs = np.empty((n_samples, h, w, 3), dtype=np.uint8)
    ctx_masks = np.empty((n_samples, h, w, 1), dtype=np.uint8)
    for i in range(n_samples):
        imgs[i], masks[i] = make_image_and_mask(h, w, seed=200 + i)
        ctx_imgs[i], cm = make_image_and_mask(h, w, seed=300 + i)
        ctx_masks[i] = cm[..., None]

    with h5py.File(root / "single.h5", "x") as f:
        f.create_dataset("images", data=imgs, dtype=np.uint8)
        f.create_dataset("masks", data=masks, dtype=np.uint8)
        f.create_dataset("labels", data=np.array([0, 1, 0], dtype=np.int64), dtype=np.int64)
        f.create_dataset("single_label", data=np.array([2], dtype=np.int64), dtype=np.int64)

    with h5py.File(root / "multires.h5", "x") as f:
        f.create_dataset("x_target", data=imgs, dtype=np.uint8)
        f.create_dataset("x_context", data=ctx_imgs, dtype=np.uint8)
        f.create_dataset("y_target", data=masks, dtype=np.uint8)
        f.create_dataset("y_context", data=ctx_masks, dtype=np.uint8)
        f.create_dataset("labels", data=np.array([0, 1, 2], dtype=np.int64), dtype=np.int64)

    return "single.h5", "multires.h5"


def _close_dataset_hdf5(ds: Any) -> None:
    if ds is not None and getattr(ds, "h5_dataset", None) is not None:
        ds.h5_dataset.close()


def _project_dataset_hdf5_state(ds: Any) -> dict[str, Any]:
    return {
        "class": qualname(ds),
        "len": len(ds),
        "multiresolution": ds.multiresolution,
        "base_key": ds.base_key,
        "image_only": ds.image_only,
        "segmentation": ds.segmentation,
        "channels_last": ds.channels_last,
        "image_shape": ds.image_shape,
        "labels_shape": getattr(ds, "labels_shape", None),
        "merge_labels": ds.merge_labels,
        "h5_path": ds.h5_path,
    }


def c_h5_03() -> dict[str, Any]:
    """C-H5-03: Single_H5_Image_Dataset lifecycle, transforms, and failure paths.

    Ported: channels_last is not passed, because the option is gone.
    """
    from wsi_data.datasets.h5_datasets import Single_H5_Image_Dataset

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="b5_h5_03_") as tmpdir:
        root = Path(tmpdir)
        h5_path = _write_synthetic_h5(
            root / "tiles.h5", n_samples=3, height=16, width=16, feature_dim=6, seed=0
        )

        def _default_lifecycle() -> dict[str, Any]:
            ds = Single_H5_Image_Dataset(h5_file=str(h5_path))
            try:
                before_open = ds.h5_dataset is None
                item0 = ds[0]
                item1 = ds.get_item(1)
                after_access = {"is_not_none": ds.h5_dataset is not None, "is_open": bool(ds.h5_dataset)}
                return {
                    "len": len(ds),
                    "image_keys": list(ds.image_keys),
                    "data_cols": list(ds.data_cols),
                    "image_shape": ds.image_shape,
                    "channels_last": getattr(ds, "channels_last", None),  # Ported: the attribute was removed
                    "handle_none_before": before_open,
                    "handle_after_access": after_access,
                    "item0": item0,
                    "item1": item1,
                }
            finally:
                ds.close()

        def _open_close_reopen() -> dict[str, Any]:
            ds = Single_H5_Image_Dataset(h5_file=str(h5_path))
            try:
                ds.open_hdf5()
                after_open = {"is_not_none": ds.h5_dataset is not None, "is_open": bool(ds.h5_dataset)}
                first_read = ds[0]
                ds.close()
                after_close = {"is_not_none": ds.h5_dataset is not None, "is_open": bool(ds.h5_dataset)}
                read_after_close = observe(ds.__getitem__, 0)
                ds.open_hdf5()
                after_reopen = {"is_not_none": ds.h5_dataset is not None, "is_open": bool(ds.h5_dataset)}
                read_after_reopen = ds[0]
                return {
                    "after_open": after_open,
                    "first_read": first_read,
                    "after_close": after_close,
                    "read_after_close": read_after_close,
                    "after_reopen": after_reopen,
                    "read_after_reopen": read_after_reopen,
                }
            finally:
                ds.close()

        def _with_transform() -> dict[str, Any]:
            tf = A.Compose(
                [A.HorizontalFlip(p=1.0)],
                additional_targets={"x_target": "image", "x_context": "image"},
            )
            ds = Single_H5_Image_Dataset(
                h5_file=str(h5_path),
                data_cols=["x_target", "x_context", "labels"],
                transform=tf,
            )
            try:
                return {
                    "len": len(ds),
                    "image_keys": list(ds.image_keys),
                    "data_cols": list(ds.data_cols),
                    "item0": ds[0],
                    "item2": ds.get_item(2),
                }
            finally:
                ds.close()

        def _close_unopened() -> dict[str, Any]:
            ds = Single_H5_Image_Dataset(h5_file=str(h5_path))
            ret = ds.close()
            return {"close_return": ret, "handle_is_none": ds.h5_dataset is None}

        def _oob_access() -> Any:
            ds = Single_H5_Image_Dataset(h5_file=str(h5_path))
            try:
                return ds[99]
            finally:
                ds.close()

        out["default_lifecycle"] = observe(_default_lifecycle)
        out["open_close_reopen"] = observe(_open_close_reopen)
        out["with_transform"] = observe(_with_transform)
        out["close_unopened"] = observe(_close_unopened)
        out["err_missing_path"] = observe(
            lambda: Single_H5_Image_Dataset(h5_file=str(root / "missing.h5"))
        )
        out["err_bad_data_col"] = observe(
            lambda: Single_H5_Image_Dataset(h5_file=str(h5_path), data_cols=["no_such_key"])
        )
        out["err_no_matching_regex"] = observe(
            lambda: Single_H5_Image_Dataset(h5_file=str(h5_path), image_regex="^z_")
        )
        out["err_oob_index"] = observe(_oob_access)
    return out


def c_h5_04() -> dict[str, Any]:
    """C-H5-04: DatasetHDF5 single-res, multi-res, transforms, and failure paths."""
    from wsi_data.datasets.h5_datasets import DatasetHDF5

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="b5_h5_04_") as tmpdir:
        root = Path(tmpdir)
        single_name, multires_name = _write_dataset_hdf5_fixtures(root)
        main_tf = A.Compose([A.HorizontalFlip(p=1.0)])
        mask_tf = A.Compose([A.VerticalFlip(p=1.0)])
        mr_tf = A.Compose(
            [A.HorizontalFlip(p=1.0)],
            additional_targets={"context": "image", "context_mask": "mask"},
        )

        def _run_single_cls() -> dict[str, Any]:
            ds = DatasetHDF5(
                str(root), single_name, {"images": "images", "labels": "labels"},
                transform=None, segmentation=False,
            )
            try:
                ds.open_hdf5()
                return {
                    "state": _project_dataset_hdf5_state(ds),
                    "item0": ds[0],
                    "item1_get_item": ds.get_item(1),
                    # Ported: the frozen body also drew a figure here (label_dist_fig); S09a removed that option.
                    "label_dist": ds.get_label_distribution(),
                }
            finally:
                _close_dataset_hdf5(ds)

        def _run_single_cls_fallback() -> dict[str, Any]:
            ds = DatasetHDF5(
                str(root), single_name, {"images": "images", "labels": "single_label"},
                transform=None, segmentation=False,
            )
            try:
                return {"item0": ds[0], "item1_fallback": ds[1]}
            finally:
                _close_dataset_hdf5(ds)

        def _run_single_seg_and_transforms() -> dict[str, Any]:
            img0, mask0 = make_image_and_mask(16, 16, seed=401)
            mask0_3d = mask0[..., None]
            cols = {"images": "images", "labels": {"images": "masks"}}
            ds_both = DatasetHDF5(str(root), single_name, cols, transform=main_tf, mask_transform=mask_tf, segmentation=True)
            ds_mask_only = DatasetHDF5(str(root), single_name, cols, transform=None, mask_transform=mask_tf, segmentation=True)
            ds_none = DatasetHDF5(str(root), single_name, cols, transform=None, mask_transform=None, segmentation=True)
            try:
                return {
                    "state": _project_dataset_hdf5_state(ds_both),
                    "tf_both": observe(ds_both.transform_image_and_mask, img0.copy(), mask0_3d.copy()),
                    "tf_main_no_mask": observe(ds_both.transform_image_and_mask, img0.copy(), None),
                    "tf_mask_only": observe(ds_mask_only.transform_image_and_mask, img0.copy(), mask0_3d.copy()),
                    "tf_none": observe(ds_none.transform_image_and_mask, img0.copy(), mask0_3d.copy()),
                    "getitem_single_seg": observe(ds_both.__getitem__, 0),
                    "label_dist_seg": observe(ds_both.get_label_distribution),
                }
            finally:
                _close_dataset_hdf5(ds_both)
                _close_dataset_hdf5(ds_mask_only)
                _close_dataset_hdf5(ds_none)

        def _run_multires_seg() -> dict[str, Any]:
            cols = {
                "target": "x_target",
                "context": "x_context",
                "labels": {"target": "y_target", "context": "y_context"},
            }
            ds_plain = DatasetHDF5(
                str(root), multires_name, cols, transform=None, segmentation=True, merge_labels={1: 2}
            )
            ds_tf = DatasetHDF5(
                str(root), multires_name, cols, transform=mr_tf, mask_transform=mask_tf,
                channels_last=True, segmentation=True,
            )
            ds_mask_only = DatasetHDF5(
                str(root), multires_name, cols, transform=None, mask_transform=mask_tf, segmentation=True
            )
            try:
                t_img, t_mask = make_image_and_mask(16, 16, seed=410)
                c_img, c_mask = make_image_and_mask(16, 16, seed=411)
                img_dict = {"target": t_img.copy(), "context": c_img.copy()}
                mask_dict = {"target": t_mask[..., None].copy(), "context": c_mask[..., None].copy()}
                return {
                    "state_plain": _project_dataset_hdf5_state(ds_plain),
                    "plain_item0": ds_plain[0],
                    "plain_item1_get_item": ds_plain.get_item(1),
                    "tf_item0_channels_last": ds_tf[0],
                    "mask_only_item0": ds_mask_only[0],
                    "direct_tf_multires": observe(ds_tf.transform_image_and_mask, img_dict, mask_dict),
                }
            finally:
                _close_dataset_hdf5(ds_plain)
                _close_dataset_hdf5(ds_tf)
                _close_dataset_hdf5(ds_mask_only)

        def _run_image_only() -> dict[str, Any]:
            ds = DatasetHDF5(
                str(root), single_name, {"images": "images", "labels": None},
                transform=None, image_only=True, segmentation=False,
            )
            try:
                return {
                    "state": _project_dataset_hdf5_state(ds),
                    "item0": ds[0],
                    "label_dist": ds.get_label_distribution(),
                }
            finally:
                _close_dataset_hdf5(ds)

        def _run_channels_last_image_only_err() -> Any:
            ds = DatasetHDF5(
                str(root), single_name, {"images": "images"},
                transform=None, channels_last=True, image_only=True, segmentation=False,
            )
            try:
                return ds[0]
            finally:
                _close_dataset_hdf5(ds)

        out["single_res_cls"] = observe(_run_single_cls)
        out["single_res_cls_fallback"] = observe(_run_single_cls_fallback)
        out["single_res_seg_and_transforms"] = observe(_run_single_seg_and_transforms)
        out["multires_seg"] = observe(_run_multires_seg)
        out["image_only"] = observe(_run_image_only)
        out["err_missing_dir"] = observe(
            lambda: DatasetHDF5(str(root / "missing"), single_name, {"images": "images", "labels": "labels"}, None)
        )
        out["err_missing_file"] = observe(
            lambda: DatasetHDF5(str(root), "missing.h5", {"images": "images", "labels": "labels"}, None)
        )
        out["err_missing_base_key"] = observe(
            lambda: DatasetHDF5(str(root), single_name, {"wrong": "images", "labels": "labels"}, None, segmentation=False)
        )
        out["err_missing_labels_key"] = observe(
            lambda: DatasetHDF5(str(root), single_name, {"images": "images"}, None, segmentation=False, image_only=False)
        )
        out["err_bad_h5_key"] = observe(
            lambda: DatasetHDF5(str(root), single_name, {"images": "missing_ds", "labels": "labels"}, None, segmentation=False)
        )
        out["err_channels_last_image_only"] = observe(_run_channels_last_image_only_err)
    return out


def c_h5_05() -> dict[str, Any]:
    """C-H5-05: ImageOnlyDatasetHDF5, SegmentationDatasetHDF5, ClassificationDatasetHDF5."""
    from wsi_data.datasets.h5_datasets import (
        ClassificationDatasetHDF5,
        ImageOnlyDatasetHDF5,
        SegmentationDatasetHDF5,
    )

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="b5_h5_05_") as tmpdir:
        root = Path(tmpdir)
        single_name, multires_name = _write_dataset_hdf5_fixtures(root)
        main_tf = A.Compose([A.HorizontalFlip(p=1.0)])
        mask_tf = A.Compose([A.VerticalFlip(p=1.0)])
        mr_img_tf = A.Compose([A.HorizontalFlip(p=1.0)], additional_targets={"context": "image"})
        mr_seg_tf = A.Compose(
            [A.HorizontalFlip(p=1.0)],
            additional_targets={"context": "image", "context_mask": "mask"},
        )

        def _image_only_single() -> dict[str, Any]:
            ds = ImageOnlyDatasetHDF5(str(root), single_name, {"images": "images"}, transform=None, channels_last=False)
            try:
                return {
                    "state": _project_dataset_hdf5_state(ds),
                    "item0": ds[0],
                    "label_dist": observe(ds.get_label_distribution),
                }
            finally:
                _close_dataset_hdf5(ds)

        def _image_only_multires() -> dict[str, Any]:
            ds = ImageOnlyDatasetHDF5(
                str(root), multires_name, {"target": "x_target", "context": "x_context"},
                transform=mr_img_tf, channels_last=False,
            )
            try:
                return {"state": _project_dataset_hdf5_state(ds), "item0": ds[0]}
            finally:
                _close_dataset_hdf5(ds)

        def _seg_multires() -> dict[str, Any]:
            ds = SegmentationDatasetHDF5(
                str(root),
                multires_name,
                {"target": "x_target", "context": "x_context", "labels": {"target": "y_target", "context": "y_context"}},
                transform=mr_seg_tf,
                mask_transform=mask_tf,
                channels_last=True,
                merge_labels={1: 3},
            )
            try:
                return {
                    "state": _project_dataset_hdf5_state(ds),
                    "item0": ds[0],
                    "label_dist": observe(ds.get_label_distribution),
                }
            finally:
                _close_dataset_hdf5(ds)

        def _seg_single() -> dict[str, Any]:
            ds = SegmentationDatasetHDF5(
                str(root), single_name, {"images": "images", "labels": {"images": "masks"}}, transform=None
            )
            try:
                return {
                    "state": _project_dataset_hdf5_state(ds),
                    "item0": observe(ds.__getitem__, 0),
                }
            finally:
                _close_dataset_hdf5(ds)

        def _cls_single() -> dict[str, Any]:
            ds = ClassificationDatasetHDF5(
                str(root), single_name, {"images": "images", "labels": "labels"},
                transform=main_tf, channels_last=False,
            )
            try:
                return {
                    "state": _project_dataset_hdf5_state(ds),
                    "item0": ds[0],
                    "label_dist": ds.get_label_distribution(),
                }
            finally:
                _close_dataset_hdf5(ds)

        def _cls_channels_last_err() -> Any:
            ds = ClassificationDatasetHDF5(
                str(root), single_name, {"images": "images", "labels": "labels"},
                transform=None, channels_last=True,
            )
            try:
                return ds[0]
            finally:
                _close_dataset_hdf5(ds)

        out["image_only_single"] = observe(_image_only_single)
        out["image_only_multires"] = observe(_image_only_multires)
        out["segmentation_multires"] = observe(_seg_multires)
        out["segmentation_single"] = observe(_seg_single)
        out["classification_single"] = observe(_cls_single)
        out["err_image_only_missing_base_key"] = observe(
            lambda: ImageOnlyDatasetHDF5(str(root), single_name, {"wrong": "images"}, transform=None)
        )
        out["err_segmentation_mismatched_labels"] = observe(
            lambda: SegmentationDatasetHDF5(str(root), single_name, {"images": "images", "labels": "labels"}, transform=None)
        )
        out["err_classification_missing_labels"] = observe(
            lambda: ClassificationDatasetHDF5(str(root), single_name, {"images": "images"}, transform=None)
        )
        out["err_classification_missing_file"] = observe(
            lambda: ClassificationDatasetHDF5(str(root), "missing.h5", {"images": "images", "labels": "labels"}, transform=None)
        )
        out["err_classification_channels_last"] = observe(_cls_channels_last_err)
    return out


def _write_feature_slide(
    path: Path,
    *,
    n_patches: int,
    feat_dim: int,
    label: int,
    group: int,
    survtime: float,
    event: int,
    with_coords: bool,
    seed: int,
) -> Path:
    rng = np.random.default_rng(seed)
    with h5py.File(path, "x") as handle:
        handle.create_dataset(
            "features_target",
            data=rng.standard_normal((n_patches, feat_dim)).astype(np.float32),
            dtype=np.float32,
        )
        handle.create_dataset(
            "features_context",
            data=rng.standard_normal((n_patches, feat_dim)).astype(np.float32),
            dtype=np.float32,
        )
        handle.create_dataset("labels", data=np.array([label], dtype=np.int64), dtype=np.int64)
        handle.create_dataset("labels_group", data=np.array([group], dtype=np.int64), dtype=np.int64)
        handle.create_dataset("survtime", data=np.array([survtime], dtype=np.float64), dtype=np.float64)
        handle.create_dataset("event", data=np.array([event], dtype=np.uint8), dtype=np.uint8)
        if with_coords:
            xs = np.arange(n_patches, dtype=np.int32).reshape(-1, 1) * 16
            ys = (np.arange(n_patches, dtype=np.int32).reshape(-1, 1) + 1) * 32
            handle.create_dataset("coords_x", data=xs, dtype=np.int32)
            handle.create_dataset("coords_y", data=ys, dtype=np.int32)
    return path


def _project_feature_ds_state(ds: Any) -> dict[str, Any]:
    return {
        "class": qualname(ds),
        "len": len(ds),
        "shape": ds.shape,
        "n_groups": ds.n_groups,
        "multiresolution": ds.multiresolution,
        "features_shape": ds.features_shape,
        "labels_shape": ds.labels_shape,
        "base_label": ds.base_label,
        "load_ram": getattr(ds, "load_ram", None),  # Ported: the attribute was removed
        "slides": list(ds.slides),
    }


def c_h5_01() -> dict[str, Any]:
    """C-H5-01: FeatureDatasetHDF5 core dataset APIs and failure paths.

    Ported: load_ram is not passed, and the subcase read_hdf5_load_ram_false is left out, because the option is gone.
    """
    from wsi_data.datasets.h5_datasets import FeatureDatasetHDF5

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="b5_h5_01_") as tmpdir:
        root = Path(tmpdir)
        slides_dir = root / "slides"
        empty_dir = root / "empty"
        slides_dir.mkdir()
        empty_dir.mkdir()

        _write_feature_slide(
            slides_dir / "slide_0.h5",
            n_patches=4, feat_dim=6, label=1, group=0, survtime=12.5, event=1, with_coords=True, seed=101,
        )
        _write_feature_slide(
            slides_dir / "slide_1.h5",
            n_patches=3, feat_dim=6, label=2, group=1, survtime=24.0, event=0, with_coords=False, seed=102,
        )
        _write_feature_slide(
            slides_dir / "slide_2.h5",
            n_patches=5, feat_dim=6, label=1, group=0, survtime=36.5, event=1, with_coords=True, seed=103,
        )

        std_cols = {"features_target": "features_target", "labels": "labels", "labels_group": "labels_group"}
        surv_cols = {
            "features_target": "features_target",
            "features_context": "features_context",
            "labels": "labels",
            "labels_group": "labels_group",
            "survtime": "survtime",
            "event": "event",
        }

        ds_std = FeatureDatasetHDF5(str(slides_dir), dict(std_cols), base_label=1)
        ds_surv = FeatureDatasetHDF5(str(slides_dir), dict(surv_cols), base_label=0)
        ds_nolab = FeatureDatasetHDF5(str(slides_dir), {"features_target": "features_target"})

        out["init_standard"] = observe(lambda: _project_feature_ds_state(ds_std))
        out["init_multires_survival"] = observe(lambda: _project_feature_ds_state(ds_surv))
        out["init_no_labels"] = observe(lambda: {
            "state": _project_feature_ds_state(ds_nolab),
            "item0": ds_nolab[0],
        })

        def _init_empty() -> dict[str, Any]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ds_empty = FeatureDatasetHDF5(str(empty_dir), {"features_target": "features_target"})
            return {
                "state": _project_feature_ds_state(ds_empty),
                "warnings": [
                    {"category": qualname(w.category), "message": normalize_temp_paths(str(w.message))}
                    for w in caught
                ],
            }

        out["init_empty_dir"] = observe(_init_empty)
        out["getitem_standard_all"] = [observe(ds_std.__getitem__, i) for i in range(len(ds_std))]
        out["get_item_standard_0"] = observe(ds_std.get_item, 0)
        out["getitem_survival_all"] = [observe(ds_surv.__getitem__, i) for i in range(len(ds_surv))]
        out["get_item_on_slide_name_str"] = observe(ds_std.get_item_on_slide_name, "slide_0.h5")
        out["get_item_on_slide_name_path"] = observe(ds_std.get_item_on_slide_name, Path("slide_1.h5"))
        out["get_item_on_slide_name_explicit_dir"] = observe(
            ds_std.get_item_on_slide_name, "slide_2.h5", str(slides_dir)
        )
        out["read_hdf5_load_ram_true"] = observe(
            ds_std.read_hdf5, str(slides_dir / "slide_0.h5")
        )

        out["get_labels_default"] = observe(ds_std.get_labels)
        out["get_labels_group"] = observe(ds_std.get_labels, "labels_group")
        out["get_label_distribution_str"] = observe(ds_std.get_label_distribution, "labels")

        def _dist_list() -> dict[str, Any]:
            dist, labels = ds_std.get_label_distribution(["labels", "labels_group"])
            return {
                "type": qualname(dist),
                "index_names": list(dist.index.names),
                "index": [[snap(x) for x in k] for k in dist.index.tolist()],
                "values": dist.to_numpy(),
                "labels": labels,
            }

        def _dist_fig() -> Any:
            # Ported: figures were removed, so the call fails before a figure is described.
            return ds_std.get_label_distribution("labels", replace_names={1: "A", 2: "B"}, as_figure=True)

        out["get_label_distribution_list"] = observe(_dist_list)
        out["get_label_distribution_figure"] = observe(_dist_fig)

        out["err_none_data_cols"] = observe(
            lambda: FeatureDatasetHDF5(str(slides_dir), None)
        )
        out["err_missing_features_target"] = observe(
            lambda: FeatureDatasetHDF5(str(slides_dir), {"labels": "labels"})
        )
        out["err_missing_dir"] = observe(
            lambda: FeatureDatasetHDF5(str(root / "missing_dir"), {"features_target": "features_target"})
        )
        out["err_missing_slide_name"] = observe(ds_std.get_item_on_slide_name, "missing.h5")
        out["err_read_hdf5_missing_file"] = observe(
            ds_std.read_hdf5, str(slides_dir / "missing.h5")
        )
        out["err_oob_index"] = observe(ds_std.__getitem__, 99)
        out["err_get_labels_missing_key"] = observe(ds_std.get_labels, "missing_key")
    return out


def c_h5_02() -> dict[str, Any]:
    """C-H5-02: FeatureDatasetHDF5.collate, collate_fair, and surv_collate."""
    from wsi_data.datasets.h5_datasets import FeatureDatasetHDF5

    def _make_batch(include_group: bool = True, include_surv: bool = False) -> list[dict[str, Any]]:
        rng = np.random.default_rng(202)
        items: list[dict[str, Any]] = []
        for idx, n_patches in enumerate((4, 2)):
            feats: dict[str, Any] = {
                "features": torch.from_numpy(rng.standard_normal((n_patches, 6)).astype(np.float32))
            }
            if include_surv:
                feats["features_context"] = torch.from_numpy(
                    rng.standard_normal((n_patches, 6)).astype(np.float32)
                )
            item: dict[str, Any] = {
                "features": feats,
                "labels": torch.tensor([idx + 1], dtype=torch.int64),
                "slide_name": f"slide_{idx}.h5",
                "coords": torch.arange(n_patches * 2, dtype=torch.float32).reshape(n_patches, 2),
                "index": idx,
            }
            if include_group:
                item["labels_group"] = torch.tensor([idx % 2], dtype=torch.int64)
            if include_surv:
                item["survtime"] = torch.tensor([10.5 * (idx + 1)], dtype=torch.float64)
                item["event"] = torch.tensor([idx % 2], dtype=torch.uint8)
            items.append(item)
        return items

    return {
        "collate_varlen": observe(FeatureDatasetHDF5.collate, _make_batch(include_group=True)),
        "collate_single": observe(FeatureDatasetHDF5.collate, _make_batch(include_group=True)[:1]),
        "collate_fair_varlen": observe(FeatureDatasetHDF5.collate_fair, _make_batch(include_group=True)),
        "surv_collate_varlen": observe(
            FeatureDatasetHDF5.surv_collate, _make_batch(include_group=True, include_surv=True)
        ),
        "err_collate_empty": observe(FeatureDatasetHDF5.collate, []),
        "err_collate_fair_empty": observe(FeatureDatasetHDF5.collate_fair, []),
        "err_surv_collate_empty": observe(FeatureDatasetHDF5.surv_collate, []),
        "err_collate_missing_key": observe(
            FeatureDatasetHDF5.collate, [{"features": {"features": torch.zeros((2, 3))}}]
        ),
        "err_collate_fair_missing_group": observe(
            FeatureDatasetHDF5.collate_fair, _make_batch(include_group=False)
        ),
        "err_surv_collate_missing_surv": observe(
            FeatureDatasetHDF5.surv_collate, _make_batch(include_group=True, include_surv=False)
        ),
        "err_collate_malformed_item": observe(FeatureDatasetHDF5.collate, [123]),
    }

"""The C-H5-04 and C-H5-05 case bodies, ported from the frozen B5 capture script.

The HDF5 files are synthetic; the dataset code under test is real. The bodies follow the
frozen ones so that the results stay comparable. Differences are marked "Ported:".
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import albumentations as A
import h5py
import numpy as np

from parity.cases_tiles import observe
from parity.cases_wsd import make_image_and_mask, qualname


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

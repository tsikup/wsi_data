"""Snapshot helpers and the C-WSD-01, C-WSD-02, C-WSD-03, C-WSD-05 and C-WSD-07 case bodies, ported from the frozen B5 capture scripts.

Only slide input and output is replaced with synthetic data; the package code under test
is real. The bodies follow the frozen ones so that the results stay comparable.
Differences from the frozen bodies are marked "Ported:". The snapshot helpers leave out the
frozen branches that the ported cases never reach; add them back when porting more cases.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image
from shapely import geometry

_NUMERIC_KINDS = frozenset({"b", "i", "u", "f"})
_TMP_ROOTS = sorted(
    {str(Path(p)).rstrip("/") for p in (tempfile.gettempdir(), "/tmp", "/private/tmp")}
    | {str(Path(p).resolve()).rstrip("/") for p in (tempfile.gettempdir(), "/tmp")},
    key=len,
    reverse=True,
)
_TMP_RE = re.compile("(?:" + "|".join(re.escape(r) for r in _TMP_ROOTS) + r")/b5_[^/\s:'\"\],)}<>]+")
_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_MOCK_ID_RE = re.compile(r"id='\d+'")


def qualname(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def normalize_temp_paths(text: str) -> str:
    return _TMP_RE.sub("<TMP>", text)


def snap(value: Any) -> Any:
    """Return an independent, B3-encodable typed copy of supported values."""
    if value is None:
        return None
    t = type(value)
    if t in (bool, int, float):
        return value
    if t is str:
        return normalize_temp_paths(value)
    if t is np.ndarray:
        if value.dtype.kind in _NUMERIC_KINDS:
            return np.array(value, copy=True)
        vals = [snap(x) for x in value.tolist()] if value.ndim > 0 else snap(value.item())
        return {"__type__": "numpy.ndarray", "dtype": str(value.dtype), "shape": list(value.shape), "values": vals}
    if isinstance(value, np.generic):
        arr0 = np.array(value, copy=True)
        val = arr0 if arr0.dtype.kind in _NUMERIC_KINDS else snap(value.item())
        return {"__type__": f"numpy.{t.__name__}", "dtype": str(arr0.dtype), "value": val}
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy().copy()
        return {
            "__type__": "torch.Tensor", "dtype": str(value.dtype), "shape": list(value.shape),
            "device": value.device.type, "requires_grad": bool(value.requires_grad), "data": snap(arr),
        }
    if isinstance(value, Image.Image):
        return {"__type__": "PIL.Image.Image", "mode": value.mode, "size": list(value.size), "data": np.array(value, copy=True)}
    if isinstance(value, os.PathLike):
        return {"__type__": qualname(value), "path": normalize_temp_paths(os.fsdecode(value))}
    if t is list:
        return [snap(item) for item in value]
    if t is tuple:
        return tuple(snap(item) for item in value)
    if t is dict:
        if all(type(k) is str for k in value):
            return {k: snap(v) for k, v in value.items()}
        return {"__type__": "dict", "items": [[snap(k), snap(v)] for k, v in value.items()]}
    raise TypeError(f"Unsupported value for snap: {qualname(value)}")


def derive_seed(*parts: object) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def make_image_and_mask(height: int = 32, width: int = 32, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic, spatially and channel-asymmetric RGB image and mask."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    rng = np.random.default_rng(int(seed))
    y = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
    r = np.clip(40.0 + 140.0 * x + 30.0 * y, 0.0, 200.0).astype(np.uint8)
    g = np.clip(30.0 + 50.0 * x + 130.0 * y, 0.0, 200.0).astype(np.uint8)
    b = np.clip(20.0 + 90.0 * (1.0 - x) + 80.0 * y, 0.0, 200.0).astype(np.uint8)
    noise = rng.integers(0, 48, size=(height, width, 3), dtype=np.uint8)
    img = (np.stack((r, g, b), axis=-1) + noise).astype(np.uint8)
    mask = ((0.65 * x + 0.35 * y + rng.uniform(0.0, 0.25, size=(height, width))) > 0.6).astype(np.uint8)
    return img, mask


def _sanitize_text(text: str) -> str:
    text = _ADDR_RE.sub("<ADDR>", normalize_temp_paths(text))
    return _MOCK_ID_RE.sub("id='<ID>'", text)


def _proj_annotation(ann: Any) -> dict[str, Any]:
    label = getattr(ann, "label", None)
    label_proj = (
        {"name": getattr(label, "name", None), "value": getattr(label, "value", None)}
        if label is not None
        else None
    )
    coords = getattr(ann, "coordinates", None)
    return {
        "__type__": qualname(ann),
        "index": getattr(ann, "index", None),
        "label": label_proj,
        "bounds": [float(v) for v in ann.bounds] if hasattr(ann, "bounds") else None,
        "center": [float(v) for v in ann.center] if hasattr(ann, "center") else None,
        "coordinates": np.asarray(coords, dtype=np.float64) if coords is not None else None,
    }


def _proj_value(value: Any) -> Any:
    """Explicitly project WSD/non-primitive objects into typed B3-encodable structures."""
    if value is None or type(value) in (bool, int, float, str, np.ndarray) or isinstance(value, np.generic):
        return snap(value)
    if isinstance(value, (torch.Tensor, Image.Image)):
        return snap(value)
    if type(value) is list:
        return [_proj_value(v) for v in value]
    if type(value) is tuple:
        return tuple(_proj_value(v) for v in value)
    if type(value) is dict:
        if all(type(k) is str for k in value):
            return {k: _proj_value(v) for k, v in value.items()}
        return {
            "__type__": "dict",
            "items": [[_proj_value(k), _proj_value(v)] for k, v in value.items()],
        }

    qname = qualname(value)
    # Annotation-like objects (wholeslidedata Annotation / Polygon)
    if hasattr(value, "coordinates") and hasattr(value, "label") and hasattr(value, "index"):
        return _proj_annotation(value)
    # Labels container
    if qname.endswith(".Labels") or (hasattr(value, "names") and hasattr(value, "values") and not isinstance(value, dict)):
        names = getattr(value, "names", None)
        vals = getattr(value, "values", None)
        return {
            "__type__": qname,
            "names": list(names) if names is not None else None,
            "values": list(vals) if vals is not None else None,
        }
    # WholeSlideFile-like wrappers
    if hasattr(value, "path") and hasattr(value, "mode"):
        return {
            "__type__": qname,
            "path": _sanitize_text(str(value.path)),
            "mode": _sanitize_text(str(value.mode)),
        }
    # BatchShape
    if qname.endswith(".BatchShape") or hasattr(value, "shape") and hasattr(value, "batch_size"):
        raw_shape = getattr(value, "shape", None)
        return {
            "__type__": qname,
            "batch_size": getattr(value, "batch_size", None),
            "shape": _proj_value(raw_shape) if isinstance(raw_shape, (dict, list, tuple)) else _sanitize_text(str(raw_shape)),
        }
    # MultiResWholeSlideImage / MyWholeSlideImage
    if hasattr(value, "_spacings") and hasattr(value, "get_data"):
        return {
            "__type__": qname,
            "path": _sanitize_text(str(getattr(value, "_path", getattr(value, "path", None)))),
            "spacings": [float(s) for s in value._spacings],
        }
    return {"__type__": qname}


def _capture(fn: Callable[[], Any], project: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Execute fn() and record status, projected result, or sanitized exception."""
    try:
        res = fn()
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "exception",
            "result": None,
            "exception": {"type": qualname(exc), "message": _sanitize_text(str(exc))},
        }
    projected = project(res) if project is not None else _proj_value(res)
    return {"status": "ok", "result": snap(projected), "exception": None}


def _make_annotation(
    index: int,
    bounds: tuple[float, float, float, float],
    label_name: str = "tissue",
    label_value: int = 1,
) -> Any:
    from wholeslidedata.annotation.types import Annotation

    poly = geometry.box(*bounds)
    return Annotation.create(
        index=index,
        coordinates=list(poly.exterior.coords),
        label={"name": label_name, "value": label_value},
    )


def _make_synthetic_wsa(annotations: list[Any], labels_filter: Any = None) -> Any:
    import wsi_data.wholeslidedata.dataset as wsd_ds_mod

    Labels = wsd_ds_mod.Labels

    filtered = list(annotations)
    if labels_filter is not None:
        if hasattr(labels_filter, "names"):
            allowed = set(labels_filter.names)
        elif isinstance(labels_filter, dict):
            allowed = set(labels_filter.keys())
        elif isinstance(labels_filter, (list, tuple, set)):
            allowed = {getattr(x, "name", x) for x in labels_filter}
        else:
            allowed = None
        if allowed is not None:
            filtered = [a for a in filtered if a.label.name in allowed]

    label_map = {a.label.name: a.label.value for a in filtered}
    lbls = Labels.create(label_map) if label_map else Labels.create({})
    per_label: dict[str, list[Any]] = {}
    for ann in filtered:
        per_label.setdefault(ann.label.name, []).append(ann)

    wsa = SimpleNamespace(
        _annotations=filtered,
        annotations=filtered,
        sampling_annotations=filtered,
        labels=lbls,
        annotations_per_label=per_label,
        annotation_counts=len(filtered),
        select_annotations=lambda x, y, w, h: [
            a for a in filtered
            if not (a.bounds[2] < x or a.bounds[0] > x + w or a.bounds[3] < y or a.bounds[1] > y + h)
        ],
    )
    return wsa


class _SyntheticBackend:
    """Minimal deterministic backend placeholder for patched WholeSlideImage."""

    def __init__(self, spacings: list[float], shapes: list[tuple[int, int]], downsamplings: list[float]) -> None:
        self._spacings = list(spacings)
        self._shapes = list(shapes)
        self._downsamplings = list(downsamplings)
        self.closed = False

    def get_spacings(self) -> list[float]:
        return list(self._spacings)

    def get_shapes(self) -> list[tuple[int, int]]:
        return list(self._shapes)

    def get_downsamplings(self) -> list[float]:
        return list(self._downsamplings)

    def close(self) -> None:
        self.closed = True


@contextlib.contextmanager
def _patch_wsi_base(
    spacings: list[float] | None = None,
    shapes: list[tuple[int, int]] | None = None,
    downsamplings: list[float] | None = None,
    close_log: list[str] | None = None,
) -> Any:
    """Patch only WholeSlideImage base methods so subclasses run real logic without native slide I/O."""
    import wsi_data.wholeslidedata.wholeslideimage as wsi_mod

    WholeSlideImage = wsi_mod.WholeSlideImage

    sp_list = list(spacings or [0.25, 0.5, 1.0, 2.0])
    sh_list = list(shapes or [(256, 256), (128, 128), (64, 64), (32, 32)])
    ds_list = list(downsamplings or [1.0, 2.0, 4.0, 8.0])

    def _fake_init(self: Any, path: str | Path, backend: Any = "synthetic") -> None:
        self._path = Path(path)
        self._backend_name = backend
        self._backend = _SyntheticBackend(sp_list, sh_list, ds_list)
        self._spacings = list(sp_list)
        self._shapes = list(sh_list)
        self._downsamplings = list(ds_list)

    def _fake_get_patch(
        self: Any,
        x: int | float,
        y: int | float,
        width: int,
        height: int,
        spacing: float,
        center: bool = True,
        relative: bool = False,
    ) -> np.ndarray:
        tile_seed = derive_seed(
            "wsi_patch", self._path.stem, float(x), float(y), int(width), int(height),
            float(spacing), bool(center), bool(relative),
        )
        img, _ = make_image_and_mask(height=int(height), width=int(width), seed=tile_seed)
        return img

    def _fake_get_slide(self: Any, spacing: float) -> np.ndarray:
        slide_seed = derive_seed("wsi_slide", self._path.stem, float(spacing))
        img, _ = make_image_and_mask(height=32, width=32, seed=slide_seed)
        return img

    def _fake_get_downsampling_from_spacing(self: Any, spacing: float) -> float:
        level = self.get_level_from_spacing(spacing)
        return float(self._downsamplings[level])

    def _fake_get_downsampling_from_level(self: Any, level: int) -> float:
        return float(self._downsamplings[int(level)])

    def _fake_close(self: Any) -> None:
        if close_log is not None:
            close_log.append(self._path.name)
        if hasattr(self, "_backend") and hasattr(self._backend, "close"):
            self._backend.close()

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(WholeSlideImage, "__init__", _fake_init))
        stack.enter_context(patch.object(WholeSlideImage, "get_patch", _fake_get_patch))
        stack.enter_context(patch.object(WholeSlideImage, "get_slide", _fake_get_slide))
        stack.enter_context(patch.object(WholeSlideImage, "close", _fake_close))
        if hasattr(WholeSlideImage, "get_downsampling_from_spacing"):
            stack.enter_context(
                patch.object(WholeSlideImage, "get_downsampling_from_spacing", _fake_get_downsampling_from_spacing)
            )
        if hasattr(WholeSlideImage, "get_downsampling_from_level"):
            stack.enter_context(
                patch.object(WholeSlideImage, "get_downsampling_from_level", _fake_get_downsampling_from_level)
            )
        if hasattr(WholeSlideImage, "downsample"):
            stack.enter_context(
                patch.object(WholeSlideImage, "downsample", _fake_get_downsampling_from_spacing)
            )
        yield


def c_wsd_01() -> dict[str, Any]:
    """C-WSD-01: MultiResWholeSlideImage (13 public methods/properties) & MyWholeSlideImage.get_data."""
    from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage

    close_log: list[str] = []
    results: dict[str, Any] = {}

    with _patch_wsi_base(close_log=close_log):
        wsi = MultiResWholeSlideImage(Path("slide_mr.synthetic"), backend="synthetic")
        anns = [
            _make_annotation(0, (8, 8, 24, 24), "tissue", 1),
            _make_annotation(1, (32, 32, 40, 40), "tissue", 1),
            _make_annotation(2, (48, 48, 64, 64), "tumor", 2),
        ]
        syn_wsa = _make_synthetic_wsa(anns)
        wsi.annotation = syn_wsa

        results["properties"] = {
            "labels": _capture(lambda: wsi.labels),
            "annotation_counts": _capture(lambda: wsi.annotation_counts),
            "annotations_per_label": _capture(lambda: wsi.annotations_per_label),
            "pixels_count": _capture(lambda: wsi.pixels_count),
            "pixels_per_label": _capture(lambda: wsi.pixels_per_label),
        }

        results["spacing_methods"] = {
            "level_0_25": _capture(lambda: wsi.get_level_from_spacing(0.25)),
            "level_0_5": _capture(lambda: wsi.get_level_from_spacing(0.5)),
            "level_1_0": _capture(lambda: wsi.get_level_from_spacing(1.0)),
            "level_2_0": _capture(lambda: wsi.get_level_from_spacing(2.0)),
            "level_mid_0_4": _capture(lambda: wsi.get_level_from_spacing(0.4)),
            "level_invalid_neg": _capture(lambda: wsi.get_level_from_spacing(-1.0)),
            "level_invalid_high": _capture(lambda: wsi.get_level_from_spacing(100.0)),
            "real_spacing_0_5": _capture(lambda: wsi.get_real_spacing(0.5)),
            "real_spacing_0_4": _capture(lambda: wsi.get_real_spacing(0.4)),
            "real_spacing_invalid": _capture(lambda: wsi.get_real_spacing(-1.0)),
        }

        results["get_num_details"] = {
            "valid": _capture(lambda: wsi.get_num_details(8, 8, {"target": 0.5, "details": 0.25})),
            "invalid": _capture(lambda: wsi.get_num_details(8, 8, {"target": 0.25, "details": 0.5})),
        }

        results["thumbnail"] = _capture(lambda: wsi.get_thumbnail())

        # Ported: the frozen body also called get_tissue_mask here; S10a removed that method.
        results["create_mask_sampler"] = _capture(lambda: wsi.create_mask_sampler())

        # MultiResWholeSlideImage.get_data
        results["mr_get_data"] = {
            "scalar": _capture(lambda: wsi.get_data(32, 32, 8, 8, 0.5, center=True, relative=False, with_mask=False)),
            "scalar_no_center": _capture(lambda: wsi.get_data(32, 32, 8, 8, 0.5, center=False, relative=False, with_mask=False)),
            "scalar_relative": _capture(lambda: wsi.get_data(16, 16, 8, 8, 0.5, center=True, relative=True, with_mask=False)),
            "dict_target_context": _capture(
                lambda: wsi.get_data(32, 32, 8, 8, {"target": 0.5, "context": 2.0}, center=True, relative=False, with_mask=False)
            ),
            "dict_with_details": _capture(
                lambda: wsi.get_data(32, 32, 8, 8, {"target": 0.5, "context": 2.0, "details": 0.25}, center=True, relative=False, with_mask=False)
            ),
            "scalar_with_mask": _capture(lambda: wsi.get_data(32, 32, 8, 8, 0.5, center=True, relative=False, with_mask=True)),
            "dict_with_mask": _capture(
                lambda: wsi.get_data(32, 32, 8, 8, {"target": 0.5, "context": 2.0}, center=True, relative=False, with_mask=True)
            ),
            "oob_center": _capture(lambda: wsi.get_data(-50, -50, 8, 8, 0.5, center=True, relative=False, with_mask=False)),
            "invalid_spacing": _capture(lambda: wsi.get_data(32, 32, 8, 8, -1.0, center=True, relative=False, with_mask=False)),
            "empty_spacing_dict": _capture(lambda: wsi.get_data(32, 32, 8, 8, {}, center=True, relative=False, with_mask=False)),
        }
        wsi.close()

        # MyWholeSlideImage.get_data (scalar)
        my_wsi = MyWholeSlideImage(Path("slide_my.synthetic"), backend="synthetic")
        my_wsi.annotation = syn_wsa
        my_wsi.create_mask_sampler()
        results["my_get_data"] = {
            "scalar": _capture(lambda: my_wsi.get_data(32, 32, 8, 8, 0.5, center=True, relative=False, with_mask=False)),
            "scalar_no_center": _capture(lambda: my_wsi.get_data(32, 32, 8, 8, 0.5, center=False, relative=False, with_mask=False)),
            "scalar_with_mask": _capture(lambda: my_wsi.get_data(32, 32, 8, 8, 0.5, center=True, relative=False, with_mask=True)),
            "invalid_spacing": _capture(lambda: my_wsi.get_data(32, 32, 8, 8, -1.0, center=True, relative=False, with_mask=False)),
        }
        my_wsi.close()

    results["close_log"] = close_log
    return results


def c_wsd_02() -> dict[str, Any]:
    """C-WSD-02: MultiResWholeSlideImageFile.open and MyWholeSlideImageFile.open."""
    import wsi_data.wholeslidedata.wholeslideimage as wsi_mod
    from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile, MyWholeSlideImageFile

    WholeSlideImage = wsi_mod.WholeSlideImage
    results: dict[str, Any] = {}

    def _proj_opened(obj: Any) -> dict[str, Any]:
        return {
            "type": qualname(obj),
            "path": _sanitize_text(str(getattr(obj, "_path", getattr(obj, "path", None)))),
            "backend": _sanitize_text(str(getattr(obj, "_backend_name", None))),
            "spacings": [float(s) for s in getattr(obj, "_spacings", [])],
        }

    with tempfile.TemporaryDirectory(prefix="b5_") as tmpdir:
        root = Path(tmpdir)
        mr_path = root / "slide_mr_file.synthetic"
        my_path = root / "slide_my_file.synthetic"
        mr_missing = root / "missing_mr_file.synthetic"
        my_missing = root / "missing_my_file.synthetic"
        nonexistent = root / "nonexistent_slide.synthetic"
        for p in (mr_path, my_path, mr_missing, my_missing):
            p.write_text("", encoding="utf-8")

        with contextlib.ExitStack() as stack:
            stack.enter_context(_patch_wsi_base())
            base_init = WholeSlideImage.__init__

            def _scoped_init(self: Any, path: str | Path, backend: Any = "synthetic") -> None:
                p = Path(path)
                if not p.exists():
                    raise FileNotFoundError(f"synthetic backend ({backend}) missing path: {p}")
                base_init(self, path, backend)

            stack.enter_context(patch.object(WholeSlideImage, "__init__", _scoped_init))
            stack.enter_context(patch.dict(MultiResWholeSlideImageFile.EXTENSIONS, {".synthetic": object}))
            stack.enter_context(patch.dict(MyWholeSlideImageFile.EXTENSIONS, {".synthetic": object}))

            mr_file = MultiResWholeSlideImageFile(mode="default", path=str(mr_path), image_backend="synthetic")
            my_file = MyWholeSlideImageFile(mode="default", path=str(my_path), image_backend="synthetic")
            results["mr_open"] = _capture(lambda: mr_file.open(), project=_proj_opened)
            results["my_open"] = _capture(lambda: my_file.open(), project=_proj_opened)

            mr_missing_file = MultiResWholeSlideImageFile(
                mode="default", path=str(mr_missing), image_backend="synthetic"
            )
            my_missing_file = MyWholeSlideImageFile(
                mode="default", path=str(my_missing), image_backend="synthetic"
            )
            mr_missing.unlink()
            my_missing.unlink()

            results["missing_path_init"] = {
                "mr_init": _capture(
                    lambda: MultiResWholeSlideImageFile(
                        mode="default", path=str(nonexistent), image_backend="synthetic"
                    )
                ),
                "my_init": _capture(
                    lambda: MyWholeSlideImageFile(
                        mode="default", path=str(nonexistent), image_backend="synthetic"
                    )
                ),
            }
            results["synthetic_backend_errors"] = {
                "mr_open": _capture(lambda: mr_missing_file.open(), project=_proj_opened),
                "my_open": _capture(lambda: my_missing_file.open(), project=_proj_opened),
            }

    return results


def c_wsd_03() -> dict[str, Any]:
    """C-WSD-03: MaskedTiledAnnotationCallback (__init__, __call__)."""
    from wsi_data.wholeslidedata.callbacks import MaskedTiledAnnotationCallback

    def _fresh_anns() -> list[Any]:
        return [
            _make_annotation(7, (0, 0, 16, 16), "tissue", 1),
            _make_annotation(11, (8, 8, 24, 24), "tumor", 2),
        ]

    def _run_case(kwargs: dict[str, Any], anns: list[Any]) -> dict[str, Any]:
        before_indices = [a.index for a in anns]
        call_rec = _capture(lambda: MaskedTiledAnnotationCallback(**kwargs)(anns))
        after_indices = [a.index for a in anns]
        return {
            "before_indices": before_indices,
            "after_indices": after_indices,
            "index_mutated": before_indices != after_indices,
            "count": len(call_rec["result"]) if call_rec["status"] == "ok" and isinstance(call_rec["result"], list) else None,
            "call": call_rec,
        }

    all_labels = ["tissue", "tumor"]
    sweeps = {
        "default": {"tile_size": 8, "ratio": 1, "overlap": 0, "full_coverage": False, "only_intersection": False, "intersection_percentage": 0.0, "label_names": all_labels},
        "tile_size_4": {"tile_size": 4, "ratio": 1, "overlap": 0, "full_coverage": False, "only_intersection": False, "intersection_percentage": 0.0, "label_names": all_labels},
        "ratio_2": {"tile_size": 8, "ratio": 2, "overlap": 0, "full_coverage": False, "only_intersection": False, "intersection_percentage": 0.0, "label_names": all_labels},
        "overlap_4": {"tile_size": 8, "ratio": 1, "overlap": 4, "full_coverage": False, "only_intersection": False, "intersection_percentage": 0.0, "label_names": all_labels},
        "full_coverage": {"tile_size": 8, "ratio": 1, "overlap": 0, "full_coverage": True, "only_intersection": False, "intersection_percentage": 0.0, "label_names": all_labels},
        "only_intersection": {"tile_size": 8, "ratio": 1, "overlap": 0, "full_coverage": False, "only_intersection": True, "intersection_percentage": 0.0, "label_names": all_labels},
        "intersection_pct_0_5": {"tile_size": 10, "ratio": 1, "overlap": 0, "full_coverage": True, "only_intersection": True, "intersection_percentage": 0.5, "label_names": all_labels},
        "label_names_tissue": {"tile_size": 8, "ratio": 1, "overlap": 0, "full_coverage": False, "only_intersection": False, "intersection_percentage": 0.0, "label_names": ["tissue"]},
        "label_names_missing": {"tile_size": 8, "ratio": 1, "overlap": 0, "full_coverage": False, "only_intersection": False, "intersection_percentage": 0.0, "label_names": ["missing"]},
    }

    results: dict[str, Any] = {name: _run_case(cfg, _fresh_anns()) for name, cfg in sweeps.items()}
    results["empty_annotations"] = _run_case({"tile_size": 8, "label_names": all_labels}, [])
    results["small_non_covering"] = _run_case(
        {"tile_size": 8, "full_coverage": True, "only_intersection": True, "intersection_percentage": 0.9, "label_names": all_labels},
        [_make_annotation(3, (1, 1, 3, 3), "tissue", 1)],
    )
    from wholeslidedata.annotation.types import Annotation

    invalid_bowtie = Annotation.create(
        index=13,
        coordinates=[(0, 0), (16, 16), (16, 0), (0, 16), (0, 0)],
        label={"name": "tissue", "value": 1},
    )
    results["invalid_geometry"] = _run_case({"tile_size": 8, "label_names": all_labels}, [invalid_bowtie])
    results["invalid_tile_size"] = _capture(lambda: MaskedTiledAnnotationCallback(tile_size=0, label_names=all_labels)(_fresh_anns()))
    return results


def c_wsd_05() -> dict[str, Any]:
    """C-WSD-05: MultiResPatchSampler and MultiResSampleSampler."""
    from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile
    from wsi_data.wholeslidedata.samplers import MultiResPatchSampler, MultiResSampleSampler
    from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage

    results: dict[str, Any] = {}

    with _patch_wsi_base():
        # 1. MultiResPatchSampler with pre-opened MultiResWholeSlideImage
        close_log_opened: list[str] = []
        wsi_opened = MultiResWholeSlideImage(Path("opened.synthetic"), backend="synthetic")
        wsi_opened.close = lambda: close_log_opened.append("opened.synthetic")  # type: ignore[method-assign]

        ps = MultiResPatchSampler()
        results["patch_sampler_opened"] = {
            "sample": _capture(
                lambda: ps.sample(wsi_opened, (32, 32), (8, 8), {"target": 0.5, "context": 2.0})
            ),
            "close_calls": list(close_log_opened),
        }

        # 2. MultiResPatchSampler with unopened MultiResWholeSlideImageFile
        close_log_file: list[str] = []

        def _open_new() -> MultiResWholeSlideImage:
            inst = MultiResWholeSlideImage(Path("unopened.synthetic"), backend="synthetic")
            inst.close = lambda: close_log_file.append("unopened.synthetic")  # type: ignore[method-assign]
            return inst

        wsi_file = MagicMock(spec=MultiResWholeSlideImageFile)
        wsi_file.open.side_effect = _open_new
        results["patch_sampler_file"] = {
            "sample": _capture(
                lambda: ps.sample(wsi_file, (32, 32), (8, 8), {"target": 0.5, "context": 2.0})
            ),
            "open_called": wsi_file.open.call_count,
            "close_calls": list(close_log_file),
        }

        # 3. MultiResPatchSampler errors
        results["patch_sampler_errors"] = {
            "bad_image": _capture(lambda: ps.sample("not_an_image", (32, 32), (8, 8), {"target": 0.5})),
            "bad_spacing": _capture(lambda: ps.sample(wsi_opened, (32, 32), (8, 8), {"target": -1.0})),
        }

        # 4. MultiResSampleSampler with synthetic patch_label_sampler and sample_callbacks
        class _SyntheticPatchLabelSampler:
            def sample(self, wsa: Any, point: Any, size: Any, ratio: Any) -> np.ndarray:
                w, h = int(size[0]), int(size[1])
                seed = derive_seed("lbl_patch", float(point[0]), float(point[1]), w, h, float(ratio))
                _, mask = make_image_and_mask(height=h, width=w, seed=seed)
                return mask

        cb_log: list[str] = []

        class _RecordingCallback:
            def __call__(self, x_patch: Any, y_patch: Any) -> tuple[Any, Any]:
                cb_log.append("call")
                return x_patch, y_patch

            def reset(self) -> None:
                cb_log.append("reset")

        batch_shape = {("target", 0.5): [(8, 8, 3)], ("context", 2.0): [(8, 8, 3)]}
        syn_wsa = _make_synthetic_wsa([_make_annotation(0, (8, 8, 48, 48), "tissue", 1)])
        ss = MultiResSampleSampler(
            patch_sampler=MultiResPatchSampler(),
            patch_label_sampler=_SyntheticPatchLabelSampler(),
            batch_shape=batch_shape,
            sample_callbacks=[_RecordingCallback()],
        )
        results["sample_sampler"] = {
            "with_callback": _capture(lambda: ss.sample(wsi_opened, syn_wsa, (32, 32))),
            "callback_log": list(cb_log),
            "without_callback": _capture(
                lambda: MultiResSampleSampler(
                    patch_sampler=MultiResPatchSampler(),
                    patch_label_sampler=_SyntheticPatchLabelSampler(),
                    batch_shape=batch_shape,
                    sample_callbacks=None,
                ).sample(wsi_opened, syn_wsa, (32, 32))
            ),
            "bad_spacing_shape": _capture(
                lambda: MultiResSampleSampler(
                    patch_sampler=MultiResPatchSampler(),
                    patch_label_sampler=_SyntheticPatchLabelSampler(),
                    batch_shape={("target", -1.0): [(8, 8, 3)]},
                    sample_callbacks=None,
                ).sample(wsi_opened, syn_wsa, (32, 32))
            ),
        }

    return results


def c_wsd_07() -> dict[str, Any]:
    """C-WSD-07: factory_sources_from_paths, whole_slide_files_from_folder_factory, get_files, create_batch_sampler."""
    from wsi_data.wholeslidedata import utils as wsd_utils
    from wsi_data.wholeslidedata.files import MultiResWholeSlideImageFile, MyWholeSlideImageFile
    from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage

    WholeSlideAnnotationFile = wsd_utils.WholeSlideAnnotationFile

    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="b5_") as tmpdir:
        root = Path(tmpdir)
        slides_dir = root / "slides"
        anns_dir = root / "anns"
        empty_dir = root / "empty"
        mismatch_anns_dir = root / "mismatch_anns"
        for d in (slides_dir, anns_dir, empty_dir, mismatch_anns_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Non-TIFF empty placeholders only (.synthetic and .geojson)
        slide_a = slides_dir / "case_a.synthetic"
        slide_b = slides_dir / "case_b.synthetic"
        ann_a = anns_dir / "case_a.geojson"
        ann_b = anns_dir / "case_b.geojson"
        ann_other = mismatch_anns_dir / "other_c.geojson"
        for p in (slide_a, slide_b, ann_a, ann_b, ann_other):
            p.write_text("", encoding="utf-8")

        def _fake_wsa_open(self: Any, labels: Any = None, *args: Any, **kwargs: Any) -> Any:
            stem = Path(self.path).stem
            anns = [_make_annotation(0, (0, 0, 16, 16), "tissue", 1)] if stem == "case_a" else [
                _make_annotation(1, (0, 0, 16, 16), "tissue", 1),
                _make_annotation(2, (16, 16, 32, 32), "tumor", 2),
            ]
            return _make_synthetic_wsa(anns, labels_filter=labels)

        with contextlib.ExitStack() as stack:
            stack.enter_context(_patch_wsi_base())
            stack.enter_context(patch.dict(MultiResWholeSlideImageFile.EXTENSIONS, {".synthetic": object}))
            stack.enter_context(patch.dict(MyWholeSlideImageFile.EXTENSIONS, {".synthetic": object}))
            stack.enter_context(patch.dict(WholeSlideAnnotationFile.EXTENSIONS, {".geojson": object}))
            stack.enter_context(
                patch.object(
                    MultiResWholeSlideImageFile,
                    "open",
                    lambda self: MultiResWholeSlideImage(self.path, backend="synthetic"),
                )
            )
            stack.enter_context(patch.object(WholeSlideAnnotationFile, "open", _fake_wsa_open))

            # 1. factory_sources_from_paths
            results["factory_sources_from_paths"] = {
                "all": _capture(
                    lambda: wsd_utils.factory_sources_from_paths(
                        MultiResWholeSlideImageFile, "default", [slide_a, slide_b], [], []
                    )
                ),
                "filtered": _capture(
                    lambda: wsd_utils.factory_sources_from_paths(
                        MultiResWholeSlideImageFile, "default", [slide_a, slide_b], ["case_a"], []
                    )
                ),
                "excluded": _capture(
                    lambda: wsd_utils.factory_sources_from_paths(
                        MultiResWholeSlideImageFile, "default", [slide_a, slide_b], [], ["case_b"]
                    )
                ),
            }

            # 2. whole_slide_files_from_folder_factory
            results["folder_factory"] = {
                "mrwsi_str": _capture(lambda: wsd_utils.whole_slide_files_from_folder_factory(slides_dir, "mrwsi")),
                "mrwsi_cls": _capture(lambda: wsd_utils.whole_slide_files_from_folder_factory(slides_dir, MultiResWholeSlideImageFile)),
                "wsa_str": _capture(lambda: wsd_utils.whole_slide_files_from_folder_factory(anns_dir, "wsa")),
                "wsa_cls": _capture(lambda: wsd_utils.whole_slide_files_from_folder_factory(anns_dir, WholeSlideAnnotationFile)),
                "empty_dir": _capture(lambda: wsd_utils.whole_slide_files_from_folder_factory(empty_dir, "mrwsi")),
                "invalid_type": _capture(lambda: wsd_utils.whole_slide_files_from_folder_factory(slides_dir, "invalid")),
            }

            # 3. get_files (filter kwargs to actual signature parameters)
            gf_params = set(inspect.signature(wsd_utils.get_files).parameters)

            def _call_get_files(s_dir: Path, a_dir: Path) -> Any:
                candidates = {
                    "slides_dir": s_dir,
                    "annotations_dir": a_dir,
                    "slide_extension": ".synthetic",
                    "ann_extension": ".geojson",
                    "tile_size": 8,
                }
                kwargs = {k: v for k, v in candidates.items() if k in gf_params}
                return wsd_utils.get_files(**kwargs)

            results["get_files"] = {
                "matched": _capture(lambda: _call_get_files(slides_dir, anns_dir)),
                "empty_slides": _capture(lambda: _call_get_files(empty_dir, anns_dir)),
                "mismatched": _capture(lambda: _call_get_files(slides_dir, mismatch_anns_dir)),
            }

            # 4. create_batch_sampler
            orig_associate_files = wsd_utils.associate_files
            observed_assoc: list[Any] = [None]

            def _wrapped_associate_files(*args: Any, **kwargs: Any) -> Any:
                assoc = orig_associate_files(*args, **kwargs)
                observed_assoc[0] = assoc
                return assoc

            def _proj_associations(assoc: Any) -> dict[str, dict[str, list[Any]]] | None:
                if assoc is None:
                    return None
                return {
                    str(stem): {
                        str(ident): [_proj_value(f) for f in files]
                        for ident, files in by_ident.items()
                    }
                    for stem, by_ident in assoc.items()
                }

            def _proj_cbs(triple: Any, assoc: Any) -> dict[str, Any]:
                bs, brs, bshape = triple
                ds = getattr(bs, "_dataset", None)
                return {
                    "batch_sampler_type": qualname(bs),
                    "batch_ref_sampler_type": qualname(brs),
                    "batch_ref_sampler_len": _capture(lambda: len(brs)),
                    "batch_shape": _proj_value(bshape),
                    "dataset_type": qualname(ds) if ds is not None else None,
                    "associations": _proj_associations(assoc),
                }

            def _run_cbs(**kwargs: Any) -> dict[str, Any]:
                observed_assoc[0] = None
                return _capture(
                    lambda: wsd_utils.create_batch_sampler(**kwargs),
                    project=lambda triple: _proj_cbs(triple, observed_assoc[0]),
                )

            with patch.object(wsd_utils, "associate_files", side_effect=_wrapped_associate_files):
                results["create_batch_sampler"] = {
                    "matched": _run_cbs(
                        slides_dir=slides_dir,
                        annotations_dir=anns_dir,
                        slide_extension=".synthetic",
                        ann_extension=".geojson",
                        tile_size=8,
                    ),
                    "empty_slides": _run_cbs(
                        slides_dir=empty_dir,
                        annotations_dir=anns_dir,
                        slide_extension=".synthetic",
                        ann_extension=".geojson",
                        tile_size=8,
                    ),
                    "mismatched": _run_cbs(
                        slides_dir=slides_dir,
                        annotations_dir=mismatch_anns_dir,
                        slide_extension=".synthetic",
                        ann_extension=".geojson",
                        tile_size=8,
                    ),
                }

    return results

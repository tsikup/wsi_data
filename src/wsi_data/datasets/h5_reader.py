"""Reads and checks the labels stored in HDF5 files."""
from __future__ import annotations

from typing import Any

import h5py


_VALID_LABEL_DTYPE_KINDS = ("b", "i", "u", "f")


def _read_label(
    h5f: h5py.File,
    label_key: str,
    *,
    require_label: bool,
) -> Any:
    """Read one label from an open HDF5 file, without changing its value.

    Empty and "." parts of ``label_key`` are skipped. The label must be stored
    in this file: hard links only, no virtual dataset, no external storage.
    It must be a nonempty dataset of bool or real numbers, also as a
    fixed-size array type.

    A missing label raises ``KeyError``, or gives ``None`` if
    ``require_label`` is False. A bad path or a bad label always raises
    ``ValueError``.
    """
    if "\x00" in label_key:
        raise ValueError(f"Malformed label path (contains NUL): {label_key!r}")
    try:
        label_key.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"Malformed label path (invalid UTF-8): {label_key!r}"
        ) from exc
    parts = [part for part in label_key.split("/") if part not in ("", ".")]
    if not parts:
        raise ValueError(f"Malformed label path: {label_key!r}")

    current: h5py.Group = h5f
    last_index = len(parts) - 1
    obj: Any = None
    for index, name in enumerate(parts):
        link = current.get(name, getlink=True)
        if link is None:
            if require_label:
                raise KeyError(label_key)
            return None
        if not isinstance(link, h5py.HardLink):
            raise ValueError(
                f"Label path {label_key!r} must use local hard links only; "
                f"found {type(link).__name__} at {name!r}"
            )
        obj = current[name]
        if index < last_index:
            if not isinstance(obj, h5py.Group):
                raise ValueError(
                    f"Non-group parent {name!r} ({type(obj).__name__}) "
                    f"in label path {label_key!r}"
                )
            current = obj

    if not isinstance(obj, h5py.Dataset):
        raise ValueError(
            f"Label path {label_key!r} must resolve to an h5py.Dataset, "
            f"got {type(obj).__name__}"
        )
    if obj.is_virtual:
        raise ValueError(
            f"Label dataset {label_key!r} must not be a virtual dataset"
        )
    if obj.external:
        raise ValueError(
            f"Label dataset {label_key!r} must not use external raw storage"
        )

    base_dtype = obj.dtype
    element_shape: tuple[int, ...] = ()
    while base_dtype.subdtype is not None:
        base_dtype, subshape = base_dtype.subdtype
        element_shape += subshape

    if obj.shape is None or obj.size == 0 or 0 in element_shape:
        raise ValueError(
            f"Label dataset {label_key!r} must be nonempty "
            f"(got shape={obj.shape!r}, size={obj.size!r}, dtype={obj.dtype!r})"
        )
    if base_dtype.kind not in _VALID_LABEL_DTYPE_KINDS:
        raise ValueError(
            f"Label dataset {label_key!r} must have bool or real numeric dtype "
            f"(kind in b/i/u/f), got {obj.dtype!r}"
        )
    return obj[...]

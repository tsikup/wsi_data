from __future__ import annotations

from collections.abc import Iterable
from os import PathLike
from typing import Any

import h5py
import numpy as np


_VALID_LABEL_DTYPE_KINDS = ("b", "i", "u", "f")


def _read_label(
    h5f: h5py.File,
    label_key: str,
    *,
    require_label: bool,
) -> Any:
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


def read_tp53(
    path: str | PathLike[str],
    *,
    resolutions: Iterable[str],
    embedding_model: str,
    label_key: str,
    require_label: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a TP53-style HDF5 file eagerly into RAM in read-only mode.

    Reads ``x_<res>``, ``embeddings_<embedding_model>_<res>``, optional
    ``y_<res>`` (only if present), ``coords_x``, ``coords_y``, and ``label_key``
    datasets, plus root ``spacing_<res>`` attributes for each resolution in
    ``resolutions``.

    Label resolution (``label_key``, including nested ``/``-separated paths):
    - **Path normalization**: redundant empty and ``.`` path components are
      skipped. Paths containing NUL, invalid UTF-8, or selecting only the root
      group are rejected with ``ValueError`` before lookup.
    - **Single-file local dataset only**: each component is inspected with
      ``group.get(name, getlink=True)``; only ``h5py.HardLink`` components are
      supported. Soft/external links, virtual datasets (``is_virtual``), and
      datasets with external raw storage (nonempty ``external``) are rejected
      with ``ValueError`` before reading, without accessing referenced files.
    - **Valid labels**: a present target must be a nonempty ``h5py.Dataset``
      (``shape is not None``, ``size > 0``, and no zero-sized array element
      dimension) whose dtype—or unwrapped ``subdtype`` base for fixed-size
      array dtypes—is boolean or real numeric (``kind`` in
      ``("b", "i", "u", "f")``). Its value is returned unchanged via ``[...]``
      with no casting, value interpretation, or row constraints (``-100`` is
      returned verbatim).
    - **Missing vs. malformed**: an absent path component raises ``KeyError``
      when ``require_label=True`` and stores ``None`` under
      ``datasets[label_key]`` when ``require_label=False``. Malformed paths or
      targets always raise ``ValueError`` regardless of ``require_label``.

    Returns ``(datasets, spacings)`` using the original HDF5 keys with
    materialized values, preserving stored dtypes, shapes, and row order with
    no row validation or transformation.
    """
    datasets: dict[str, Any] = {}
    spacings: dict[str, Any] = {}

    with h5py.File(path, "r") as h5f:
        label = _read_label(
            h5f,
            label_key,
            require_label=require_label,
        )
        for res in resolutions:
            x_key = f"x_{res}"
            emb_key = f"embeddings_{embedding_model}_{res}"
            y_key = f"y_{res}"
            spacing_key = f"spacing_{res}"

            datasets[x_key] = h5f[x_key][...]
            datasets[emb_key] = h5f[emb_key][...]
            if y_key in h5f:
                datasets[y_key] = h5f[y_key][...]
            attr = h5f.attrs.get_id(spacing_key)
            try:
                if (
                    attr.shape == ()
                    and (attr_dtype := attr.dtype).kind in ("i", "u", "f", "c")
                    and not attr_dtype.isnative
                ):
                    value = np.empty((), dtype=attr_dtype)
                    attr.read(value)
                else:
                    value = None
            finally:
                attr.close()
            spacings[spacing_key] = (
                h5f.attrs[spacing_key] if value is None else value
            )

        datasets["coords_x"] = h5f["coords_x"][...]
        datasets["coords_y"] = h5f["coords_y"][...]
        datasets[label_key] = label

    return datasets, spacings


def read_labeled_tp53(
    path: str | PathLike[str],
    *,
    resolutions: Iterable[str],
    embedding_model: str,
    label_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a labeled TP53-style HDF5 file eagerly into RAM in read-only mode.

    Delegates strictly to :func:`read_tp53` with ``require_label=True``.
    """
    return read_tp53(
        path,
        resolutions=resolutions,
        embedding_model=embedding_model,
        label_key=label_key,
        require_label=True,
    )

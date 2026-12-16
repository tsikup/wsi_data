from __future__ import annotations

from collections.abc import Iterable
from os import PathLike
from typing import Any

import h5py
import numpy as np


def read_labeled_tp53(
    path: str | PathLike[str],
    *,
    resolutions: Iterable[str],
    embedding_model: str,
    label_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a labeled TP53-style HDF5 file eagerly into RAM in read-only mode.

    Reads ``x_<res>``, ``embeddings_<embedding_model>_<res>``, optional
    ``y_<res>`` (only if present), ``coords_x``, ``coords_y``, and ``label_key``
    datasets, plus root ``spacing_<res>`` attributes for each resolution in
    ``resolutions``.

    Returns ``(datasets, spacings)`` using the original HDF5 keys with
    materialized values, preserving stored dtypes, shapes, and row order with
    no row validation or transformation.
    """
    datasets: dict[str, Any] = {}
    spacings: dict[str, Any] = {}

    with h5py.File(path, "r") as h5f:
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
        datasets[label_key] = h5f[label_key][...]

    return datasets, spacings

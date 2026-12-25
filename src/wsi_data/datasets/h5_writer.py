"""Writes arrays, such as tiles, masks or features, to HDF5 files."""
from collections.abc import Mapping
from os import PathLike
from typing import Any

import h5py


def write_hdf5(
    path: str | PathLike[str],
    *,
    datasets: Mapping[str, Any],
    attrs: Mapping[str, Any] | None = None,
) -> None:
    """
    Create a new HDF5 file and write the given datasets and root attributes.

    :param path: the new file; it must not exist yet
    :param datasets: the arrays to write, by name. A name can be a path with groups, such as "labels/target".
    :param attrs: attributes to write at the root of the file, by name
    :raises FileExistsError: if the file exists
    """
    with h5py.File(path, "x") as h5f:
        for name, data in datasets.items():
            h5f.create_dataset(name, data=data)
        if attrs is not None:
            for key, value in attrs.items():
                h5f.attrs[key] = value

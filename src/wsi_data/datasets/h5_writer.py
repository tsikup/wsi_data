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
    """Create a new HDF5 file and write the given datasets and root attributes.

    Args:
        path: Destination path for the new HDF5 file (opened in exclusive mode ``"x"``).
        datasets: Mapping of dataset paths (including nested paths) to array-like values.
        attrs: Optional mapping of root-level HDF5 attribute names to values.
    """
    with h5py.File(path, "x") as h5f:
        for name, data in datasets.items():
            h5f.create_dataset(name, data=data)
        if attrs is not None:
            for key, value in attrs.items():
                h5f.attrs[key] = value

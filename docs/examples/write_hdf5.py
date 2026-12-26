import h5py
import numpy as np
from wsi_data.datasets.h5_writer import write_hdf5

write_hdf5(
    "case1.h5",
    datasets={
        "tiles": np.zeros((10, 128, 128, 3), np.uint8),
        "labels/tumor": np.zeros(10, np.int64),  # a dataset in the group "labels"
    },
    attrs={"spacing": 0.5, "slide": "case1.tif"},
)
with h5py.File("case1.h5") as file:
    print(file["labels/tumor"].shape)  # (10,)
    print(float(file.attrs["spacing"]))  # 0.5

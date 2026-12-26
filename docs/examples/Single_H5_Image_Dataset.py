import albumentations as A
import numpy as np
from wsi_data.datasets.h5_datasets import Single_H5_Image_Dataset
from wsi_data.datasets.h5_writer import write_hdf5

tiles = np.zeros((10, 128, 128, 3), np.uint8)
write_hdf5("case1.h5", datasets={"x_target": tiles, "x_context": tiles, "row": np.arange(10)})

# Both images get the same flip. "row" does not start with "x_", so it is returned as it is.
transform = A.Compose([A.HorizontalFlip()], additional_targets={"x_target": "image", "x_context": "image"})
dataset = Single_H5_Image_Dataset(
    "case1.h5", data_cols=["x_target", "x_context", "row"], transform=transform
)
item = dataset[3]
print(item["x_context"].shape)  # (128, 128, 3)
print(int(item["row"]))  # 3
dataset.close()

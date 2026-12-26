import numpy as np
from wsi_data.augmentations import get_augmentor
from wsi_data.datasets.h5_datasets import SegmentationDatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5

masks = np.zeros((10, 128, 128), np.uint8)
masks[:, :64] = 2  # the upper half of every tile
write_hdf5("case1.h5", datasets={"tiles": np.zeros((10, 128, 128, 3), np.uint8), "masks": masks})

dataset = SegmentationDatasetHDF5(
    ".",
    "case1.h5",
    {"images": "tiles", "labels": {"images": "masks"}},
    transform=get_augmentor(patch_size=64, split="val"),
    channels_last=True,
)
image, mask = dataset[0]
print(tuple(image.shape), tuple(mask.shape))  # (64, 64, 3) (64, 64, 1)
values, pixels = dataset.get_label_distribution()["images"]
print(values.tolist(), pixels.tolist())  # [0, 2] [81920, 81920]

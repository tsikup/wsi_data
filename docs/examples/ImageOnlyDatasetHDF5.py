import numpy as np
from torch.utils.data import DataLoader
from wsi_data.datasets.h5_datasets import ImageOnlyDatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5

write_hdf5("case1.h5", datasets={"tiles": np.zeros((10, 128, 128, 3), np.uint8)})

dataset = ImageOnlyDatasetHDF5(".", "case1.h5", {"images": "tiles"}, transform=None)
for images in DataLoader(dataset, batch_size=5):
    print(tuple(images.shape))  # (5, 3, 128, 128)

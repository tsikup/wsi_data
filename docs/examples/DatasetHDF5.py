import numpy as np
from wsi_data.datasets.h5_datasets import DatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5

# Tiles of the same places at two spacings, each with its masks
tiles = np.zeros((10, 128, 128, 3), np.uint8)
masks = np.full((10, 128, 128), 4, np.uint8)
write_hdf5("case1.h5", datasets={"x": tiles, "x2": tiles, "y": masks, "y2": masks})

columns = {"target": "x", "context": "x2", "labels": {"target": "y", "context": "y2"}}
dataset = DatasetHDF5(".", "case1.h5", columns, transform=None, merge_labels={4: 1})
images, labels = dataset[0]
print(tuple(images["context"].shape))  # (3, 128, 128)
print(tuple(labels["context"].shape))  # (128, 128, 1)
print(labels["target"].unique().tolist())  # [1]

import os

import numpy as np
from torch.utils.data import DataLoader
from wsi_data.datasets.h5_datasets import FeatureDatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5

# One file for each slide, here with random features. Slides can have different numbers of tiles.
os.mkdir("features")
for name, tiles, label in [("case1", 30, 0), ("case2", 50, 1)]:
    features = np.random.rand(tiles, 1024).astype(np.float32)
    write_hdf5(f"features/{name}.h5", datasets={"features": features, "label": np.array([label])})

dataset = FeatureDatasetHDF5("features", {"features_target": "features", "labels": "label"})
print(dataset.shape)  # [2, 1024]
for batch in DataLoader(dataset, batch_size=2, collate_fn=dataset.collate):
    print([tuple(item["features"].shape) for item in batch["features"]])  # [(30, 1024), (50, 1024)]
    print(batch["labels"].tolist())  # [[0], [1]]

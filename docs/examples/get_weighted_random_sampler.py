import os

import numpy as np
from torch.utils.data import DataLoader
from wsi_data.datasets.h5_datasets import FeatureDatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5
from wsi_data.samplers.balanced import get_weighted_random_sampler

# Three slides with label 0, and one with label 1
os.mkdir("features")
for number, label in enumerate([0, 0, 0, 1]):
    features = np.zeros((5, 16), np.float32)
    write_hdf5(f"features/case{number}.h5", datasets={"features": features, "label": np.array([label])})

dataset = FeatureDatasetHDF5("features", {"features_target": "features", "labels": "label"})
sampler = get_weighted_random_sampler(dataset)
print([round(weight, 2) for weight in sampler.weights.tolist()])  # [0.33, 0.33, 0.33, 1.0]
loader = DataLoader(dataset, batch_size=2, sampler=sampler, collate_fn=dataset.collate)
print(len(list(loader)))  # 2

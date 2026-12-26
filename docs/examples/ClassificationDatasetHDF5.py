import numpy as np
from torch.utils.data import DataLoader
from wsi_data.datasets.h5_datasets import ClassificationDatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5

write_hdf5(
    "case1.h5",
    datasets={"tiles": np.zeros((4, 128, 128, 3), np.uint8), "classes": np.array([0, 1, 1, 1])},
)

dataset = ClassificationDatasetHDF5(".", "case1.h5", {"images": "tiles", "labels": "classes"}, transform=None)
for images, labels in DataLoader(dataset, batch_size=4):
    print(tuple(images.shape))  # (4, 3, 128, 128)
    print(labels.tolist())  # [[0], [1], [1], [1]]
values, counts = dataset.get_label_distribution()
print(values.tolist(), counts.tolist())  # [0, 1] [1, 3]

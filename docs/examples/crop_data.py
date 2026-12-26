import numpy as np
from wsi_data.wholeslidedata.utils import crop_data

# The centre of every tile in a batch
tiles = np.zeros((10, 512, 512, 3), np.uint8)
print(crop_data(tiles, (256, 256)).shape)  # (10, 256, 256, 3)
print(crop_data(np.arange(5 * 5).reshape(5, 5), (2, 2)).tolist())  # [[6, 7], [11, 12]]

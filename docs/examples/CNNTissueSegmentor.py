import numpy as np
from wsi_data.tissue_segmentation import CNNTissueSegmentor

# The weights are your own; the package has none. Here the image is not a slide, but one that you read yourself.
segmentor = CNNTissueSegmentor(
    "tissue_segmentation.pth", tile_size=128, batch_size=4, min_object_size=500, device="cpu"
)
image = np.full((300, 200, 3), 230, np.uint8)  # RGB, at the resolution of the training images
mask = segmentor.predict(image)
print(mask.shape, mask.dtype)  # (300, 200) uint8
tissue_fraction = mask.mean()

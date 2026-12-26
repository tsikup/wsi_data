import numpy as np
from wsi_data.augmentations import get_augmentor

# Change the tiles of two spacings and their masks together.
transform = get_augmentor(
    patch_size=128,
    affine=True,
    additional_targets={"context": "image", "context_mask": "mask"},
)
image = np.full((256, 256, 3), 200, np.uint8)
mask = np.zeros((256, 256), np.uint8)
result = transform(image=image, mask=mask, context=image, context_mask=mask)
print(sorted(result))  # ['context', 'context_mask', 'image', 'mask']
print(result["context"].shape)  # (128, 128, 3)

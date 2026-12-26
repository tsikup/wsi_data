from wsi_data.wholeslidedata.utils import create_batch_sampler

# One spacing, and the tiles of each label in random order
batch_sampler, reference_sampler, _ = create_batch_sampler(
    "slides",
    "annotations",
    slide_extension=".tif",
    file_type="wsi",
    spacing=0.5,
    ratio=2,  # 0.5 / 0.25, the spacing of level 0
    tile_size=128,
    labels={"healthy": 1, "tumor": 2},
    batch_size=8,
    random_annotations=True,
)
print(len(reference_sampler))  # 25
sizes = []
while references := reference_sampler.batch():
    images, masks = batch_sampler.batch(references)
    tile = images[0][0.5][(128, 128, 3)]  # the first tile of the batch
    mask = masks[0][0.5][(128, 128, 3)]
    sizes.append(len(images))
print(sizes)  # [8, 8, 8, 1]

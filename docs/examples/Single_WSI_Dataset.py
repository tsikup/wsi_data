from torch.utils.data import DataLoader
from wsi_data.datasets.wsi_datasets import Single_WSI_Dataset
from wsi_data.wholeslidedata.utils import get_files

slides, annotations = get_files(
    "slides", "annotations", slide_extension=".tif", labels={"tumor": 1}, tile_size=128, ratio=2
)
dataset = Single_WSI_Dataset(
    slides[0],
    annotations[0].open().annotations,
    tile_size=128,
    spacing=0.5,
    blurriness_threshold=50,  # the image of a blurry tile is None
)

# collate_fn leaves out the items without an image, and returns an empty list if none is left.
for batch in DataLoader(dataset, batch_size=3, collate_fn=dataset.collate_fn):
    if batch:
        images = batch["target"]["img_array"]
        x, y = batch["target"]["x"], batch["target"]["y"]  # the centres, in pixels of level 0
        print(tuple(images.shape))  # (3, 128, 128, 3)
print(len(dataset))  # 9

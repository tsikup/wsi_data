# wsi_data

Python tools that cut very large microscope images of tissue into small image tiles, with matching labels, for training
AI models. For research use only, not for diagnosis.

<details>
<summary><b>About</b></summary>

Microscope slides of tissue are scanned into images that are far too large to open or to give to an AI model in one
piece. `wsi_data` reads these images, cuts them into small tiles at the magnification you choose, and matches each tile
with what an expert has drawn on the slide, such as tumour or healthy tissue. The tiles can go straight into PyTorch for
training. For research use only, not for diagnosis.

With `wsi_data` you can:

- read any part of a slide at any magnification
- turn outlines drawn in [QuPath](https://qupath.github.io) into tiles and masks
- read the same place at several magnifications at once
- save tiles in HDF5 files and read them back for training
- change tiles at random during training, so that a model sees more variation
- find the tissue on a slide with your own trained network

| Word | Meaning |
|---|---|
| Slide | The scanned image of one glass slide, often several gigabytes (`.svs`, `.ndpi`, `.tif`, ...) |
| Tile | A small square piece of a slide, for example 512 x 512 pixels |
| Spacing | The size of one pixel in micrometres (µm). 0.25 is about 40x magnification, 0.5 is 20x, 2.0 is 5x |
| Level | A slide file holds the image at several sizes. Level 0 is the largest one |
| Annotation | An outline that someone drew on a slide, with a label such as `tumor` |
| Mask | An image that has the number of a label at each pixel, and 0 where there is none |

</details>

> **Used an older version of `wsi_data`, including 1.0.0?** Training labels can change. Read [what changed](docs/migration.md)
> before you update or compare with older results.

## Installation

You need Python 3.11 or newer, and Git.

```bash
python -m pip install "wsi_data[openslide-bin] @ git+https://github.com/tsikup/wsi_data.git@v1.0.1"
```

`openslide-bin` adds [OpenSlide](https://openslide.org), the program that opens slide files. If it is not available for
your system, install OpenSlide yourself (`apt-get install openslide-tools` on Debian and Ubuntu, `brew install
openslide` on macOS) and leave out `[openslide-bin]`.

## Read a tile

```python
from wsi_data.wholeslidedata.wholeslideimage import MyWholeSlideImage

slide = MyWholeSlideImage("slides/case1.tif")
print(slide.spacings)  # the pixel sizes stored in the file

# 256 x 256 pixels at 0.5 µm per pixel. The centre (1000, 1000) is given in pixels of level 0.
tile = slide.get_data(1000, 1000, 256, 256, spacing=0.5)
```

The tile is a NumPy array of 256 x 256 x 3 values from 0 to 255. If the file has no level with the spacing you ask for,
a finer level is read and resized. You then see a warning ("outside margin"), which is normal. You cannot ask for a
finer spacing than level 0.

## Tiles with labels

Draw outlines in QuPath, give each one a class, and export them as GeoJSON. The slide and its file must have the same
name, here `slides/case1.tif` and `annotations/case1.geojson`.

```python
from wsi_data.wholeslidedata.utils import get_files

slides, annotations = get_files(
    "slides",
    "annotations",
    slide_extension=".tif",
    labels={"healthy": 1, "tumor": 2},
    tile_size=256,
    ratio=2,  # target spacing / spacing of level 0, here 0.5 / 0.25
    intersection_percentage=0.5,  # keep tiles with at least half of their area inside an outline
)
```

Every slide needs an annotation file. `get_files` does not check this: if one is missing, `slides[1]` and
`annotations[1]` can belong to different slides. Outlines with a class that is not in `labels` are left out without a
warning.

## Use the tiles in PyTorch

`Single_WSI_Dataset` reads the tiles of one slide. Here it reads each place twice: `target` shows the details, and
`context` a larger area around them.

```python
from torch.utils.data import DataLoader
from wsi_data.datasets.wsi_datasets import Single_WSI_Dataset

dataset = Single_WSI_Dataset(
    slides[0],
    annotations[0].open().annotations,
    tile_size=256,
    spacing={"target": 0.5, "context": 2.0},
    segmentation=True,  # also make the masks
    wsa=annotations[0],
)
for item in DataLoader(dataset, batch_size=None):
    image = item["target"]["img_array"]
    mask = item["target"]["mask_array"]  # 1 for healthy, 2 for tumor, 0 without annotation
```

## Save tiles in an HDF5 file

Reading slides is slow. You can save the tiles once and train from the file.

```python
import numpy as np
from wsi_data.datasets.h5_datasets import DatasetHDF5
from wsi_data.datasets.h5_writer import write_hdf5

items = list(dataset)
write_hdf5(
    "case1.h5",  # must not exist yet
    datasets={
        "images": np.stack([item["target"]["img_array"] for item in items]),
        "masks": np.stack([item["target"]["mask_array"] for item in items]),
    },
    attrs={"spacing": 0.5},
)
columns = {"images": "images", "labels": {"images": "masks"}}  # which mask belongs to which image
tiles = DatasetHDF5(".", "case1.h5", columns, transform=None)
image, mask = tiles[0]  # PyTorch tensors; the image has values from 0 to 1
```

## Change tiles at random during training

```python
from wsi_data.augmentations import get_augmentor

transform = get_augmentor(patch_size=256, split="train", hsv=True)
tiles = DatasetHDF5(".", "case1.h5", columns, transform=transform)
```

Tiles are flipped, rotated and made a little brighter or darker; `hsv=True` also changes the colours. The mask moves
with its image. Use `split="val"` for validation: it only resizes the tile and replaces a black background. The full
list, and how to repeat a run with the same random changes, is in [the notes on
augmentation](docs/migration.md#training-augmentation).

## Find the tissue on a slide

This needs the weights file of a trained U-Net. The package does not include one.

```python
from wsi_data.tissue_segmentation import CNNTissueSegmentor
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage

segmentor = CNNTissueSegmentor("tissue_segmentation.pth")  # once, for all slides
slide = MultiResWholeSlideImage("slides/case1.tif")
mask, (x_scale, y_scale) = slide.segment_tissue(segmentor)  # 1 for tissue
```

The slide is read at 8 µm per pixel (`spacing=8.0`), where the network has mostly been used. Multiply the columns of the
mask by `x_scale` and its rows by `y_scale` to get pixels of level 0. Pieces of tissue under `min_object_size` are left
out: 2500 pixels, or 0.16 mm² at 8 µm and a quarter of that at 4 µm. The closest level that is not coarser is read in
one go, so a slide with only a full-size level can need a lot of memory. `segmentor.predict(image)` makes the mask of an
image that you read yourself.

## More

- [API reference](https://github.com/tsikup/wsi_data/wiki), with every class, function and method
- [What changed in 1.0.0 and 1.0.1](docs/migration.md), with details about each part
- [Tests, dependencies and releases](docs/development.md)
- License: [MIT](LICENSE)

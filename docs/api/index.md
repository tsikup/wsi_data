# API

The classes and functions of `wsi_data`. For a first look, start with the examples on the [first page](../index.md).

| Page | Content |
|---|---|
| [Slides and tiles](slides.md) | Read parts of a slide at any magnification, and plan where a tile is read. |
| [Annotations and sampling](annotations.md) | Find slides and their QuPath annotations, turn outlines into tiles and masks, and draw samples from them. |
| [PyTorch datasets](datasets.md) | Give the tiles of one slide to PyTorch. |
| [HDF5 files](hdf5.md) | Save tiles or features in HDF5 files, and read them back for training. |
| [Training](training.md) | Change tiles at random, and balance the labels. |
| [Tissue segmentation](tissue_segmentation.md) | Find the tissue on a slide with your own trained network. |

Lengths are in micrometres (µm) per pixel for a spacing. Positions on a slide are in pixels of level 0, unless the
description says something else.

from wsi_data.wholeslidedata.utils import get_files

# Tiles that overlap by half, and also the outlines as they were drawn
slides, annotations, outlines = get_files(
    "slides",
    "annotations",
    slide_extension=".tif",
    labels={"tumor": 1},
    tile_size=128,
    ratio=2,  # 0.5 / 0.25, for tiles that are read at 0.5 µm
    stride_overlap_percentage=0.5,
    return_raw_annotation=True,
    segmentation_labels={"healthy": 1, "tumor": 2},
)

# The lists are not matched, so check that the names agree.
print([file.path.stem for file in slides] == [file.path.stem for file in annotations])  # True
print(len(annotations[0].open().annotations))  # 25
print(len(outlines[0].open().annotations))  # 2

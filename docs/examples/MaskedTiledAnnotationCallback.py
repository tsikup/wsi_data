from wholeslidedata import WholeSlideAnnotation
from wsi_data.wholeslidedata.callbacks import MaskedTiledAnnotationCallback
from wsi_data.wholeslidedata.parser import QuPathAnnotationParser

# Cut only "tumor" into tiles, and also keep the tiles that are only partly inside it.
callback = MaskedTiledAnnotationCallback(
    tile_size=128,
    ratio=2,  # tiles of 256 x 256 pixels of level 0
    label_names=["tumor"],
    only_intersection=True,
)
parser = QuPathAnnotationParser(labels={"healthy": 1, "tumor": 2}, callbacks=(callback,))
annotations = WholeSlideAnnotation("annotations/case1.geojson", parser=parser).annotations
tiles = [annotation for annotation in annotations if annotation.label.name == "tumor"]
print(len(annotations), len(tiles))  # 17 16
print(tuple(map(int, tiles[0].bounds)))  # (1000, 200, 1256, 456)
print(len(tiles[0].mask_coordinates), tiles[0].mask_holes)  # 1 [[]]

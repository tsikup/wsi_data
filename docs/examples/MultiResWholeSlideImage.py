from wsi_data.wholeslidedata.parser import QuPathAnnotationParser
from wsi_data.wholeslidedata.wholeslideimage import MultiResWholeSlideImage
from wholeslidedata import WholeSlideAnnotation

slide = MultiResWholeSlideImage("slides/case1.tif")

# The same place at two spacings. "context" shows an area that is four times as wide.
tiles = slide.get_data(1024, 1024, 128, 128, spacing={"target": 0.5, "context": 2.0})
print(tiles["context"].shape)  # (128, 128, 3)

# Set the annotations yourself to choose the number of each label in the masks.
parser = QuPathAnnotationParser(labels={"healthy": 1, "tumor": 2})
slide.annotation = WholeSlideAnnotation("annotations/case1.geojson", parser=parser)
print(slide.annotations_per_label)  # {'healthy': 1, 'tumor': 1}
tiles, masks = slide.get_data(1500, 600, 128, 128, spacing={"target": 0.5}, with_mask=True)
print(masks["target"].max())  # 2
slide.close()

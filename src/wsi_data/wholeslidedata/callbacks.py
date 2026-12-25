import numpy as np
from typing import List
from shapely import geometry
from wholeslidedata.annotation.callbacks import AnnotationCallback
from wholeslidedata.annotation.types import Annotation


def _polygons(shape):
    """The polygons in a shape. Points, lines and empty polygons have no area and are left out."""
    if shape.geom_type == "Polygon":
        return [] if shape.is_empty else [shape]
    return [polygon for part in getattr(shape, "geoms", ()) for polygon in _polygons(part)]


class MaskedTiledAnnotationCallback(AnnotationCallback):
    """
    Replaces an annotation by the tiles that cover its bounding box. Each tile keeps its parts of the
    annotation in `mask_coordinates`, a list of outer outlines. `mask_holes` has one entry for each outline,
    in the same order: a list with the outlines of its holes, empty if it has none. A hole cut by the border
    of a tile is part of the outer outline there, not a hole. Both lists are empty for a tile outside the
    annotation or completely inside a hole.

    :param full_coverage: keep only tiles covered by at least `intersection_percentage` (0 to 1)
    :param only_intersection: leave out tiles that do not meet the annotation. The others stay full
        tiles; one that only touches the border is kept, with empty `mask_coordinates`.
    """

    def __init__(
        self,
        tile_size,
        label_names,
        ratio=1,
        overlap=0,
        intersection_percentage=0.2,
        full_coverage=False,
        only_intersection=False,
    ):
        self._tile_size = int(tile_size * ratio)
        self._overlap = int(overlap * ratio)
        self._full_coverage = full_coverage
        self._only_intersection = only_intersection
        self._label_names = label_names
        self._intersection_percentage = intersection_percentage

    def __call__(self, annotations: List[Annotation]):
        new_annotations = []
        index = 0
        for annotation in annotations:
            if annotation.label.name not in self._label_names:
                annotation._index = index
                new_annotations.append(annotation)
                index += 1
                continue

            x1, y1, x2, y2 = annotation.bounds
            for x in range(x1, x2, self._tile_size - self._overlap):
                for y in range(y1, y2, self._tile_size - self._overlap):
                    tile = geometry.box(x, y, x + self._tile_size, y + self._tile_size)
                    intersection = tile.intersection(annotation.geometry)
                    covered = intersection.area / tile.area >= self._intersection_percentage
                    if self._full_coverage and not covered:
                        continue
                    if self._only_intersection and intersection.is_empty:
                        continue
                    new_annotations.append(
                        Annotation.create(
                            index=index,
                            coordinates=tile.exterior.coords,
                            label=annotation.label.todict(),
                        )
                    )
                    polygons = _polygons(intersection)
                    new_annotations[-1].mask_coordinates = [np.array(p.exterior.coords) for p in polygons]
                    new_annotations[-1].mask_holes = [[np.array(h.coords) for h in p.interiors] for p in polygons]
                    index += 1

        return new_annotations

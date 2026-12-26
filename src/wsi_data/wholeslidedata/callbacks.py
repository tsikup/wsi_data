"""Cut annotations into tiles, and draw masks from the annotations."""
import copyreg
from copy import copy
from typing import List

import numpy as np
from shapely import geometry
from wholeslidedata.annotation.callbacks import AnnotationCallback
from wholeslidedata.annotation.selector import AnnotationSelector
from wholeslidedata.annotation.types import Annotation
from wholeslidedata.samplers.patchlabelsampler import SegmentationPatchLabelSampler


def _rebuild_selector(selector):
    return AnnotationSelector, (selector._annotations, selector._sorters)


# The spatial index (rtree) of a selector loses its entries when pickled or deep-copied, as for `spawn` workers.
# The copy then found no annotations, and masks were 0 everywhere. This makes every copy build its own index.
copyreg.pickle(AnnotationSelector, _rebuild_selector)


def _polygons(shape):
    """The polygons in a shape. Points, lines and empty polygons have no area and are left out."""
    if shape.geom_type == "Polygon":
        return [] if shape.is_empty else [shape]
    return [polygon for part in getattr(shape, "geoms", ()) for polygon in _polygons(part)]


def _before_tiling(annotations):
    """The annotations from before tiling and how far (x, y) all were moved since; None if they were not tiled."""
    first = next(iter(annotations), None)
    if not hasattr(first, "source_annotations"):
        return None
    return first.source_annotations, np.subtract(first.geometry.bounds[:2], first.source_corner)


class MaskedTiledAnnotationCallback(AnnotationCallback):
    """
    Replaces an annotation by the tiles that cover its bounding box. Each tile keeps its parts of the
    annotation in `mask_coordinates`, a list of outer outlines. `mask_holes` has one entry for each outline,
    in the same order: a list with the outlines of its holes, empty if it has none. A hole cut by the border
    of a tile is part of the outer outline there, not a hole. Both lists are empty for a tile outside the
    annotation or completely inside a hole.

    `source_annotations` has all annotations as they were before tiling; AnnotationMaskSampler draws the masks
    from them. Put callbacks that scale or replace annotations before this one: after it, they lose this list, and
    masks show whole tiles. Moving all annotations afterwards (OffsetAnnotationCallback) is fine.

    `get_files` and `create_batch_sampler` use it with `full_coverage=True`. For other settings, give it to a
    QuPathAnnotationParser yourself.

    :param tile_size: width and height of a tile, in pixels at the spacing at which the tiles will be read
    :param label_names: labels to cut into tiles, capitals do not matter. Other annotations stay whole.
    :param ratio: that spacing divided by the spacing of level 0; tiles are `int(tile_size * ratio)` pixels of level 0
    :param overlap: pixels shared by neighbouring tiles, at the same spacing as tile_size
    :param intersection_percentage: see full_coverage; not used without it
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
        self._label_names = [str(name).lower() for name in label_names]  # the names of annotations are lower case too
        self._intersection_percentage = intersection_percentage

    def __call__(self, annotations: List[Annotation]):
        """
        Cut the annotations into tiles. The parser calls this after reading a file.

        :param annotations: all annotations of one slide, in pixels of level 0
        :return: a new list with the tiles, and the annotations with other labels, numbered from 0
        """
        source_annotations, moved = _before_tiling(annotations) or ([copy(a) for a in annotations], (0, 0))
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

        for annotation in new_annotations:
            if not hasattr(annotation, "source_annotations"):
                annotation.source_annotations = source_annotations
                annotation.source_corner = np.subtract(annotation.geometry.bounds[:2], moved)
        return new_annotations


class AnnotationMaskSampler(SegmentationPatchLabelSampler):
    """
    Masks with the label of the annotation at each pixel, 0 outside the annotations and in their holes. If the
    annotations were replaced by tiles (MaskedTiledAnnotationCallback), the ones from before are used, not the tiles.

    The slide classes and `create_batch_sampler` make one when they need it. Create it yourself for a
    MultiResSampleSampler.

    :param seed: has no effect, because nothing is random here. The default is 123.
    """

    def sample(self, wsa, point, size, ratio):
        """
        Draw the mask of one tile. Where annotations overlap, the highest label is used by default.

        :param wsa: the opened annotations of the slide
        :param point: centre (x, y) of the tile, in pixels of level 0
        :param size: (width, height) of the mask in pixels
        :param ratio: number of level-0 pixels for each pixel of the mask, along one side
        :return: uint8 array (height, width)
        """
        tiled = _before_tiling(getattr(wsa, "annotations", ()))
        if tiled:
            source_annotations, moved = tiled
            if not hasattr(wsa, "_source_selector"):  # built once for each annotation file
                wsa._source_selector = AnnotationSelector(source_annotations, wsa._parser.sorters)
            wsa, point = wsa._source_selector, np.subtract(point, moved)
        return super().sample(wsa, point, size, ratio)

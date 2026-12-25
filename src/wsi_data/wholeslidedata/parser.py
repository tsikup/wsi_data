"""Reads annotations exported from QuPath."""
import warnings

from shapely import geometry
from shapely.ops import polygonize, unary_union
from wholeslidedata.interoperability.qupath import parser as qupath

from .callbacks import _polygons


def _closed(points):
    """Everything inside an outline after joining its ends. An outline that crosses itself can give several areas."""
    if len({tuple(point) for point in points}) < 3:
        return []
    enclosed = unary_union(list(polygonize(unary_union(geometry.LineString([*points, points[0]])))))
    return [area for area in _polygons(enclosed) if area.area >= 1]  # a shaky line can enclose specks


class QuPathAnnotationParser(qupath.QuPathAnnotationParser):
    """
    Reads QuPath files like the parser of `wholeslidedata`, and closes outlines that were saved without closing them
    (LineString), such as those drawn with the line tool. Those without an area, for example with only two points, are
    left out. A warning gives the number of both.

    Create it with `labels`, for example {"tumor": 1}, and optionally `callbacks`, such as
    (MaskedTiledAnnotationCallback(...),). Annotations with other labels are left out.
    """

    def _is_unclosed(self, feature, names):
        if feature["geometry"]["type"].lower() != "linestring":
            return False
        try:
            return feature["properties"]["classification"]["name"].lower() in names
        except (KeyError, TypeError, AttributeError):  # no label
            return False

    def _open_annotation(self, path):
        data = super()._open_annotation(path)
        names = self._get_labels(data).names
        features, closed, left_out = [], 0, 0
        for feature in data:
            if not self._is_unclosed(feature, names):
                features.append(feature)
            elif areas := _closed(feature["geometry"]["coordinates"]):
                closed += 1
                features.append({**feature, "geometry": geometry.mapping(geometry.MultiPolygon(areas))})
            else:
                left_out += 1
        if closed or left_out:
            warnings.warn(
                f"{path}: {closed} unclosed outlines were closed, {left_out} without an area were left out",
                stacklevel=2,
            )
        return features

"""Reads annotations exported from QuPath."""
import warnings

from shapely import geometry
from shapely.ops import polygonize, unary_union
from wholeslidedata.annotation.labels import Labels
from wholeslidedata.interoperability.qupath import parser as qupath

from .callbacks import _polygons


def _closed(points):
    """Everything inside an outline after joining its ends. An outline that crosses itself can give several areas."""
    if len({tuple(point) for point in points}) < 3:
        return []
    enclosed = unary_union(list(polygonize(unary_union(geometry.LineString([*points, points[0]])))))
    return [area for area in _polygons(enclosed) if area.area >= 1]  # a shaky line can enclose specks


def _class_name(feature):
    """The QuPath class in small letters, or None."""
    try:
        return feature["properties"]["classification"]["name"].lower() or None
    except (KeyError, TypeError, AttributeError):
        return None


def _with_class(feature, name):
    """The outline with a class. Other shapes, such as points, stay without one, so they are left out."""
    if feature["geometry"]["type"].lower() not in ("polygon", "multipolygon", "linestring"):
        return feature
    return {**feature, "properties": {**(feature.get("properties") or {}), "classification": {"name": name}}}


class QuPathAnnotationParser(qupath.QuPathAnnotationParser):
    """
    Reads QuPath files like the parser of `wholeslidedata`, and closes outlines that were saved without closing them
    (LineString), such as those drawn with the line tool. Those without an area, for example with only two points, are
    left out. A warning gives the number of both.

    `get_files` makes one for a folder. To read one file, create it yourself and give it to a WholeSlideAnnotation of
    `wholeslidedata`.

    :param labels: number for each label to read, for example {"tumor": 1}, or a list of names, which get the numbers 1,
        2, ... in this order. Annotations with other labels are left out. Capitals do not matter. The label with number
        0 cannot be seen in a mask. By default the QuPath classes of the file are the labels, with the numbers 1, 2, ...
        in alphabetical order, and annotations without a class are left out. If no annotation has a class, all of them
        get the label "annotation", with number 1. A label can then have another number in another file, so give the
        labels if you read several files.
    :param renamed_labels: new name for each number in `labels`, for example {"tissue": 1}. It must have every number
        that occurs; a missing one is a KeyError. No label is renamed by default.
    :param sample_label_names: names of the labels to choose tiles from, in small letters. The others are read too, and
        are drawn in the masks. With `renamed_labels`, use the new names. All labels by default.
    :param sample_annotation_types: leave this at the default, ("polygon",). QuPath files are read as polygons only; a
        point with one of the labels raises ValueError.
    :param callbacks: objects that change the list of annotations after reading, called in this order, such as
        (MaskedTiledAnnotationCallback(...),). None by default.
    :param sorters: functions that sort the annotations before a mask is drawn. The last annotation is on top where they
        overlap. By default that is the one with the highest number.
    """

    @staticmethod
    def get_available_labels(opened_annotation):
        """
        The labels of an opened file, used if no labels were given.

        :param opened_annotation: list of the features in the file
        :return: the QuPath classes in small letters, numbered 1, 2, ... in alphabetical order
        """
        return Labels.create(sorted({name for feature in opened_annotation if (name := _class_name(feature))}))

    def _is_unclosed(self, feature, names):
        return feature["geometry"]["type"].lower() == "linestring" and _class_name(feature) in names

    def _open_annotation(self, path):
        data = super()._open_annotation(path)
        if self._labels is None and not any(map(_class_name, data)):
            data = [_with_class(feature, "annotation") for feature in data]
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

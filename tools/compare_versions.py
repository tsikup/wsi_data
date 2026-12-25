"""Compare the old and the new version of wsi_data on the same slides and annotations.

    python tools/compare_versions.py --old-python OLD_ENV/bin/python --old-code OLD_WSI_DATA --old-he-code OLD_HE \\
        --slides SLIDES --annotations ANNOTATIONS --settings settings.json

Run it with the Python of the new version. OLD_WSI_DATA is the folder that contains the old wsi_data folder, OLD_HE the
one that contains the old he_preprocessing folder. Only `mrwsi` is compared, with QuPath annotations (.geojson).

Example of settings.json:

    {
      "labels": {"tissue": 1, "tumor": 2},
      "spacings": {"target": 0.5, "context": 2.0},
      "tile_size": 512,
      "overlap": 0.0,
      "intersection_percentage": 1.0,
      "ratio": 1,
      "slide_extension": ".ndpi",
      "seed": 123,
      "tiles_per_slide": 200,
      "filters": {
        "tissue_percentage": {"target": 0.5, "context": 0.5},
        "blurriness_threshold": {"target": 500, "context": 500},
        "bluriness_mode": "normalized",
        "constant_pad_value": 230,
        "filters2apply": {
          "green": true, "grays": false, "redPen": true, "greenPen": true, "bluePen": true,
          "remove_microtome_artifacts": false, "stain_norm": false, "stain_norm_mask": false,
          "stain_norm_luminosity": true, "stain_norm_method": "macenko", "remove_small_objects": false,
          "apply_mask": false, "mask_background": 230, "constant_pad_value": 230, "tileSize": null
        }
      },
      "hdf5": {"merge_labels": {"3": 1}, "channels_last": false, "base_label": 0}
    }

- "labels": the names of the QuPath classes, with their numbers. Both versions get them in small letters, because the
  old one needs that; capitals in the QuPath files do not matter.
- "labels" and "spacings" are required. The others have the values above by default, but "filters" and "hdf5" are off;
  without them the comparison is not complete.
- "filters": the arguments of Single_WSI_Dataset. The numbers above are only an example, use those of your training. A
  limit needs a number for every spacing; with one spacing, write it as {"target": number}. If the limits
  reject no image, or all images of a spacing, the comparison is not complete: use a higher "tiles_per_slide" (at most
  200) or other slides. With one spacing, "blurriness_threshold" must be a whole number, as both versions require.
  "grays", "remove_microtome_artifacts", "stain_norm" and "tileSize" must be off: they are different by intention.
- "hdf5": the arguments of the HDF5 datasets. The script writes the tiles into temporary files for this check.
- One run covers one "slide_extension".

Every difference is "expected" (a known change, with the number of its step), "unexpected" (a possible error) or
"unclear" (something could not be compared). What to do with "unclear":
- "slides": a slide failed, and the type of the error is printed. Correct the slide or its annotations and run again. A
  point with one of the labels, or a normal polygon that crosses itself, fails in both versions.
- "level ratio": the ratio of a level is, for example, 3.9999, and both versions use 3. Tiles from this level are read
  from a wrong place in both versions, so look at this slide yourself. With 4.0004, a shift up to 1 pixel is accepted.
- "coverage": a label was not found or never checked. Correct its name or add slides that have it.
- any other check: it had nothing to compare in the whole run.

Exit code: 0 if everything was compared and nothing is unexpected or unclear, 1 if something is, 2 if the comparison
could not run, 3 if nothing is unexpected or unclear but the comparison is not complete.

Only numbers are printed. Slides are numbered 01, 02 ... in natural order of their names, by extension, counting only
slides with annotations. Temporary tiles need about 1.3 GB with the values above, in a private folder "compare_..." in
TMPDIR. It is deleted at the end, also after an error or Ctrl-C, but not after `kill -9`; then delete it yourself.
"""
import argparse
import contextlib
import hashlib
import importlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
from shapely import geometry
from shapely.ops import polygonize, unary_union

# OpenCV 4.11 (old) and 5.1 (new) resized 785 synthetic images (noise, black and white pixels, stripes, smooth; tiles of
# 64 to 1024 pixels, read 1.3 to 9 times larger) with a difference of at most 1 grey level; an earlier test had 2.
RESIZE_LIMIT = 2
# Mask pixels this close to an outline are not checked: the package rounds corners to whole pixels and fills the outline
# itself too. On 116000 synthetic tiles, 2 was enough. The outermost pixels of a tile are not checked either: OpenCV can
# fill them wrongly over a longer distance, in both versions, if an outline ends near the tile border.
BORDER = 2

DEFAULTS = {
    "labels": None, "spacings": None, "tile_size": 512, "overlap": 0.0, "intersection_percentage": 1.0, "ratio": 1,
    "slide_extension": ".ndpi", "seed": 123, "tiles_per_slide": 200, "filters": None, "hdf5": None,
}
SWITCHES = ("green", "redPen", "greenPen", "bluePen", "remove_small_objects")
CHANGED = ("grays", "remove_microtome_artifacts", "stain_norm", "tileSize")  # S10b
FILTERS = (*SWITCHES, *CHANGED, "stain_norm_mask", "stain_norm_luminosity", "stain_norm_method", "apply_mask",
           "mask_background", "constant_pad_value")
LIMITS = ("tissue_percentage", "blurriness_threshold")
CHECKS = ("files", "pairs", "slides", "annotations", "levels", "level ratio", "tiles", "position", "reading", "pixels",
          "masks", "filters", "hdf5", "coverage")
VERDICTS = ("equal", "expected", "unexpected", "unclear")
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


class Problem(Exception):
    """The comparison cannot run. The text is printed, so it must not contain names or paths."""


class SlideFailed(Exception):
    """One slide could not be compared. The text has only the version and the type of the error."""


# Rules. They get plain data and return a Counter of the VERDICTS; "expected" is followed by the step.


def compare_equal(old, new) -> Counter:
    return Counter(["equal" if old == new else "unexpected"])


def compare_files(old, new, exclude, extension) -> Counter:
    """S22: the old version looked for `exclude` and `extension` in the whole path, the new one in the file name."""
    def wanted(text):
        return extension in text and exclude not in text

    found = Counter(equal=len(set(old) & set(new)))
    found["unexpected"] += len(old) + len(new) - len(set(old)) - len(set(new))  # repeated files
    for path in set(old) ^ set(new):
        by_path, by_name = wanted(path), wanted(os.path.basename(path))
        known = by_path != by_name and (path in new) == by_name
        found["expected S22" if known else "unexpected"] += 1
    return found


def compare_annotations(old, new, closed) -> Counter:
    """Number of areas for each label. S41: the new version has more, exactly the areas of the closed outlines."""
    found = Counter()
    for label in {*old, *new, *closed}:
        if new.get(label, 0) != old.get(label, 0) + closed.get(label, 0):
            found["unexpected"] += 1
        else:
            found["expected S41" if closed.get(label) else "equal"] += 1
    return found


def compare_tiles(old, new, closed) -> Counter:
    """Tiles as (x, y, label), with repeats, in any order. S41: `closed` are the tiles that closed outlines must add."""
    old, new, closed = Counter(old), Counter(new), Counter(closed)
    extra = new - old
    wrong = (old - new) + (extra - closed) + (closed - extra)
    return Counter({
        "equal": sum((old & new).values()),
        "expected S41": sum((extra & closed).values()),
        "unexpected": sum(wrong.values()),
    })


def compare_level_ratio(ratio, read_size) -> Counter:
    """Both versions round the size ratio of a level down to find the corner of a tile, so 3.9999 becomes 3. A ratio
    such as 4.0004 is normal and harmless; it is unclear if the tile moves by more than 1 pixel."""
    shift = (ratio - int(ratio)) * (read_size // 2) / ratio
    return Counter(["unclear" if shift > 1 or round(ratio) != int(ratio) else "equal"])


def compare_pixels(old, new, resized) -> Counter:
    if old.shape != new.shape or old.dtype != new.dtype:
        return Counter(["unexpected"])
    difference = np.abs(old.astype(int) - new.astype(int)).max(initial=0)
    return Counter(["equal" if difference <= (RESIZE_LIMIT if resized else 0) else "unexpected"])


def compare_masks(expected, ignored, old, new) -> Counter:
    """The new mask must be right. S14 and S37 changed masks, so a wrong old mask is only counted."""
    def right(mask):
        return (mask.dtype == np.uint8 and mask.shape == expected.shape
                and np.array_equal(mask[~ignored], expected[~ignored]))

    if not right(new):
        return Counter(["unexpected"])
    if ignored.all():
        return Counter()  # nothing was checked
    return Counter(["equal" if old is None or right(old) else "expected S14+S37"])


def compare_filters(old, new, as_old, as_new) -> Counter:
    """Results of the filters on the same tile: a digest, "rejected" or "error <type>".

    S10c: the old version changed 0 to 1 on the way. The new version repeats its checks one at a time: `as_old` with
    this change, `as_new` without. If both agree, the change of a 0 is the only reason for the difference.
    """
    if old.startswith("error") or new.startswith("error"):
        return Counter(["unclear" if old == new else "unexpected"])
    if old == new:
        return Counter(["equal"])
    return Counter(["expected S10c" if (old, new) == (as_old, as_new) else "unexpected"])


def compare_item(old, new, right, step) -> Counter:
    """One item of an HDF5 dataset. The new one must be right; `step` is the known change of the old one, if any."""
    if new != right or (old != new and not step):
        return Counter(["unexpected"])
    return Counter(["equal" if old == new else f"expected {step}"])


def compare_length(old, new, count) -> Counter:
    """Length of a dataset; None if it could not be created, which the comparison of its items reports."""
    return Counter(["equal" if {old, new} <= {None, count} else "unexpected"])


def compare_order(old, new) -> Counter:
    """S19: the new version sorts slides by name; before, the file system decided."""
    if new != sorted(new) or sorted(old) != new:
        return Counter(["unexpected"])
    return Counter(["equal" if old == new else "expected S19"])


# What is right, worked out here and not by the package.


def pair(slides, annotations) -> list:
    """Slides and annotations with the same name."""
    by_name = {}
    for path in annotations:
        by_name.setdefault(Path(path).stem, []).append(path)
    return [(slide, path) for slide in slides for path in by_name.get(Path(slide).stem, ())]


def features_of(path, labels) -> list:
    """(label name, or None if not in `labels`; is it unclosed; has it fewer than three different points; the feature)
    for each feature of a QuPath file."""
    text = Path(path).read_text()
    data = json.loads(text) if text else []
    if isinstance(data, dict):
        data = data.get("features", [data])
    found = []
    for feature in data:
        name = ((feature.get("properties") or {}).get("classification") or {}).get("name")
        name = name.lower() if isinstance(name, str) and name.lower() in labels else None
        unclosed = feature["geometry"]["type"] == "LineString"
        short = unclosed and len({tuple(point) for point in feature["geometry"]["coordinates"]}) < 3
        found.append((name, unclosed, short, feature))
    return found


def outlines_of(features, labels) -> list:
    """(label, area, was it unclosed) for each area. Both versions simplify outlines by up to 2 level-0 pixels.

    S41: an unclosed outline gives everything that it encloses after joining its ends, without specks under 1 pixel.
    """
    found = []
    for name, unclosed, short, feature in features:
        if name is None or short:
            continue
        points = feature["geometry"]["coordinates"]
        if unclosed:
            line = unary_union(geometry.LineString([*points, points[0]]))
            enclosed = unary_union(list(polygonize(line)))
            areas = [area for area in getattr(enclosed, "geoms", [enclosed]) if area.area >= 1]
        else:
            parts = [points] if feature["geometry"]["type"] == "Polygon" else points
            areas = [geometry.Polygon(rings[0], rings[1:]) for rings in parts]
        found += [(labels[name], area.simplify(2.0), unclosed) for area in areas]
    return found


def tiles_of(label, area, settings) -> list:
    """The tiles of one area, as (x, y, label) with the centre of the tile."""
    size = int(settings["tile_size"] * settings["ratio"])
    step = size - int(int(settings["tile_size"] * settings["overlap"]) * settings["ratio"])
    x1, y1, x2, y2 = map(round, area.bounds)
    return [
        (round(x + size / 2), round(y + size / 2), label)
        for x in range(x1, x2, step)
        for y in range(y1, y2, step)
        if geometry.box(x, y, x + size, y + size).intersection(area).area / size**2
        >= settings["intersection_percentage"]
    ]


def right_read(x, y, spacing, ratios, spacings, size) -> list:
    """What to read for a tile with its centre at (x, y): corner at level 0, width, height, level.

    The level with the closest spacing is read as it is, if it is not more than 30% away. Otherwise a finer level is
    read, with more pixels, and resized.
    """
    level = min(range(len(spacings)), key=lambda number: abs(spacings[number] - spacing))
    if abs(spacings[level] - spacing) > 0.3 * spacing:
        level = max(number for number in range(len(spacings)) if number == 0 or spacings[number] < spacing)
        size = int(size * (spacing / spacings[level]))
    half = size // 2 * int(ratios[level])
    return [x - half, y - half, size, size, level]


def draw_mask(outlines, left, top, scale, size) -> tuple:
    """The right label of each pixel, -1 outside annotations, and the pixels to ignore.

    :param outlines: (label, area)
    :param left, top: level-0 position of the corner of the tile
    :param scale: level-0 pixels per mask pixel
    """
    labels, ignored = np.full((size, size), -1), np.zeros((size, size), bool)
    reach = geometry.box(left, top, left + size * scale, top + size * scale).buffer((BORDER + 1) * scale)
    for label, area in sorted(outlines, key=lambda outline: outline[0]):
        if area.is_empty or not reach.intersects(geometry.box(*area.bounds)):
            continue
        rings = [
            (np.array(ring.coords)[:, :2] - (left, top)) / scale - 0.5 for ring in (area.exterior, *area.interiors)
        ]
        filled = Image.new("L", (size, size))
        for number, ring in enumerate(rings):  # first the outer outline, then the holes
            ImageDraw.Draw(filled).polygon(ring.ravel().tolist(), fill=int(number == 0))
        filled = np.array(filled, dtype=bool)
        # Lines of one pixel, made wider; on a larger image, because an outline just outside the tile also counts.
        edge = np.zeros((size + 2 * BORDER, size + 2 * BORDER), np.uint8)
        cv2.polylines(edge, [(ring + BORDER).round().astype(np.int32) for ring in rings], True, 1)
        edge = cv2.dilate(edge, np.ones((2 * BORDER + 1, 2 * BORDER + 1), np.uint8))[BORDER:-BORDER, BORDER:-BORDER] > 0
        labels[filled] = label
        ignored = (ignored & ~filled) | edge  # a higher label also decides about the borders under it
    ignored[[0, -1]] = ignored[:, [0, -1]] = True
    return labels, ignored


def with_repeats(tiles) -> list:
    """(x, y, label, 0), and (x, y, label, 1) ... if a tile is there more than once."""
    seen = Counter()
    return [(*tile, (seen.update([tile]), seen[tile] - 1)[1]) for tile in tiles]


def choose_tiles(tiles, in_old, limit, seed) -> list:
    """Up to `limit` tiles, one of each label in turn, so that rare labels are not left out. Tiles that only the new
    version has are a group of their own for each label, so that they do not replace the others."""
    groups = {}
    for tile in sorted(tiles):
        groups.setdefault((tile not in in_old, tile[2]), []).append(tile)
    groups = [groups[key] for key in sorted(groups)]
    for group in groups:
        random.Random(seed).shuffle(group)
    chosen = []
    while len(chosen) < limit and any(groups):
        chosen += [group.pop() for group in groups if group]
    return chosen[:limit]


def digest(value) -> str:
    value = np.asarray(value)
    return f"{value.dtype} {value.shape} {hashlib.sha256(value.tobytes()).hexdigest()}"


def flat(value, name="item") -> dict:
    """An item of a dataset (dicts and tuples of arrays) as {name: digest}."""
    if isinstance(value, (dict, tuple)):
        parts = value.items() if isinstance(value, dict) else enumerate(value)
        return {key: text for part, content in parts for key, text in flat(content, f"{name}.{part}").items()}
    return {name: "none" if value is None else digest(value)}


def failed(kind) -> dict:
    return {"item": f"error {kind}"}


def hdf5_jobs(settings) -> list:
    """What to read from the HDF5 file of a slide: step, dataset class, its arguments, and a function that gives the
    right item for the images and masks (by spacing name) and the label of a tile."""
    options, names = settings["hdf5"], list(settings["spacings"])
    last, rules = options.get("channels_last", False), options.get("merge_labels", {})
    merged = np.arange(256, dtype=np.uint8)  # new label for each label
    for old, new in reversed(list(rules.items())):
        merged[int(old) % 256] = new % 256
    several = len(names) > 1
    columns = {name: f"x_{name}" for name in names} if several else {"images": "x_target"}

    def tensor(image):
        image = image.astype(np.float32) / 255
        return image if last else image.transpose(2, 0, 1)

    def tensors(images):
        return {name: tensor(image) for name, image in images.items()} if several else tensor(images["target"])

    base = {"transform": None, "channels_last": last}
    jobs = [
        ("S11", "DatasetHDF5",
         {**base, "merge_labels": rules, "data_cols": {"images": "x_target", "labels": {"images": "y_target"}}},
         lambda images, masks, label: (tensor(images["target"]), merged[masks["target"]][..., None])),
        ("S12", "DatasetHDF5", {**base, "segmentation": False, "data_cols": {**columns, "labels": "labels"}},
         lambda images, masks, label: (tensors(images), np.array([label], np.int64))),
        ("S12", "DatasetHDF5", {**base, "image_only": True, "data_cols": columns},
         lambda images, masks, label: tensors(images)),
        (None, "Single_H5_Image_Dataset", {"transform": [f"x_{name}" for name in names]},
         lambda images, masks, label: {f"x_{name}": image[:, ::-1] for name, image in images.items()}),
        ("S20", "Single_H5_Image_Dataset", {"transform": []}, None),  # must be refused: images are not declared
    ]
    if several:
        chained = (merged[merged] != merged).any()
        step = "+".join(step for step, on in (("S12", last), ("S32", chained)) if on)
        labels = {name: f"y_{name}" for name in names}
        jobs.append((step, "DatasetHDF5", {**base, "merge_labels": rules, "data_cols": {**columns, "labels": labels}},
                     lambda images, masks, label: (
                         tensors(images), {name: merged[mask][..., None] for name, mask in masks.items()})))
    return jobs


# With labels, without, and with a column that is not in the files.
FEATURE_LABELS = ({"labels": "labels"}, {}, {"labels": "not_there"})


class Version:
    """One version in its own process. The parent calls the methods through work() and Worker."""

    def __init__(self, name, folders, settings):
        self.name, self.settings = name, settings
        sys.path[:0] = folders
        if name == "old":  # he_preprocessing imports a private module that sends messages; nothing is ever sent here
            chat = ModuleType("my_utils.chat")
            chat.send_noti_to_telegram = None
            sys.modules.update({"my_utils": ModuleType("my_utils"), "my_utils.chat": chat})
        self.utils = importlib.import_module("wsi_data.wholeslidedata.utils")
        self.tiles_module = importlib.import_module("wsi_data.datasets.wsi_datasets")
        self.h5_module = importlib.import_module("wsi_data.datasets.h5_datasets")
        for package, folder in zip(("wsi_data", "he_preprocessing"), folders):
            root = Path(folder).resolve() / package
            files = [getattr(module, "__file__", None) for key, module in list(sys.modules.items())
                     if key.split(".")[0] == package]
            if not files or not all(file and root in Path(file).resolve().parents for file in files):
                raise ImportError(package)
        self.arguments = dict(
            labels=settings["labels"], tile_size=settings["tile_size"], ratio=settings["ratio"],
            stride_overlap_percentage=settings["overlap"],
            intersection_percentage=settings["intersection_percentage"], slide_extension=settings["slide_extension"],
        )

    @staticmethod
    def code() -> list:
        """A digest of the Python files of wsi_data and one of those of he_preprocessing."""
        found = []
        for package in ("wsi_data", "he_preprocessing"):
            root = Path(sys.modules[package].__path__[0])
            files = sorted((path.relative_to(root).as_posix(), path.read_bytes()) for path in root.rglob("*.py"))
            found.append(hashlib.sha256(repr(files).encode()).hexdigest()[:12])
        return found

    def _sampler(self, slides, annotations) -> tuple:
        return self.utils.create_batch_sampler(
            slides, annotations, spacing=self.settings["spacings"], seed=self.settings["seed"], **self.arguments
        )[:2]

    def files(self, slides, annotations) -> list:
        """The slides, the annotation files, and which of them belong together, as create_batch_sampler finds them."""
        found, pairs = [], []
        for kind, folder in enumerate((slides, annotations)):
            try:
                files = self.utils.get_files(
                    **{("slides_dir", "annotations_dir")[kind]: folder}, **self.arguments
                )[kind]
            except self.utils.NoSourceFilesInFolderError:
                files = []
            found.append([str(file.path) for file in files])
        associate = self.utils.associate_files

        def stop(*args, **options):  # before any file is opened
            for files in associate(*args, **options).values():
                pairs.extend((str(a.path), str(b.path)) for a in files.get("wsi", ()) for b in files.get("wsa", ()))
            raise InterruptedError

        if all(found):
            self.utils.associate_files = stop
            try:
                self._sampler(slides, annotations)
            except InterruptedError:
                pass
            finally:
                self.utils.associate_files = associate
        return [*found, pairs]

    def open(self, slides, annotations) -> dict:
        """Open the only slide of a folder and list its levels, the number of areas for each label, and its tiles."""
        (slide,), (tiled,) = self.utils.get_files(slides, annotations, **self.arguments)
        (whole,) = self.utils.get_files(None, annotations, tiled=False, **self.arguments)[1]
        image = slide.open()
        levels = [list(image.downsamplings), list(image.spacings), list(image.shapes)]
        image.close()
        self.references, self.reads, tiles = {}, [], []
        if self._areas(tiled):  # both versions fail for a single slide without any tile
            self.sampler, references = self._sampler(slides, annotations)
            items = [item for _ in range(len(references)) for item in references.batch()]
            labels = [self.sampler.dataset.get_annotation_from_reference(item["reference"]).label for item in items]
            tiles = with_repeats([(*map(float, item["point"]), label.value) for item, label in zip(items, labels)])
            self.references = dict(zip(tiles, items))
            self._record_reads(self.sampler.dataset.get_wsi_from_reference(items[0]["reference"])._backend)
        return {"levels": levels, "areas": Counter(area.label.value for area in self._areas(whole)), "tiles": tiles}

    @staticmethod
    def _areas(file) -> list:
        areas = file._annotation_parser.parse(file.path)  # not file.open(), which fails for a file without areas
        return [area for area in areas if area.type == "polygon"]

    def _record_reads(self, backend) -> None:
        """Note what is read from the slide file, before any resizing."""
        get_patch = backend.get_patch

        def record(x, y, width, height, level):
            patch = get_patch(x, y, width, height, level)
            self.reads.append([[*map(float, (x, y, width, height)), int(level)], digest(patch)])
            return patch

        backend.get_patch = record

    def read(self, tiles, folder) -> list:
        """Save the images and masks of the tiles; return what was read from the slide for each tile and spacing."""
        reads, keys = [], list(self.settings["spacings"].items())
        for number, tile in enumerate(tiles):
            self.reads.clear()
            if tile is not None:
                for kind, samples in zip(("image", "mask"), self.sampler.batch([self.references[tuple(tile)]])):
                    if set(samples[0]) != set(keys):
                        raise KeyError
                    for index, key in enumerate(keys):
                        (array,) = samples[0][key].values()
                        np.save(Path(folder) / f"{number}_{index}_{kind}.npy", array)
                if len(self.reads) != len(keys):
                    raise RuntimeError
            reads.append(list(self.reads))
        return reads

    def filter(self, folder, count) -> list:
        """For each image in a folder: the result of the filters, and in the new version also `as_old` and `as_new`."""
        spacings, results = self.settings["spacings"], []
        several, options = len(spacings) > 1, dict(self.settings["filters"])
        limits = {key: options.get(key) for key in LIMITS}
        if not several:
            options.update({key: limit["target"] for key, limit in limits.items() if limit})
        for number in range(count):
            tiles = {name: np.load(Path(folder) / f"{number}_{index}_image.npy") for index, name in enumerate(spacings)}
            # What the filters must get. Noted first, because the old version changes the image itself.
            right = [(digest(tiles[name]), *((limits[key] or {}).get(name) for key in LIMITS)) for name in spacings]
            slide = SimpleNamespace(get_data=lambda **_: {**tiles} if several else tiles["target"])
            try:  # as in training, but with a slide that gives the saved tiles
                dataset, used = self._dataset(slide, spacings, **options), []
                dataset._preprocess = self._record(dataset._preprocess, used)
                item = dataset[0]
                found = [self._result(item[name]["img_array"]) for name in spacings]
                if used != right:  # seen here even if the limits reject none of these images
                    found = ["error limits"] * len(spacings)
            except Exception as error:
                found = [f"error {type(error).__name__}"] * len(spacings)
            for name, result in zip(spacings, found):
                tissue, blur = ((limits[key] or {}).get(name) for key in LIMITS)
                results.append([result, *(
                    self._repeat(tiles[name], tissue, blur, change) for change in (True, False) if self.name == "new"
                )])
        return results

    @staticmethod
    def _record(preprocess, used):
        """`preprocess`, and note each image with the limits it gets, in the order of LIMITS."""
        def record(patch, blurriness_threshold=None, tissue_percentage=None):
            used.append((digest(patch), tissue_percentage, blurriness_threshold))
            return preprocess(patch, blurriness_threshold=blurriness_threshold, tissue_percentage=tissue_percentage)
        return record

    def _dataset(self, slide, spacing, **options):
        file, annotation = SimpleNamespace(path=Path("slide"), open=lambda: slide), SimpleNamespace(center=(0, 0))
        return self.tiles_module.Single_WSI_Dataset(file, [annotation], self.settings["tile_size"], spacing, **options)

    @staticmethod
    def _result(tile) -> str:
        return "rejected" if tile is None else digest(tile)

    def _repeat(self, tile, tissue, blur, change) -> str:
        """The filters one at a time; `change`: with 0 changed to 1 after the checks where the old version did this."""
        options = dict(self.settings["filters"])
        filters, mode = options.pop("filters2apply", None), options.get("bluriness_mode")
        for apply, limits, changes in (
            (None, (None, tissue), tissue is not None), (None, (blur, None), blur is not None and mode is not None),
            (filters, (None, None), False),
        ):
            dataset = self._dataset(None, 1.0, filters2apply=apply, bluriness_mode=mode,
                                    constant_pad_value=options.get("constant_pad_value", 230))
            try:
                tile = dataset._preprocess(tile.copy(), *limits)
            except Exception as error:
                return f"error {type(error).__name__}"
            if tile is None:
                break
            tile = np.maximum(tile, 1) if change and changes else tile
        return self._result(tile)

    @staticmethod
    def _items(create, count) -> list:
        """The length of a dataset, None if it cannot be created, and its items."""
        try:
            dataset = create()
        except Exception as error:
            return [None, [failed(type(error).__name__)] * count]
        try:
            length = len(dataset)
        except Exception:
            length = -1  # never right
        items = []
        for number in range(count):
            try:
                items.append(flat(dataset[number]))
            except Exception as error:
                items.append(failed(type(error).__name__))
        return [length, items]

    def hdf5(self, folder, name, count) -> list:
        import albumentations as A

        def create(kind, options):
            options = dict(options)
            if options["transform"] is not None:
                targets = dict.fromkeys(options["transform"], "image")
                options["transform"] = A.Compose([A.HorizontalFlip(p=1)], additional_targets=targets)
            if "merge_labels" in options:
                options["merge_labels"] = {int(old): new for old, new in options["merge_labels"].items()}
            where = {"data_dir": folder, "data_name": name}
            if kind == "Single_H5_Image_Dataset":
                where = {"h5_file": os.path.join(folder, name)}
            return getattr(self.h5_module, kind)(**where, **options)

        return [self._items(lambda: create(kind, options), count) for _, kind, options, _ in hdf5_jobs(self.settings)]

    def features(self, folder, count) -> list:
        """For each of FEATURE_LABELS: the file names in the order of FeatureDatasetHDF5, its length and its items."""
        found = []
        for labels in FEATURE_LABELS:
            dataset = self.h5_module.FeatureDatasetHDF5(
                folder, {"features_target": "features", **labels}, base_label=self.settings["hdf5"].get("base_label", 0)
            )
            names, (length, items) = [Path(path).name for path in dataset.slides], self._items(lambda: dataset, count)
            for number, (name, item) in enumerate(zip(names, items)):  # the item must know its file and number
                named = {"item.slide_name": digest(name), "item.index": digest(number)}
                if {key: item.pop(key, None) for key in named} != named and "item" not in item:
                    items[number] = failed("name")
            found.append([names, length, items])
        return found


def work() -> None:
    """Answer each request line with a line. Everything else that is printed, such as warnings, is thrown away."""
    answers = os.fdopen(os.dup(1), "w")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    os.dup2(nowhere, 2)
    version = None
    for line in sys.stdin:
        name, arguments = json.loads(line)
        try:
            if name == "start":
                version = Version(**arguments)
                answer = {"result": version.code()}
            else:
                answer = {"result": getattr(version, name)(**arguments)}
        except Exception as error:
            answer = {"error": type(error).__name__}
        answers.write(json.dumps(answer) + "\n")
        answers.flush()


class Worker:
    """The process of one version, seen from the parent."""

    def __init__(self, name, python, folders, settings, private):
        self.name, self.python = name, python
        self.environment = {**os.environ, "TMPDIR": str(private)}  # torch leaves a folder there
        self.arguments = {"name": name, "folders": list(map(os.path.abspath, folders)), "settings": settings}
        self.process = None

    def start(self) -> list:
        """Returns the digests of the code."""
        try:
            self.process = subprocess.Popen(
                [self.python, "-I", "-B", os.path.abspath(__file__), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                env=self.environment,
            )
        except OSError:
            raise Problem(f"The Python of the {self.name} version does not start.") from None
        self.send("start", self.arguments)
        answer = self.receive()
        if "error" in answer:
            raise Problem(f"The {self.name} version could not be loaded from the given folders ({answer['error']}).")
        return answer["result"]

    def send(self, name, arguments) -> None:
        try:
            self.process.stdin.write(json.dumps([name, arguments]) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            pass  # receive() reports it

    def receive(self) -> dict:
        line = self.process.stdout.readline()
        return json.loads(line) if line else {"error": "crash"}

    def stop(self) -> None:
        if self.process:
            self.process.kill()
            self.process.wait()


def ask(workers, name, old, new=None) -> list:
    """Ask both versions at the same time."""
    for worker, arguments in zip(workers, (old, new or old)):
        worker.send(name, arguments)
    answers = [worker.receive() for worker in workers]
    errors = [f"{worker.name} {answer['error']}" for worker, answer in zip(workers, answers) if "error" in answer]
    if errors:
        for worker, answer in zip(workers, answers):
            if answer.get("error") == "crash":
                worker.stop()
                worker.start()
        raise SlideFailed(", ".join(errors))
    return [answer["result"] for answer in answers]


class Comparison:
    """Asks both versions, applies the rules and prints numbers."""

    def __init__(self, workers, settings, private, limit):
        self.workers, self.settings, self.private, self.limit = workers, settings, private, limit
        self.off = [check for check in ("filters", "hdf5") if settings[check] is None]
        self.total, self.current = ({check: Counter() for check in CHECKS} for _ in range(2))
        self.label_pixels, self.ignored_pixels, self.filtered = Counter(), Counter(), Counter()
        self.features = private / "features"
        self.features.mkdir()

    def add(self, check, found) -> None:
        self.total[check] += found
        self.current[check] += found

    def report(self, name, text) -> None:
        """Print a line about one part of the comparison, with the differences that were added since the last line."""
        found = [f"{check} {count} {verdict}" for check, verdicts in self.current.items()
                 for verdict, count in sorted(verdicts.items()) if count and verdict != "equal"]
        print("; ".join([f"{name}: {text}", *([", ".join(found)] if found else [])]), flush=True)
        self.current = {check: Counter() for check in CHECKS}

    def part(self, name, compare, *arguments) -> None:
        """Run one part of the comparison; if it fails, the next one still runs."""
        try:
            text = compare(*arguments)
        except Exception as error:
            safe = isinstance(error, (Problem, SlideFailed))
            text = f"failed ({error if safe else f'script {type(error).__name__}'})"
            self.add("slides", Counter(unclear=1))
        self.report(name, text)

    def run(self, slides, annotations) -> int:
        self.report("files", self._files(slides, annotations))
        for number, files in enumerate(self.pairs[:self.limit], 1):
            folder = self.private / "slide"
            folder.mkdir()
            self.part(f"slide {number:02d}", self._slide, f"{number:02d}", *files, folder)
            shutil.rmtree(folder)
        if any(self.features.iterdir()):
            self.part("feature files", self._feature_files)
        return self._summary()

    def _files(self, slides, annotations) -> str:
        try:
            old, new = ask(self.workers, "files", {"slides": slides, "annotations": annotations})
        except SlideFailed as error:
            raise Problem(f"The files could not be listed ({error}).") from None
        self.add("files", compare_files(old[0], new[0], "mask", self.settings["slide_extension"]))
        self.add("files", compare_files(old[1], new[1], "tif", ".geojson"))
        for found in (old, new):
            self.add("pairs", compare_equal(sorted(map(tuple, found[2])), sorted(pair(*found[:2]))))
        self.pairs, self.labels = pair(*new[:2]), set()
        for path in new[1]:
            try:
                self.labels |= {name for name, *_ in features_of(path, self.settings["labels"])}
            except Exception:
                pass  # the slide of this file fails later, and is counted then
        alone = [len(files) - len({files[kind] for files in self.pairs}) for kind, files in enumerate(new[:2])]
        return (f"{len(new[0])} slides, {len(new[1])} annotation files, {len(self.pairs)} pairs, "
                f"{alone[0]} slides and {alone[1]} annotation files without a partner")

    def _slide(self, number, slide, annotation, folder) -> str:
        # Links with numbers as names: each version finds one slide, and no name of a folder matters.
        slides, old_annotations, annotations = (folder / name for name in ("slides", "old_annotations", "annotations"))
        for path in (slides, old_annotations, annotations):
            path.mkdir()
        slide, annotation = Path(slide).absolute(), Path(annotation).absolute()
        (slides / f"{number}{slide.suffix}").symlink_to(slide)
        if slide.with_suffix("").is_dir():  # .mrxs files have a folder with the same name
            (slides / number).symlink_to(slide.with_suffix(""))
        (annotations / f"{number}.geojson").symlink_to(annotation)
        features = features_of(annotation, self.settings["labels"])
        # The old version cannot read a file that has an outline with fewer than three different points.
        kept = [feature for _, _, short, feature in features if not short]
        if len(kept) < len(features):
            (old_annotations / f"{number}.geojson").write_text(json.dumps(kept))
        else:
            old_annotations = annotations
        old, new = ask(self.workers, "open", *(
            {"slides": str(slides), "annotations": str(path)} for path in (old_annotations, annotations)
        ))

        self.add("levels", compare_equal(old["levels"], new["levels"]))
        outlines = outlines_of(features, self.settings["labels"])
        closed = [(label, area) for label, area, unclosed in outlines if unclosed]
        self.add("annotations", compare_annotations(
            *({int(label): count for label, count in version["areas"].items()} for version in (old, new)),
            Counter(label for label, _ in closed),
        ))
        old_tiles, new_tiles = ([tuple(tile) for tile in version["tiles"]] for version in (old, new))
        self.add("tiles", compare_tiles(
            *([tile[:3] for tile in tiles] for tiles in (old_tiles, new_tiles)),
            [tile for label, area in closed for tile in tiles_of(label, area, self.settings)],
        ))

        in_old = set(old_tiles)
        tiles = choose_tiles(new_tiles, in_old, self.settings["tiles_per_slide"], self.settings["seed"])
        if tiles:
            areas = [(label, area) for label, area, _ in outlines]
            self._tiles(tiles, [tile if tile in in_old else None for tile in tiles], areas, *new["levels"][:2], folder)
            if "filters" not in self.off:  # on the same tiles, so small differences from resizing do not matter
                request = {"folder": str(folder / "new"), "count": len(tiles)}
                for image, ((old,), (new, *repeated)) in enumerate(zip(*ask(self.workers, "filter", request))):
                    self.add("filters", compare_filters(old, new, *repeated))
                    self.filtered[image % len(self.settings["spacings"]), new == "rejected"] += 1
            if "hdf5" not in self.off:
                self._hdf5(folder, tiles, number)
        self.add("slides", Counter(equal=1))
        short = len(features) - len(kept)
        left_out = f", {short} outlines with fewer than 3 points" if short else ""
        return f"{len(new_tiles)} tiles, {len(tiles)} read{left_out}"

    def _tiles(self, tiles, tiles_in_old, outlines, ratios, spacings, folder) -> None:
        for name in ("old", "new"):
            (folder / name).mkdir()
        old_reads, new_reads = ask(self.workers, "read", {"tiles": tiles_in_old, "folder": str(folder / "old")},
                                   {"tiles": tiles, "folder": str(folder / "new")})
        size = self.settings["tile_size"]
        for number, tile in enumerate(tiles):
            for index, spacing in enumerate(self.settings["spacings"].values()):
                right = right_read(*tile[:2], spacing, ratios, spacings, size)
                left, top, read_size, _, level = right
                if number == 0:  # the same for all tiles
                    self.add("level ratio", compare_level_ratio(ratios[level], read_size))
                old, new = ({
                    kind: np.load(folder / version / f"{number}_{index}_{kind}.npy") for kind in ("image", "mask")
                } if version == "new" or tiles_in_old[number] else {} for version in ("old", "new"))
                self.add("position", compare_equal(new_reads[number][index][0], right))
                if old:
                    self.add("position", compare_equal(old_reads[number][index][0], right))
                    self.add("reading", compare_equal(old_reads[number][index][1], new_reads[number][index][1]))
                    self.add("pixels", compare_pixels(old["image"], new["image"], resized=read_size != size))
                labels, ignored = draw_mask(outlines, left, top, ratios[level] * read_size / size, size)
                self.add("masks", compare_masks(np.maximum(labels, 0), ignored, old.get("mask"), new["mask"]))
                self.label_pixels.update(dict(zip(*np.unique(labels, return_counts=True))))
                self.ignored_pixels.update(dict(zip(*np.unique(labels[ignored], return_counts=True))))

    def _hdf5(self, folder, tiles, number) -> None:
        """Write the tiles of the new version to a file, and compare what both versions read from it."""
        names, count, size = list(self.settings["spacings"]), len(tiles), self.settings["tile_size"]

        def load(tile, kind):
            return {name: np.load(folder / "new" / f"{tile}_{index}_{kind}.npy") for index, name in enumerate(names)}

        with h5py.File(folder / "tiles.h5", "w") as file:
            for name in names:
                file.create_dataset(f"x_{name}", (count, size, size, 3), np.uint8)
                file.create_dataset(f"y_{name}", (count, size, size), np.uint8)
            for tile in range(count):
                for letter, kind in (("x", "image"), ("y", "mask")):
                    for name, array in load(tile, kind).items():
                        file[f"{letter}_{name}"][tile] = array
            file["labels"] = np.array([tile[2] for tile in tiles], np.int64)
        with h5py.File(self.features / f"{number}.h5", "w") as file:
            means = [load(tile, "image")["target"].mean(axis=(0, 1)) for tile in range(count)]
            file["features"] = np.array(means, np.float32)
            file["labels"] = np.array([tiles[0][2]], np.int64)
            for index, name in enumerate(("coords_x", "coords_y")):
                file[name] = np.array([[tile[index]] for tile in tiles], np.int64)

        old, new = ask(self.workers, "hdf5", {"folder": str(folder), "name": "tiles.h5", "count": count})
        jobs = hdf5_jobs(self.settings)
        for job in range(len(jobs)):
            self.add("hdf5", compare_length(old[job][0], new[job][0], count))
        for tile in range(count):
            images, masks = load(tile, "image"), load(tile, "mask")
            for job, (step, _, _, item) in enumerate(jobs):
                right = flat(item(images, masks, tiles[tile][2])) if item else failed("ValueError")
                self.add("hdf5", compare_item(old[job][1][tile], new[job][1][tile], right, step))

    def _feature_files(self) -> str:
        """FeatureDatasetHDF5 reads one file for each slide. Its items are matched by file name."""
        paths = sorted(self.features.iterdir())
        versions = ask(self.workers, "features", {"folder": str(self.features), "count": len(paths)})
        for labels, (old_order, *old), (new_order, *new) in zip(FEATURE_LABELS, *versions):
            self.add("hdf5", compare_order(old_order, new_order))
            self.add("hdf5", compare_length(old[0], new[0], len(paths)))
            old, new = dict(zip(old_order, old[1])), dict(zip(new_order, new[1]))
            for path in paths:
                with h5py.File(path) as file:
                    coords = np.concatenate([file["coords_x"][...], file["coords_y"][...]], axis=1).astype(np.float32)
                    label = file["labels"][...] - self.settings["hdf5"].get("base_label", 0)
                    right = flat({
                        "features": {"features": file["features"][...]}, "coords": coords,
                        "labels": label if labels else None, "labels_group": None,
                    })
                right = failed("KeyError") if "not_there" in labels.values() else right
                self.add("hdf5", compare_item(old.get(path.name), new.get(path.name), right, "S19"))
        return f"{len(paths)} read"

    def _summary(self) -> int:
        """Look for what was not compared, print the totals and return the exit code."""
        limited = self.limit is not None and self.limit < len(self.pairs)
        print()
        for position, (name, label) in enumerate(self.settings["labels"].items(), 1):
            pixels, ignored = self.label_pixels[label], self.ignored_pixels[label]
            share = f"{ignored / pixels:.1%} of its mask pixels not checked, near an outline or border" if pixels else (
                "not in any mask")
            if name not in self.labels:
                share = "not in any annotation file; is the name right?"
            print(f"label {label} (name {position} in the settings): {share}")
            missing = name not in self.labels or (ignored == pixels and not limited)
            self.add("coverage", Counter(["unclear" if missing else "equal"]))
        for check, found in self.total.items():
            if check not in self.off and not sum(found.values()):
                found["unclear"] += 1

        untested, filters = [], self.settings["filters"]
        if "filters" not in self.off:
            spacings = range(len(self.settings["spacings"]))
            rejected, kept = ([self.filtered[index, which] for index in spacings] for which in (True, False))
            print("filters: images rejected for each spacing: "
                  + ", ".join(f"{no} of {no + yes}" for no, yes in zip(rejected, kept)))
            if any(filters.get(key) for key in LIMITS) and not any(rejected):
                untested.append("no image rejected by the limits")
            if not all(kept):
                untested.append("all images of a spacing rejected")

        print("\n" + f"{'check':<12}" + "".join(f"{verdict:>12}" for verdict in VERDICTS))
        steps, sums = Counter(), Counter()
        for check, found in self.total.items():
            row = Counter()
            for verdict, count in found.items():
                kind, _, step = verdict.partition(" S")
                row[kind] += count
                steps[f"S{step}"] += count if step else 0
            sums += row
            numbers = "".join(f"{row[verdict]:>12}" for verdict in VERDICTS)
            print(f"{check:<12}" + ("  not checked, it is off in the settings" if check in self.off else numbers))
        print("expected differences: " + (", ".join(f"{step} {steps[step]}" for step in sorted(+steps)) or "none"))
        bad = bool(sums["unexpected"] or sums["unclear"])
        missing = [f"{check} not checked" for check in self.off] + ["not all slides"] * limited
        missing += untested
        print("result: " + ("NOT OK" if bad else "no unexpected or unclear differences")
              + (f"; NOT COMPLETE: {', '.join(missing)}" if missing else ""))
        return 1 if bad else 3 if missing else 0


def read_settings(path) -> dict:
    """The settings with the default values. Whatever the comparison could not use is refused here."""
    def need(right, text):
        if not right:
            raise Problem(text)

    try:
        given = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        raise Problem("The settings file cannot be read as JSON.") from None
    try:
        settings = {**DEFAULTS, **given}
        labels, spacings, filters, hdf5 = (settings[key] for key in ("labels", "spacings", "filters", "hdf5"))
        need(set(settings) == set(DEFAULTS), "The settings file has unknown settings, see --help.")
        need(labels and spacings and "target" in spacings,
             'The settings file needs "labels", and "spacings" with a "target".')
        need(all(type(value) is int and 0 <= value <= 255 for value in labels.values()),
             'The numbers in "labels" must be whole numbers from 0 to 255.')
        need(all(type(value) in (int, float) and value > 0 for value in spacings.values()),
             'The values in "spacings" must be numbers above 0.')
        settings["spacings"] = {name: float(value) for name, value in spacings.items()}  # the package requires this
        settings["labels"] = {name.lower(): value for name, value in labels.items()}
        need(len(settings["labels"]) == len(labels), 'The names in "labels" must differ in more than capitals.')
        size, tiles = settings["tile_size"], settings["tiles_per_slide"]
        need(type(size) is int and size >= 21,
             'The setting "tile_size" must be at least 21: the filters of the old version crash on smaller tiles.')
        need(type(tiles) is int and len(labels) <= tiles <= 200,
             'The setting "tiles_per_slide" must be from the number of labels to 200.')
        if filters is not None:
            need(set(filters) <= {*LIMITS, "bluriness_mode", "constant_pad_value", "filters2apply"},
                 'There are unknown settings in "filters", see --help.')
            limits = [filters[key] for key in LIMITS if filters.get(key) is not None]
            need(all(set(limit) == set(spacings) for limit in limits)
                 and all(type(value) in (int, float) for limit in limits for value in limit.values()),
                 "A limit of a filter needs a number for every spacing, and for no other one.")
            blur = filters.get("blurriness_threshold")
            need(len(spacings) > 1 or not blur or type(blur["target"]) is int,
                 'With one spacing, the limit "blurriness_threshold" must be a whole number.')
            apply = filters.get("filters2apply") or {}
            need(set(apply) <= set(FILTERS), 'There are unknown settings in "filters", see --help.')
            need(not any(apply.get(key) for key in CHANGED),
                 'The filters "grays", "remove_microtome_artifacts", "stain_norm" and "tileSize" must be off: they are '
                 "different in the new version by intention.")
            need(limits or any(apply.get(key) for key in SWITCHES),
                 'The setting "filters" has no filter. Use null to leave this check out.')
        if hdf5 is not None:
            need(set(hdf5) <= {"merge_labels", "channels_last", "base_label"},
                 'There are unknown settings in "hdf5", see --help.')
    except (TypeError, ValueError, AttributeError):
        raise Problem("A setting has a wrong type, see --help.") from None
    return settings


def compare(options, private, workers) -> int:
    settings = read_settings(options.settings)
    for folder in (options.slides, options.annotations):
        if not os.path.isdir(folder):
            raise Problem("The folder with slides or the one with annotations was not found.")
    workers += [
        Worker("old", options.old_python, [options.old_code, options.old_he_code], settings, private),
        Worker("new", sys.executable, [options.new_code], settings, private),
    ]
    old, new = [worker.start() for worker in workers]
    if old[0] == new[0]:
        raise Problem("The wsi_data code of both versions is the same.")
    print("code: old {} with he_preprocessing {}, new {} with he_preprocessing {}".format(*old, *new))
    return Comparison(workers, settings, private, options.limit).run(options.slides, options.annotations)


class Parser(argparse.ArgumentParser):
    def error(self, message):  # the message of argparse can contain a path
        raise Problem("The arguments are not right, see --help.")


@contextlib.contextmanager
def private_folder(workers):
    """A new folder that only this user can open. At the end, nothing can interrupt the stopping of the workers and the
    deleting of the folder."""
    def ignore():
        for name in SIGNALS:
            signal.signal(name, signal.SIG_IGN)

    def stop(*_):
        ignore()
        raise KeyboardInterrupt

    for name in SIGNALS:
        if signal.getsignal(name) != signal.SIG_IGN:  # as with nohup
            signal.signal(name, stop)
    given = os.environ.get("TMPDIR")
    if given and not (os.path.isdir(given) and os.access(given, os.W_OK | os.X_OK)):
        raise Problem("The folder in TMPDIR cannot be used.")
    folder = tempfile.mkdtemp(prefix="compare_")
    try:
        if "mask" in folder or "tif" in folder:  # the old version finds no files in such a folder
            raise Problem("The temporary folder has an unlucky name. Try again, or set TMPDIR.")
        yield Path(folder)
    finally:
        ignore()
        for worker in workers:
            worker.stop()
        shutil.rmtree(folder, ignore_errors=True)
        if os.path.exists(folder):
            raise Problem(f"The private folder could not be deleted: delete {os.path.basename(folder)} yourself.")


def main() -> int:
    parser = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old-python", required=True, help="Python of the old version")
    parser.add_argument("--old-code", required=True, help="folder that contains the old wsi_data folder")
    parser.add_argument("--old-he-code", required=True, help="folder that contains the old he_preprocessing folder")
    parser.add_argument("--new-code", default=str(Path(__file__).resolve().parents[1] / "src"),
                        help="folder that contains the new wsi_data folder; default: src of this repository")
    parser.add_argument("--slides", required=True, help="folder with slides")
    parser.add_argument("--annotations", required=True, help="folder with .geojson files")
    parser.add_argument("--settings", required=True, help="JSON file, see above")
    parser.add_argument("--limit", type=int, metavar="N", help="only the first N slides, for a first try")

    workers = []
    try:
        options = parser.parse_args()
        if options.limit is not None and options.limit < 1:
            raise Problem("The arguments are not right, see --help.")
        with private_folder(workers) as private:
            return compare(options, private, workers)
    except Problem as error:
        print(f"stopped: {error}")
    except KeyboardInterrupt:
        print("stopped")
    except Exception as error:  # without a traceback, which would show paths
        print(f"stopped: {type(error).__name__}")
    return 2


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        work()
    else:
        sys.exit(main())

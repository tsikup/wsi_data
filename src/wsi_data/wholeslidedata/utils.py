"""Find slides and annotations, sample tiles with masks from them, and draw annotations on images."""
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
from natsort import natsorted
from PIL import Image, ImageDraw
from sourcelib.associations import associate_files
from sourcelib.collect import NoSourceFilesInFolderError
from sourcelib.file import File
from wholeslidedata.annotation.parser import AnnotationParser
from wholeslidedata.annotation.types import Annotation
from wholeslidedata.data.dataset import WholeSlideDataSet
from wholeslidedata.data.files import WholeSlideAnnotationFile
from wholeslidedata.data.mode import WholeSlideMode
from wholeslidedata.samplers.annotationsampler import OrderedAnnotationSampler
from wholeslidedata.samplers.batchsampler import BatchSampler
from wholeslidedata.samplers.batchshape import BatchShape
from wholeslidedata.samplers.pointsampler import CenterPointSampler
from wsi_data.wholeslidedata.callbacks import AnnotationMaskSampler, MaskedTiledAnnotationCallback
from wsi_data.wholeslidedata.dataset import MultiResWholeSlideDataSet
from wsi_data.wholeslidedata.files import (
    MultiResWholeSlideImageFile,
    MyWholeSlideImageFile,
)

from .parser import QuPathAnnotationParser
from .samplers import (
    BatchOneTimeReferenceSampler,
    MultiResPatchSampler,
    MultiResSampleSampler,
    OrderedLabelOneTimeSampler,
    RandomOneTimeAnnotationSampler,
    SingleResSampleSampler,
)


FILE_TYPES = {
    "mrwsi": MultiResWholeSlideImageFile,
    "wsi": MyWholeSlideImageFile,
    "wsa": WholeSlideAnnotationFile,
}


def _check_slide_type(file_type):
    if file_type not in ("mrwsi", "wsi"):
        raise ValueError(f"file_type must be 'mrwsi' or 'wsi', got {file_type!r}")


def create_batch_sampler(
    slides_dir: Union[str, Path] = None,
    annotations_dir: Union[str, Path] = None,
    image_files: List[Union[str, Path]] = None,
    annotation_files: List[Union[str, Path]] = None,
    slide_extension=".ndpi",
    ann_extension=".geojson",
    file_type: str = "mrwsi",
    tile_size: int = 512,
    stride_overlap_percentage: float = 0.0,
    intersection_percentage: float = 1.0,
    batch_size: int = 1,
    labels: Union[Dict[str, int], None] = None,
    spacing: Union[Dict[str, float], float, None] = None,
    ratio: int = 1,
    random_annotations: bool = False,
    seed=123,
):
    """
    Cut the annotations of many slides into tiles, and make samplers that read the tiles with their masks.

    Slides and annotations belong together if their file names are equal without the extension. Slides without an
    annotation file are left out with a warning. All slides are opened at once.

    Every tile is used once, label by label in alphabetical order. Read the batches until the list is empty:

    ```python
    batch_sampler, reference_sampler, _ = create_batch_sampler("slides", "annotations", slide_extension=".tif")
    while references := reference_sampler.batch():
        images, masks = batch_sampler.batch(references)
        tile = images[0][("target", 0.5)][(512, 512, 3)]
    ```

    :param slides_dir: folder with the slides. Files with "mask" in their name are left out.
    :param annotations_dir: folder with the annotations. Files with "tif" in their name are left out.
    :param image_files: slide file objects (not paths), instead of the folders; needs annotation_files. The folders,
        extensions, stride_overlap_percentage, intersection_percentage and ratio are then not used.
    :param annotation_files: WholeSlideAnnotationFile objects (not paths) for image_files. Each needs a parser that
        cuts the annotations into tiles; otherwise there is one tile at the centre of each annotation.
    :param slide_extension: text that the names of the slides must contain
    :param ann_extension: extension of the annotation files. Only the value ".geojson" works.
    :param file_type: "mrwsi" for spacings with names, "wsi" for one spacing
    :param tile_size: width and height of a tile, in pixels at each spacing
    :param stride_overlap_percentage: part of a tile that overlaps with the next one, from 0 to below 1
    :param intersection_percentage: part of a tile, from 0 to 1, that must lie inside the annotation to keep it
    :param batch_size: number of tiles in a batch
    :param labels: number in the masks for each label; {"tissue": 0, "tumor": 1} by default. Pixels without annotation
        are 0 too. Annotations with other labels are left out. With annotation_files the labels of their parser
        object are used instead. Files without a parser object use the labels given here, by default
        {"tissue": 1, "tumor": 2}.
    :param spacing: µm per pixel: a dictionary by name with "target" for "mrwsi", by default
        {"target": 0.5, "context": 2.0}; a float for "wsi" (1.0, not 1), by default 0.5
    :param ratio: spacing of the tiles divided by the spacing of level 0, for example 2 for 0.5 and 0.25. It sets
        the size of the tiles on the slide, and is the same for all slides.
    :param random_annotations: use the tiles of each label in random order
    :param seed: seed for random_annotations; has no effect without it
    :return: a tuple (batch_sampler, reference_sampler, batch_shape). `reference_sampler.batch()` chooses the next
        tiles, and `batch_sampler.batch(references)` reads them. It returns two object arrays, images and masks, with
        one dictionary {(name, spacing): {(tile_size, tile_size, 3): array}} for each tile; for "wsi" the first key is
        only the spacing. Images are uint8 (tile_size, tile_size, 3), masks uint8 (tile_size, tile_size). To start
        again, create new samplers: with random_annotations, `reset()` does not bring back the used tiles.
    :raises ValueError: if file_type is not "mrwsi" or "wsi"
    :raises TypeError: if image_files has slides that cannot be used with "wsi"
    """
    _check_slide_type(file_type)

    # For annotation files without a parser object. A list gives the numbers 1, 2, ...
    file_labels = ["tissue", "tumor"] if labels is None else labels
    if labels is None:
        labels = dict(tissue=0, tumor=1)

    if spacing is None:
        spacing = dict(target=0.5, context=2.0) if file_type == "mrwsi" else 0.5

    if file_type == "wsi":
        assert isinstance(
            spacing, float
        ), "Only one spacing is allowed for Uniresolution-WSI."

    if image_files is None:
        assert (
            slides_dir is not None and annotations_dir is not None
        ), "If 'image_files' is None then 'slides_dir' and 'annotations_dir' should be provided."
        image_files = whole_slide_files_from_folder_factory(
            slides_dir,
            file_type,
            excludes=[
                "mask",
            ],
            filters=[
                slide_extension,
            ],
            image_backend="openslide",
        )

        if ann_extension == ".geojson":
            parser = QuPathAnnotationParser
        else:
            parser = AnnotationParser
        parser = parser(
            labels=labels,
            callbacks=(
                MaskedTiledAnnotationCallback(
                    tile_size=tile_size,
                    ratio=ratio,
                    overlap=int(tile_size * stride_overlap_percentage),
                    intersection_percentage=intersection_percentage,
                    label_names=list(labels.keys()),
                    full_coverage=True,
                ),
            ),
        )
        annotation_files = whole_slide_files_from_folder_factory(
            annotations_dir,
            "wsa",
            excludes=["tif"],
            filters=[ann_extension],
            annotation_parser=parser,
        )
    else:
        assert annotation_files is not None
        # The slides of wholeslidedata's own WholeSlideImageFile cannot resize a tile to the asked spacing.
        if file_type == "wsi" and not all(
            isinstance(file, (MyWholeSlideImageFile, MultiResWholeSlideImageFile)) for file in image_files
        ):
            raise TypeError("With file_type='wsi', image_files must be MyWholeSlideImageFile objects")

    associations = associate_files(image_files, annotation_files, exact_match=True)

    if file_type == "mrwsi":
        dataset = MultiResWholeSlideDataSet(
            mode="default", associations=associations, labels=file_labels
        )
    else:
        dataset = WholeSlideDataSet(
            mode="default",
            associations=associations,
            labels=file_labels,
            load_images=True,
            copy_path=None,
        )

    batch_ref_sampler = BatchOneTimeReferenceSampler(
        dataset=dataset,
        batch_size=batch_size,
        label_sampler=OrderedLabelOneTimeSampler(
            annotations_per_label=dataset.annotation_counts_per_label, seed=seed
        ),
        annotation_sampler=OrderedAnnotationSampler(
            dataset.annotation_counts_per_label, seed=seed
        )
        if not random_annotations
        else RandomOneTimeAnnotationSampler(dataset.annotation_counts_per_label, seed=seed),
        point_sampler=CenterPointSampler(),
    )

    batch_shape = BatchShape(
        batch_size,
        spacing=[(key, value) for key, value in spacing.items()]
        if file_type == "mrwsi"
        else spacing,
        shape=[[tile_size, tile_size, 3] for _ in spacing]
        if file_type == "mrwsi"
        else [tile_size, tile_size, 3],
        labels=dataset.sample_labels,
    )

    if file_type == "mrwsi":
        sample_sampler = MultiResSampleSampler(
            patch_sampler=MultiResPatchSampler(center=True, relative=False),
            patch_label_sampler=AnnotationMaskSampler(),
            batch_shape=batch_shape,
        )
    else:
        sample_sampler = SingleResSampleSampler(
            patch_sampler=MultiResPatchSampler(center=True, relative=False),
            patch_label_sampler=AnnotationMaskSampler(),
            batch_shape=batch_shape,
        )

    batch_sampler = BatchSampler(dataset=dataset, sampler=sample_sampler)

    return batch_sampler, batch_ref_sampler, batch_shape


def factory_sources_from_paths(
    cls: Union[str, type],
    mode: Union[str, WholeSlideMode],
    paths: List[str],
    filters: List[str],
    excludes: List[str],
    **kwargs,
):
    """
    Files in the order of paths; filters and excludes are texts to look for in the file name.

    :param cls: file class to create for each path, such as MultiResWholeSlideImageFile. It must be the class itself:
        a text such as "mrwsi" does not work here.
    :param mode: mode of the files, such as "default"
    :param paths: paths of the files; repeated ones are used once
    :param filters: keep files with any of these texts in the file name; all if empty
    :param excludes: leave out files with any of these texts in the file name
    :param kwargs: other arguments for the file class, such as image_backend
    :return: list of file objects
    """
    files = []
    for path in dict.fromkeys(map(str, paths)):
        name = Path(path).name
        if any([exclude in name for exclude in excludes]):
            continue
        if filters and not any([filter in name for filter in filters]):
            continue
        files.append(cls(mode=mode, path=path, **kwargs))
    return files


def whole_slide_files_from_folder_factory(
    folder: Union[str, Path],
    file_type: Union[str, type],
    mode: str = "default",
    filters: List[str] = (),
    excludes: List[str] = (),
    recursive=False,
    **kwargs,
):
    """
    Files of a folder, by extension in the order of the class's EXTENSIONS, then in natural order (2 before 10).

    :param folder: folder to search
    :param file_type: "mrwsi", "wsi", "wsa" or a file class
    :param mode: mode of the files, such as "default"
    :param filters: keep files with any of these texts in the file name; all if empty
    :param excludes: leave out files with any of these texts in the file name
    :param recursive: also search the folders inside the folder
    :param kwargs: other arguments for the file class: image_backend for slides, annotation_parser for annotations
    :return: list of file objects
    :raises ValueError: if file_type is not one of these
    :raises NoSourceFilesInFolderError: if no file is found (an error of `sourcelib`)
    """
    class_type = FILE_TYPES.get(file_type) if isinstance(file_type, str) else file_type
    if not (isinstance(class_type, type) and issubclass(class_type, File)):
        raise ValueError(f"file_type must be one of {list(FILE_TYPES)} or a file class, got {file_type!r}")
    all_sources = []
    folder = Path(folder)
    for extension in class_type.EXTENSIONS.keys():
        paths = folder.rglob("*" + extension) if recursive else folder.glob("*" + extension)
        # sorted() first, because natsorted() leaves equal names such as 2 and 02 in the given order
        paths = natsorted(sorted(paths), key=str)
        sources = factory_sources_from_paths(
            class_type, mode, paths, filters, excludes, **kwargs
        )
        all_sources.extend(sources)

    if all_sources == []:
        raise NoSourceFilesInFolderError(class_type, filters, excludes, folder)
    return all_sources


def get_annotation_mask(
    image: Union[Image.Image, np.ndarray],
    annotations: List[Annotation],
    scale=1.0,
    relative_bounds: List[int] = [0, 0],
):
    """
    Draw annotations in white on a black image. Holes are filled too.

    :param image: image that sets the size of the result; its content is not used
    :param annotations: annotations to draw, in pixels of level 0
    :param scale: number of pixels of the image for each pixel of level 0
    :param relative_bounds: position (x, y) of the upper left corner of the image, in pixels of level 0
    :return: a new RGB image (PIL)
    """
    return draw_relative_annotations(
        image,
        annotations,
        scale=scale,
        relative_bounds=relative_bounds,
        outline_color=(255, 255, 255),
        fill_color=(255, 255, 255),
        width=1,
        mask_only=True,
    )


def draw_tiles(
    image: Image.Image,
    annotation_centers: List[List[int]],
    tile_size: int,
    outline_color=(255, 0, 0),
    fill_color=None,
    width=3,
    spacings_ratio=1.0,
    view_scale=1.0,
):
    """
    Draw square tiles on a copy of the image.

    :param image: PIL image or NumPy array
    :param annotation_centers: centres (x, y) of the tiles, for example in pixels of level 0
    :param tile_size: width and height of a tile. It is multiplied by view_scale, but not by spacings_ratio.
    :param outline_color: colour of the lines
    :param fill_color: colour inside the tiles; None leaves them open
    :param width: width of the lines in pixels
    :param spacings_ratio: number to change the centres to the spacing of tile_size, for example 0.5 if the
        centres are in pixels of 0.25 µm and the tiles in pixels of 0.5 µm
    :param view_scale: number of image pixels for each pixel at the spacing of tile_size
    :return: a new PIL image
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    _image = image.copy()
    draw = ImageDraw.Draw(_image)

    tile_size = int(tile_size * view_scale)

    for center in annotation_centers:
        x = int(center[0] * spacings_ratio * view_scale) - tile_size // 2
        y = int(center[1] * spacings_ratio * view_scale) - tile_size // 2
        draw.rectangle(
            [x, y, x + tile_size, y + tile_size],
            outline=outline_color,
            fill=fill_color,
            width=width,
        )

    return _image


def draw_relative_annotations(
    image: Image.Image,
    annotations: List[Annotation],
    use_base_coordinates=False,
    scale=1.0,
    relative_bounds: List[int] = [0, 0],
    plot_mask=False,
    outline_color=(255, 0, 0),
    fill_color=None,
    width=3,
    mask_only=False,
):
    """
    Draw annotations on a copy of the image, or on a black image with `mask_only`.

    :param image: PIL image or NumPy array
    :param annotations: annotations to draw, in pixels of level 0
    :param use_base_coordinates: move every annotation so that its bounding box starts at (0, 0). This cannot be used
        together with plot_mask.
    :param scale: number of pixels of the image for each pixel of level 0
    :param relative_bounds: position (x, y) subtracted from the coordinates before scale, usually the upper left corner
        of the image in pixels of level 0
    :param plot_mask: draw the `mask_coordinates` of tiles from MaskedTiledAnnotationCallback instead of the
        whole tiles. What is already drawn inside their `mask_holes` stays; tiles can also lack `mask_holes`.
        Without plot_mask, holes of annotations are not drawn and are filled too.
    :param outline_color: colour of the lines; not used for points
    :param fill_color: colour inside the outlines, and of points; None leaves outlines open
    :param width: width of the lines in pixels
    :param mask_only: draw on a black RGB image of the same size
    :return: a new PIL image
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    if mask_only:
        _image = Image.new("RGB", image.size)
    else:
        _image = image.copy()

    for annotation in annotations:
        if plot_mask:
            coordinates = annotation.mask_coordinates
        elif use_base_coordinates:
            coordinates = [annotation.base_coordinates]
        else:
            coordinates = [annotation.coordinates]

        if plot_mask and use_base_coordinates:
            coordinates = [coordinates - annotation.bounds[:2]]
        else:
            coordinates = [
                (coord - np.array(relative_bounds)) * scale for coord in coordinates
            ]

        if annotation.type == "point":
            draw = ImageDraw.Draw(_image)
            for coord in coordinates:
                #     ax.scatter(*coord, color=annotation.label.color)
                draw.point(coord, fill=fill_color)
        elif annotation.type == "polygon":
            draw = ImageDraw.Draw(_image)
            no_holes = [[]] * len(coordinates)
            mask_holes = getattr(annotation, "mask_holes", no_holes) if plot_mask else no_holes
            for coord, holes in zip(coordinates, mask_holes, strict=True):
                # ax.plot(*list(zip(*coord)), color=color, linewidth=2)
                xy = [tuple(_xy) for _xy in coord]
                if holes:
                    holes = [
                        [tuple(_xy) for _xy in (hole - np.array(relative_bounds)) * scale]
                        for hole in holes
                    ]
                    if fill_color:
                        before = _image.copy()
                        draw.polygon(xy, fill=fill_color)
                        # Put back what was inside the holes.
                        inside = Image.new("1", _image.size)
                        for hole in holes:
                            ImageDraw.Draw(inside).polygon(hole, fill=1)
                        _image.paste(before, mask=inside)
                    if outline_color or not fill_color:  # without both, Pillow uses its default colour
                        for ring in (xy, *holes):
                            draw.polygon(ring, outline=outline_color or None, width=width)
                    continue
                draw.polygon(
                    xy=xy,
                    outline=outline_color if outline_color else None,
                    fill=fill_color if fill_color else None,
                    width=width,
                )
        else:
            raise ValueError(f"invalid annotation {type(annotation)}")
    # if ax == plt:
    #     plt.axis("equal")
    #     plt.show()
    # else:
    #     ax.axis("equal")
    #     ax.set_title(title)
    return _image


def get_files(
    slides_dir=None,
    annotations_dir=None,
    tile_size=512,
    labels=None,
    stride_overlap_percentage=0.0,
    intersection_percentage=1.0,
    ratio=1,
    file_type="mrwsi",
    slide_extension=".ndpi",
    ann_extension=".geojson",
    tiled=True,
    return_raw_annotation=False,
    segmentation_labels=None,
):
    """
    Find the slides and the annotations of two folders, and cut the annotations into tiles.

    The two lists are sorted by extension, then by file name (2 before 10), but not matched: if an annotation file is
    missing, the same position can hold different slides. Files are opened later, with `file.open()`.

    :param slides_dir: folder with the slides. Files with "mask" in their name are left out. None gives no slides.
    :param annotations_dir: folder with the annotations. Files with "tif" in their name are left out. None gives no
        annotations.
    :param tile_size: width and height of a tile, in pixels at the spacing at which the tiles will be read
    :param labels: number for each label, {"tissue": 1} by default. Annotations with other labels are left out.
    :param stride_overlap_percentage: part of a tile that overlaps with the next one, from 0 to below 1
    :param intersection_percentage: part of a tile, from 0 to 1, that must lie inside the annotation to keep it
    :param ratio: spacing of the tiles divided by the spacing of level 0, for example 2 for 0.5 and 0.25
    :param file_type: "mrwsi" for MultiResWholeSlideImageFile, "wsi" for MyWholeSlideImageFile
    :param slide_extension: text that the names of the slides must contain
    :param ann_extension: extension of the annotation files. Only the value ".geojson" works.
    :param tiled: if False, do not cut the annotations into tiles
    :param return_raw_annotation: also return the annotation files without tiles, with segmentation_labels
    :param segmentation_labels: labels for return_raw_annotation, {"tissue": 1, "tumor": 2} by default
    :return: a tuple (slide files, annotation files), or with return_raw_annotation
        (slide files, annotation files, annotation files without tiles). A list is None if its folder was not given.
    :raises NoSourceFilesInFolderError: if a folder has no matching file (an error of `sourcelib`)
    :raises ValueError: if file_type is wrong and slides_dir is given
    """
    image_files = None
    annotation_files = None
    raw_annotation_files = None

    if slides_dir is not None:
        _check_slide_type(file_type)
        image_files = whole_slide_files_from_folder_factory(
            slides_dir,
            file_type,
            excludes=[
                "mask",
            ],
            filters=[
                slide_extension,
            ],
            image_backend="openslide",
        )

    if annotations_dir is not None:
        if labels is None:
            labels = {"tissue": 1}
        if ann_extension == ".geojson":
            parser = QuPathAnnotationParser
        else:
            parser = AnnotationParser

        _parser = parser(
            labels=labels,
            callbacks=(
                MaskedTiledAnnotationCallback(
                    tile_size=tile_size,
                    label_names=list(labels.keys()),
                    ratio=ratio,
                    overlap=int(tile_size * stride_overlap_percentage),
                    intersection_percentage=intersection_percentage,
                    full_coverage=True,
                ),
            ) if tiled
            else None,
        )
        annotation_files = whole_slide_files_from_folder_factory(
            annotations_dir,
            "wsa",
            excludes=["tif"],
            filters=[ann_extension],
            annotation_parser=_parser,
        )

        if return_raw_annotation:
            if segmentation_labels is None:
                segmentation_labels = {"tissue": 1, "tumor": 2}
            raw_annotation_files = whole_slide_files_from_folder_factory(
                annotations_dir,
                "wsa",
                excludes=["tif"],
                filters=[ann_extension],
                annotation_parser=parser(
                    labels=segmentation_labels,
                    callbacks=None,
                ),
            )

    if return_raw_annotation:
        return image_files, annotation_files, raw_annotation_files
    return image_files, annotation_files


def crop_data(data, output_shape):
    """
    Cut the center out of an image, or out of every image of a batch.

    :param data: H,W or H,W,C; or with one (B,H,W,C) or two (B,N,H,W,C) dimensions before them
    :param output_shape: height and width of the result. If an odd number of pixels
        is cut, one more is cut at the end than at the start.
    :return: the cut array, with the same number of dimensions
    :raises ValueError: if data has fewer than 2 or more than 5 dimensions, or is smaller than output_shape
    """
    first = {2: 0, 3: 0, 4: 1, 5: 2}.get(len(data.shape))
    if first is None:
        raise ValueError(f"crop_data needs 2 to 5 dimensions, got shape {tuple(data.shape)}")
    if len(output_shape) < 2:
        raise ValueError(f"output_shape needs height and width, got {tuple(output_shape)}")
    window = [slice(None)] * first
    for size, target in zip(data.shape[first:], output_shape[:2]):
        if not 0 <= target <= size:
            raise ValueError(f"Cannot crop shape {tuple(data.shape)} to {tuple(output_shape)}")
        start = (size - target) // 2
        window.append(slice(start, start + target))
    return data[tuple(window)]

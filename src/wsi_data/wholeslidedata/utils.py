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
from wholeslidedata.samplers.patchlabelsampler import SegmentationPatchLabelSampler
from wholeslidedata.samplers.pointsampler import CenterPointSampler
from wholeslidedata.interoperability.qupath.parser import QuPathAnnotationParser
from wsi_data.wholeslidedata.callbacks import MaskedTiledAnnotationCallback
from wsi_data.wholeslidedata.dataset import MultiResWholeSlideDataSet
from wsi_data.wholeslidedata.files import (
    MultiResWholeSlideImageFile,
    MyWholeSlideImageFile,
)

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
    _check_slide_type(file_type)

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
            mode="default", associations=associations, labels=list(labels.keys())
        )
    else:
        dataset = WholeSlideDataSet(
            mode="default",
            associations=associations,
            labels=list(labels.keys()),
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
            patch_label_sampler=SegmentationPatchLabelSampler(),
            batch_shape=batch_shape,
        )
    else:
        sample_sampler = SingleResSampleSampler(
            patch_sampler=MultiResPatchSampler(center=True, relative=False),
            patch_label_sampler=SegmentationPatchLabelSampler(),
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
    """Files in the order of paths; filters and excludes are texts to look for in the file name."""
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

    :param file_type: "mrwsi", "wsi", "wsa" or a file class
    :param filters: keep files with any of these texts in the file name; all if empty
    :param excludes: leave out files with any of these texts in the file name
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

    :param plot_mask: draw the `mask_coordinates` of tiles from MaskedTiledAnnotationCallback instead of the
        whole tiles. What is already drawn inside their `mask_holes` stays; tiles can also lack `mask_holes`.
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

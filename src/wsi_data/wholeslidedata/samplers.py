"""
Choose annotations one by one, and read a tile and its mask for each of them. `create_batch_sampler` connects these
classes; use them directly only for another combination.
"""
from typing import Union, Dict

import cv2
from wholeslidedata import WholeSlideAnnotation
from wholeslidedata.samplers.annotationsampler import AnnotationSampler
from wholeslidedata.samplers.batchreferencesampler import BatchReferenceSampler
from wholeslidedata.samplers.batchshape import BatchShape
from wholeslidedata.samplers.labelsampler import LabelSampler
from wholeslidedata.samplers.patchlabelsampler import PatchLabelSampler
from wholeslidedata.samplers.samplesampler import SampleSampler

from .tile import plan_tile_at_level
from .wholeslideimage import MultiResWholeSlideImage
from .files import MultiResWholeSlideImageFile


class MultiResPatchSampler:
    """
    Reads the tiles around one point at several spacings, for a MultiResSampleSampler.

    To read a tile from a slide that is already open, `get_data` of the slide is simpler.
    """

    def __init__(self, center=True, relative=False):
        """
        :param center: True if the point is the centre of the tile, False if it is the upper left corner
        :param relative: False if the point is in pixels of level 0, True if it is in pixels of the level that is read
        """
        self._center = center
        self._relative = relative

    def sample(
        self,
        image: Union[MultiResWholeSlideImage, MultiResWholeSlideImageFile],
        point,
        size,
        pixel_spacings,
    ):
        """
        Read the tiles. A slide given as a file is opened and closed again.

        :param image: an opened slide, or a slide file
        :param point: position (x, y) of the tile
        :param size: (width, height) of every tile, in pixels at its spacing
        :param pixel_spacings: µm per pixel for each name, for example {"target": 0.5, "context": 2.0}
        :return: a tuple of two dictionaries by name: the tiles, as uint8 arrays (height, width, 3), and the
            downsampling of the level that each was read from, compared with level 0
        """
        patch, ratio, _ = self.sample_with_read_sizes(
            image, point, size, pixel_spacings
        )
        return patch, ratio

    def sample_with_read_sizes(self, image, point, size, pixel_spacings):
        """
        As `sample()`, with the same arguments, and also give the size that was read.

        :param image: the opened slide, or its file
        :param point: position (x, y); see `center` and `relative`
        :param size: (width, height) of the tiles, in pixels at each spacing
        :param pixel_spacings: µm per pixel, by name
        :return: a tuple (tiles, sizes): the result of `sample()`, and the (width, height) read from the slide for each
            spacing
        """
        image_opened = isinstance(image, MultiResWholeSlideImage)

        if not image_opened:
            wsi = image.open()
        else:
            wsi = image

        patch = wsi.get_data(
            point[0],
            point[1],
            *size,
            pixel_spacings,
            center=self._center,
            relative=self._relative,
        )
        if not isinstance(patch, dict):  # MyWholeSlideImage returns the tile itself
            patch = {key: patch for key in pixel_spacings}

        ratio = dict()
        read_sizes = dict()
        for key, value in pixel_spacings.items():
            level, rescale = wsi.get_level_from_spacing(value, return_rescaling=True)
            ratio[key] = wsi.get_downsampling_from_level(level)
            plan = plan_tile_at_level(
                *point,
                *size,
                value,
                level,
                rescale,
                spacings=wsi.spacings,
                downsamplings=wsi.downsamplings,
            )
            read_sizes[key] = (plan.read_width, plan.read_height)

        if not image_opened:
            wsi.close()
            wsi = None
            del wsi

        return patch, ratio, read_sizes


class MultiResSampleSampler(SampleSampler):
    """
    Reads the tiles and the masks around one point at several spacings.

    `create_batch_sampler` makes one for `file_type="mrwsi"`. Create it yourself to use `sample_callbacks`.
    """

    def __init__(
        self,
        patch_sampler: MultiResPatchSampler,
        patch_label_sampler: PatchLabelSampler,
        batch_shape: BatchShape,
        sample_callbacks=None,
    ):
        """
        :param patch_sampler: reads the tiles
        :param patch_label_sampler: makes the masks, for example an AnnotationMaskSampler
        :param batch_shape: a BatchShape of `wholeslidedata` with the spacings as pairs (name, µm per pixel), one of
            them named "target", and the shapes (width, height, channels). The shape of "target" is used for all
            spacings.
        :param sample_callbacks: objects called after reading, once for each spacing, with its tile and the dictionary
            of all masks; they return both. They also need a `reset` method.
        """
        self._batch_shape = batch_shape
        self._patch_sampler = patch_sampler
        self._patch_label_sampler = patch_label_sampler
        self._sample_callbacks = sample_callbacks

    def sample(self, wsi: MultiResWholeSlideImage, wsa: WholeSlideAnnotation, point):
        """
        Read the tiles and the masks around one point.

        :param wsi: the opened slide
        :param wsa: its opened annotations
        :param point: centre (x, y) of the tile, in pixels of level 0. The patch sampler must have center=True and
            relative=False; otherwise the masks do not fit the tiles.
        :return: a tuple (tiles, masks) of dictionaries {(name, spacing): {shape: array}}. A tile is a uint8 array
            (height, width, 3), a mask a uint8 array (height, width).
        :raises AssertionError: if no spacing is named "target"
        """
        x_samples = self._init_samples()
        y_samples = self._init_samples()

        spacings = dict()
        names = []
        for key in x_samples:
            name = key[0]
            names.append(name)
            spacing = key[1]
            spacings[name] = spacing

        assert (
            "target" in names
        ), "Your BatchShape instance should contain 'target' shape and spacing."

        patch_shape = list(x_samples[("target", spacings["target"])].keys())[0]

        x_sample, y_sample = self._sample(point, wsi, wsa, patch_shape, spacings)

        for key, value in spacings.items():
            if key in list(x_sample.keys()):
                x_samples[(key, value)][tuple(patch_shape)] = x_sample[key]
            if key in list(y_sample.keys()):
                y_samples[(key, value)][tuple(patch_shape)] = y_sample[key]

        self._reset_sample_callbacks()
        return x_samples, y_samples

    def _sample(
        self,
        point: tuple,
        wsi: MultiResWholeSlideImage,
        wsa: WholeSlideAnnotation,
        patch_shape: Union[tuple, list],
        pixel_spacings: Dict[str, float],
    ):

        size = tuple(patch_shape[:2])
        data, ratio, read_sizes = self._patch_sampler.sample_with_read_sizes(
            wsi, point, size, pixel_spacings
        )

        label = dict()
        for key in pixel_spacings:
            label[key] = self._patch_label_sampler.sample(
                wsa=wsa,
                point=point,
                size=read_sizes[key],
                ratio=ratio[key],
            )
            if read_sizes[key] != size:
                # The tile was read at this size and then rescaled, so the label is too.
                label[key] = cv2.resize(
                    label[key], size, interpolation=cv2.INTER_NEAREST_EXACT
                )

        for key in pixel_spacings:
            data[key], label = self._apply_sample_callbacks(data[key], label)

        del_values = []
        for key in data:
            if not key in pixel_spacings:
                del_values.append(key)
        for key in del_values:
            del data[key]
        return data, label

    def _init_samples(self):
        return {
            tuple(_spacing): {tuple(input_size): [] for input_size in sizes}
            for _spacing, sizes in self._batch_shape.items()
        }

    def _apply_sample_callbacks(self, patch, mask):
        if self._sample_callbacks:
            for callback in self._sample_callbacks:
                patch, mask = callback(patch, mask)

        return patch, mask


class SingleResSampleSampler(MultiResSampleSampler):
    """
    Tiles and labels of one resolution, resized to the asked spacing like those of several resolutions.

    `create_batch_sampler` makes one for `file_type="wsi"`. `sample(wsi, wsa, point)` reads the tile and the mask around
    one point:

    - `wsi`: the opened slide
    - `wsa`: its opened annotations
    - `point`: centre (x, y) of the tile, in pixels of level 0. The patch sampler must have center=True and
      relative=False; otherwise the mask does not fit the tile.
    - It returns a tuple (tiles, masks) of dictionaries {spacing: {shape: array}}. The tile is a uint8 array
      (height, width, 3), the mask a uint8 array (height, width).

    :param batch_shape: a BatchShape of `wholeslidedata` with the spacing as one number in µm per pixel, without a name,
        and the shape (width, height, channels)
    """

    # Keyed by spacing alone, not by (name, spacing).
    sample = SampleSampler.sample
    _init_samples = SampleSampler._init_samples

    def _sample(self, point, wsi, wsa, patch_shape, pixel_spacing):
        patch, label = super()._sample(point, wsi, wsa, patch_shape, {"target": pixel_spacing})
        return patch["target"], label["target"]


class RandomOneTimeAnnotationSampler(AnnotationSampler):
    """
    Chooses the annotations of a label in random order, each only once. `next(sampler)(label)` gives the number of the
    next annotation, or None if all were used.

    `create_batch_sampler` uses it with `random_annotations=True`.
    """

    def __init__(self, counts_per_label, seed):
        """
        :param counts_per_label: number of annotations for each label name
        :param seed: seed of the random order
        """
        super().__init__(counts_per_label=counts_per_label, seed=seed)
        self._counters = {label: 0 for label in self._counts_per_label.keys()}
        self._counts = {
            label: list(range(self._counts_per_label[label]))
            for label in self._counts_per_label.keys()
        }
        self.reset()

    def _next(self, label):
        if not self._counts[label]:
            return None
        annotation_index = self._rng.choice(self._counts[label])
        self._counts[label].remove(annotation_index)
        return annotation_index

    def _reset_label(self, label):
        pass

    def update(self, data):
        """
        Do nothing. The other samplers of `wholeslidedata` have this method too.

        :param data: the last batch; not used
        """
        pass

    def reset(self):
        """
        Start the random numbers again from the seed. Annotations that were used stay used: create a new sampler to use
        them again.
        """
        self.set_seed()


class OrderedLabelOneTimeSampler(LabelSampler):
    """
    Gives the label of each annotation once: all of the first label, then all of the next one, in alphabetical order.
    At the end, `next(sampler)` gives None instead of stopping, so do not use it in a `for` loop.

    `create_batch_sampler` uses it, so that every tile is read once.
    """

    def __init__(self, annotations_per_label: dict[str, int], seed: int = 123):
        """
        :param annotations_per_label: number of annotations for each label name
        :param seed: has no effect, because the order is fixed
        """
        labels = [
            [
                label,
            ]
            * counts
            for label, counts in annotations_per_label.items()
        ]
        labels = [label for sublist in labels for label in sublist]
        super().__init__(labels, seed=seed)
        self._labels_cycle = iter(self._labels)
        self.reset()

    def __len__(self):
        """The number of annotations of all labels together, also after some were used."""
        return len(self._labels)

    def __next__(self):
        """
        Give the label of the next annotation.

        :return: the name of the label, or None if there are no more
        """
        try:
            return next(self._labels_cycle)
        except StopIteration:
            return None

    def reset(self):
        """Start again with the first label."""
        self._labels_cycle = iter(self._labels)

    def update(self, batch):
        """
        Do nothing. The other samplers of `wholeslidedata` have this method too.

        :param batch: the last batch; not used
        """
        pass


class BatchOneTimeReferenceSampler(BatchReferenceSampler):
    """
    Chooses the annotations for each batch, until the label sampler has no more labels.

    `create_batch_sampler` returns one as `reference_sampler`: call `batch` until the list is empty.
    """

    def __init__(
        self, dataset, batch_size, label_sampler, annotation_sampler, point_sampler
    ):
        """
        :param dataset: the slides and annotations, for example a MultiResWholeSlideDataSet
        :param batch_size: number of annotations in a batch
        :param label_sampler: gives the next label, or None at the end, such as OrderedLabelOneTimeSampler
        :param annotation_sampler: chooses an annotation of this label
        :param point_sampler: chooses a point in the annotation, such as its centre
        """

        super(BatchOneTimeReferenceSampler, self).__init__(
            dataset, batch_size, label_sampler, annotation_sampler, point_sampler
        )

    def __len__(self):
        """
        The number of annotations, not of batches. It needs a label sampler that has a length, such as
        OrderedLabelOneTimeSampler.
        """
        try:
            return len(self._label_sampler)
        except AttributeError:
            return None

    def batch(self):
        """
        Choose the next annotations. Nothing is read from the slides here.

        :return: a list of dictionaries with `reference`, which names the file and the annotation, and `point`, the (x,
            y) in pixels of level 0. The last batch can be shorter; after it, the list is empty.
        """
        batch = []
        for _ in range(self._batch_size):
            # get next label
            label = next(self._label_sampler)

            if label is None:
                continue

            # get next index of label
            index = next(self._annotation_sampler)(label)

            # get new sample to samples
            sample = self._dataset.sample_references[label][index]
            
            # get annotation from reference
            annotation = self._dataset.get_annotation_from_reference(sample)

            point = self._point_sampler.sample(annotation)

            # add new sample to samples
            batch.append({"reference": sample, "point": point})

        return batch

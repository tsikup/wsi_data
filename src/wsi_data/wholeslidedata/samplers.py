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
    def __init__(
        self,
        center=True,
        relative=False,
        tissue_percentage=0.5,
        blurriness_threshold=500,
    ):
        self._center = center
        self._relative = relative
        self.tissue_percentage = tissue_percentage
        self.blurriness_threshold = blurriness_threshold

    def sample(
        self,
        image: Union[MultiResWholeSlideImage, MultiResWholeSlideImageFile],
        point,
        size,
        pixel_spacings,
    ):
        patch, ratio, _ = self.sample_with_read_sizes(
            image, point, size, pixel_spacings
        )
        return patch, ratio

    def sample_with_read_sizes(self, image, point, size, pixel_spacings):
        """As sample(), and the (width, height) read from the slide for each spacing."""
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
    def __init__(
        self,
        patch_sampler: MultiResPatchSampler,
        patch_label_sampler: PatchLabelSampler,
        batch_shape: BatchShape,
        sample_callbacks=None,
    ):
        self._batch_shape = batch_shape
        self._patch_sampler = patch_sampler
        self._patch_label_sampler = patch_label_sampler
        self._sample_callbacks = sample_callbacks

    def sample(self, wsi: MultiResWholeSlideImage, wsa: WholeSlideAnnotation, point):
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
            if key == "graph":
                continue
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
            if key != "graph":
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
    """Tiles and labels of one resolution, resized to the asked spacing like those of several resolutions."""

    # Keyed by spacing alone, not by (name, spacing).
    sample = SampleSampler.sample
    _init_samples = SampleSampler._init_samples

    def _sample(self, point, wsi, wsa, patch_shape, pixel_spacing):
        patch, label = super()._sample(point, wsi, wsa, patch_shape, {"target": pixel_spacing})
        return patch["target"], label["target"]


class RandomOneTimeAnnotationSampler(AnnotationSampler):
    def __init__(self, counts_per_label, seed):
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
        pass

    def reset(self):
        self.set_seed()


class OrderedLabelOneTimeSampler(LabelSampler):
    def __init__(self, annotations_per_label: dict[str, int], seed: int = 123):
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
        return len(self._labels)

    def __next__(self):
        try:
            return next(self._labels_cycle)
        except StopIteration:
            return None

    def reset(self):
        self._labels_cycle = iter(self._labels)

    def update(self, batch):
        pass


class BatchOneTimeReferenceSampler(BatchReferenceSampler):
    def __init__(
        self, dataset, batch_size, label_sampler, annotation_sampler, point_sampler
    ):

        super(BatchOneTimeReferenceSampler, self).__init__(
            dataset, batch_size, label_sampler, annotation_sampler, point_sampler
        )

    def __len__(self):
        try:
            return len(self._label_sampler)
        except AttributeError:
            return None

    def batch(self):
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

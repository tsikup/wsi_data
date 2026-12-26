"""Slides and their annotations together, for sampling at several resolutions."""
from sourcelib.associations import Associations
from wholeslidedata.annotation.labels import Labels
from wholeslidedata.data.dataset import WholeSlideDataSet
from wholeslidedata.data.files import WholeSlideAnnotationFile

from .files import MultiResWholeSlideImageFile


class MultiResWholeSlideDataSet(WholeSlideDataSet):
    """
    Opened slides with their annotations. It works like a dictionary: the key is the file name without extension, and
    the value is {"images": {0: slide}, "annotations": {0: annotations}}, with the numbers counting the files of this
    name. `create_batch_sampler` makes one for `file_type="mrwsi"`.

    All files are opened when the dataset is created. The counts, such as `annotation_counts_per_label` and
    `pixels_per_label`, come from the WholeSlideDataSet of `wholeslidedata`.
    """

    def __init__(
        self,
        mode,
        associations: Associations,
        labels: Labels = None,
    ):
        """
        :param mode: mode of the dataset, such as "default"
        :param associations: slide and annotation files that belong together, from `associate_files` of `sourcelib`
        :param labels: labels to read from the annotations. Not used for a file that already has a parser object, which
            has its own labels.
        """
        super().__init__(mode, associations, labels)

    def _open(self, associations, labels):
        data = dict()
        for file_key, associated_files in associations.items():
            data[file_key] = {
                self.__class__.IMAGES_KEY: dict(),
                self.__class__.ANNOTATIONS_KEY: dict(),
            }
            for wsi_index, wsi_file in enumerate(
                associated_files["wsi"]
            ):
                data[file_key][self.__class__.IMAGES_KEY][wsi_index] = self._open_image(
                    wsi_file
                )

            for wsa_index, wsa_file in enumerate(
                associated_files["wsa"]
            ):
                data[file_key][self.__class__.ANNOTATIONS_KEY][
                    wsa_index
                ] = self._open_annotation(wsa_file, labels=labels)
        return data

    def _open_image(self, wsi_file: MultiResWholeSlideImageFile):
        return wsi_file.open()

    def _open_annotation(self, wsa_file: WholeSlideAnnotationFile, labels):
        return wsa_file.open(labels=labels)

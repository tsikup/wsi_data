from sourcelib.associations import Associations
from wholeslidedata.annotation.labels import Labels
from wholeslidedata.data.dataset import WholeSlideDataSet
from wholeslidedata.data.files import WholeSlideAnnotationFile

from .files import MultiResWholeSlideImageFile


class MultiResWholeSlideDataSet(WholeSlideDataSet):
    def __init__(
        self,
        mode,
        associations: Associations,
        labels: Labels = None,
    ):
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

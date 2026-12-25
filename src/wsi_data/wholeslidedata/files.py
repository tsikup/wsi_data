"""Slide files that are found first and opened later."""
from wholeslidedata.data.files import WholeSlideImageFile
from .wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage


class MultiResWholeSlideImageFile(WholeSlideImageFile):
    """
    A slide file that opens as a MultiResWholeSlideImage, to read tiles at several spacings.

    Create it with `(mode, path, image_backend)`, for example ("default", "slides/case1.tif", "openslide"). The backend
    has no usable default. `whole_slide_files_from_folder_factory` and `get_files` make these objects for a folder.
    """

    def open(self):
        """
        Open the slide.

        :return: a MultiResWholeSlideImage
        """
        return MultiResWholeSlideImage(
            self.path,
            self._image_backend,
        )


class MyWholeSlideImageFile(WholeSlideImageFile):
    """
    A slide file that opens as a MyWholeSlideImage, to read tiles at one spacing.

    Create it with `(mode, path, image_backend)`, as a MultiResWholeSlideImageFile.
    """

    def open(self):
        """
        Open the slide.

        :return: a MyWholeSlideImage
        """
        return MyWholeSlideImage(
            self.path,
            self._image_backend,
        )

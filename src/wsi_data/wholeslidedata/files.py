"""Slide files that are found first and opened later."""
from wholeslidedata.data.files import WholeSlideImageFile
from .wholeslideimage import MultiResWholeSlideImage, MyWholeSlideImage


class MultiResWholeSlideImageFile(WholeSlideImageFile):
    """
    A slide file that opens as a MultiResWholeSlideImage, to read tiles at several spacings.

    `whole_slide_files_from_folder_factory` and `get_files` make these objects for a folder.

    :param mode: name of the group that the file belongs to, such as "default" or "training"; it does not change how the
        slide is read
    :param path: path of the slide file. The extension must be one that `wholeslidedata` knows, such as ".tif", ".svs"
        or ".ndpi"; otherwise there is a KeyError.
    :param image_backend: library that reads the slide, such as "openslide", or a backend class of `wholeslidedata`.
        Always give it: without it, `open` fails.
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

    `get_files` makes these objects for a folder with `file_type="wsi"`.

    :param mode: name of the group that the file belongs to, such as "default" or "training"; it does not change how the
        slide is read
    :param path: path of the slide file. The extension must be one that `wholeslidedata` knows, such as ".tif", ".svs"
        or ".ndpi"; otherwise there is a KeyError.
    :param image_backend: library that reads the slide, such as "openslide", or a backend class of `wholeslidedata`.
        Always give it: without it, `open` fails.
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

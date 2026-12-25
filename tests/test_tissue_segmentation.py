"""CNNTissueSegmentor on synthetic images, with random weights or a stand-in for the network."""
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from wsi_data.tissue_segmentation import CNNTissueSegmentor, UNet
from wsi_data.tissue_segmentation.segmentor import _window

ROOT = Path(__file__).resolve().parents[1]
SIZE = 128


def grey(values: np.ndarray) -> np.ndarray:
    """An RGB image without colour, which the contrast step on the hue leaves as it is."""
    return np.repeat(values[..., None], 3, axis=2).astype(np.uint8)


def fixed_weights() -> dict[str, torch.Tensor]:
    """Made-up weights with the layer names and shapes of the trained ones, written out independently of ``UNet``."""
    channels = [3, 16, 32, 64, 128, 256, 512, 1024]
    layers = {}
    for i in range(1, 8):
        layers[f"down_block{i}.conv1"] = (channels[i], channels[i - 1], 3, 3)
        layers[f"down_block{i}.conv2"] = (channels[i], channels[i], 3, 3)
    layers["mid_conv1"] = layers["mid_conv2"] = (1024, 1024, 3, 3)
    for i in range(1, 7):
        skip = channels[7 - i]
        layers[f"up_block{i}.conv1"] = (skip, 3 * skip, 3, 3)
        layers[f"up_block{i}.conv2"] = (skip, skip, 3, 3)
    layers["last_conv1"] = (16, 16, 3, 3)
    layers["last_conv2"] = (2, 16, 1, 1)
    rng = np.random.default_rng(0)
    weights = {}
    for name, shape in layers.items():
        values = rng.standard_normal(shape, dtype=np.float32) * np.sqrt(2 / np.prod(shape[1:]), dtype=np.float32)
        weights[f"{name}.weight"] = torch.from_numpy(values)
        weights[f"{name}.bias"] = torch.from_numpy(rng.standard_normal(shape[0], dtype=np.float32) / 10)
    return weights


def smooth_image() -> np.ndarray:
    y, x = np.mgrid[:150, :180]
    return np.stack([120 + 100 * np.sin(x / 17), 120 + 100 * np.cos(y / 23), (x + 2 * y) / 2], axis=2).astype(np.uint8)


class Brightness(torch.nn.Module):
    """Calls bright pixels tissue, and keeps its input."""

    def forward(self, x):
        self.seen = x
        return torch.stack([torch.zeros_like(x[:, 0]), x[:, 0]], dim=1)


class Position(torch.nn.Module):
    """Scores that depend only on the place in the tile: the row for background, the column for tissue."""

    def forward(self, x):
        rows, columns = torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in x.shape[2:]], indexing="ij")
        return torch.stack([rows, columns]).expand(len(x), -1, -1, -1)


class TestTissueSegmentor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        torch.manual_seed(0)
        cls.weights = UNet().state_dict()
        cls.path = cls.folder / "weights.pth"
        torch.save(cls.weights, cls.path)

    def segmentor(self, model=None, **settings) -> CNNTissueSegmentor:
        settings = {"tile_size": SIZE, "min_object_size": 1, "device": "cpu", **settings}
        segmentor = CNNTissueSegmentor(self.path, **settings)
        if model is not None:
            segmentor.model = model
        return segmentor

    def saved(self, content) -> Path:
        path = self.folder / "other.pth"
        torch.save(content, path)
        return path

    def test_window_values(self) -> None:
        # Squares up to the middle of each slope: 2 * (1/8)^2, 2 * (3/8)^2, 1 - 2 * (3/8)^2, 1 - 2 * (1/8)^2.
        slope = [0.03125, 0.28125, 0.71875, 0.96875]
        np.testing.assert_allclose(_window(8), np.outer(slope + slope[::-1], slope + slope[::-1]))

    def test_every_pixel_has_the_same_total_weight(self) -> None:
        class One(torch.nn.Module):
            def forward(self, x):
                return torch.ones(len(x), 2, *x.shape[2:])

        for shape in ((1, 1), (50, 80), (128, 128), (129, 191), (200, 333)):
            with self.subTest(shape):
                scores = self.segmentor(One())._scores(np.zeros((*shape, 3), np.uint8))
                np.testing.assert_allclose(scores, np.ones((*shape, 2)), atol=1e-6)

    def test_overlapping_tiles_are_blended_by_position(self) -> None:
        shape, step = (150, 211), SIZE // 2
        scores = self.segmentor(Position())._scores(np.zeros((*shape, 3), np.uint8))
        slope = _window(SIZE)[:, step] / _window(SIZE)[:, step].max()
        slope = slope / (slope[0] + slope[step])
        for axis, length in enumerate(shape):
            # Two tiles meet here: one sees the pixel in its first half, the other in its second half.
            first = np.arange(length) % step
            expected = slope[first] * first + slope[first + step] * (first + step)
            shown = np.moveaxis(scores[..., axis], axis, -1)
            np.testing.assert_allclose(shown, np.broadcast_to(expected, shown.shape), rtol=1e-4)

    def test_mask_is_not_moved(self) -> None:
        rng = np.random.default_rng(0)
        for shape in ((1, 1), (50, 80), (129, 191), (200, 333)):
            for batch_size in (1, 5):
                with self.subTest(shape=shape, batch_size=batch_size):
                    image = rng.integers(0, 256, shape)
                    mask = self.segmentor(Brightness(), batch_size=batch_size).predict(grey(image))
                    self.assertEqual(mask.dtype, np.uint8)
                    np.testing.assert_array_equal(mask, image > 127)

    def test_network_input(self) -> None:
        # One tile of the size of the image, in the middle of the padded one.
        image = np.random.default_rng(0).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
        before = image.copy()
        model = Brightness()
        self.segmentor(model).predict(image)
        np.testing.assert_array_equal(image, before)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(hsv[:, :, 0])
        self.assertFalse(np.array_equal(hue, hsv[:, :, 0]))
        expected = cv2.cvtColor(np.dstack([hue, hsv[:, :, 1], hsv[:, :, 2]]), cv2.COLOR_HSV2RGB) / 127.5 - 1
        self.assertEqual(model.seen.shape, (9, 3, SIZE, SIZE))
        np.testing.assert_allclose(model.seen[4].permute(1, 2, 0).numpy(), expected, atol=1e-6)

    def test_scores_of_the_earlier_segmentor(self) -> None:
        # Computed with the segmentor of the rewrite-v1 branch, divided by 4 for its blending weights.
        expected = [
            [-0.6022, -1.9925],
            [-1.0704, -1.1103],
            [-0.6253, 2.3556],
            [-1.7862, 0.3428],
            [-2.9090, 1.4475],
            [-3.0549, 0.7393],
        ]
        segmentor = CNNTissueSegmentor(self.saved(fixed_weights()), tile_size=SIZE, device="cpu")
        scores = segmentor._scores(smooth_image())[::149, ::60]
        # OpenCV rounds a few colours differently on Linux and macOS (by 1), which these random weights amplify.
        np.testing.assert_allclose(scores.reshape(-1, 2), expected, atol=0.1)

    def test_default_settings(self) -> None:
        segmentor = CNNTissueSegmentor(self.path)
        self.assertEqual((segmentor.tile_size, segmentor.batch_size, segmentor.min_object_size), (512, 32, 2500))

    def test_small_pieces_are_removed(self) -> None:
        image = np.zeros((60, 60))
        image[5:10, 5:10] = 255  # 25 pixels
        image[20:24, 20:26] = 255  # 24 pixels
        image[40:44, 40:44] = image[44:48, 44:48] = 255  # 16 pixels each, touching at a corner
        expected = np.zeros((60, 60))
        expected[5:10, 5:10] = 1
        np.testing.assert_array_equal(self.segmentor(Brightness(), min_object_size=25).predict(grey(image)), expected)
        np.testing.assert_array_equal(self.segmentor(Brightness(), min_object_size=16).predict(grey(image)), image > 0)

    def test_weights_with_and_without_training_wrapper(self) -> None:
        image = np.random.default_rng(0).integers(0, 256, (150, 180, 3), dtype=np.uint8)
        expected = self.segmentor()._scores(image)
        self.assertGreater(np.ptp(expected), 0)
        wrapped = {"epoch": 3, "state_dict": {f"module.{name}": value for name, value in self.weights.items()}}
        other = CNNTissueSegmentor(self.saved(wrapped), tile_size=SIZE, device="cpu")
        np.testing.assert_array_equal(other._scores(image), expected)
        self.assertFalse(other.model.training)

    def test_wrong_weights_are_rejected(self) -> None:
        missing = {name: value for name, value in self.weights.items() if name != "last_conv2.bias"}
        for weights in (missing, {**self.weights, "extra": torch.zeros(1)}):
            with self.assertRaisesRegex(RuntimeError, "last_conv2.bias|extra"):
                CNNTissueSegmentor(self.saved(weights))
        with self.assertRaises(FileNotFoundError):
            CNNTissueSegmentor(self.folder / "absent.pth")
        with self.assertRaises(TypeError):
            CNNTissueSegmentor()

    def test_weights_file_cannot_run_code(self) -> None:
        with self.assertRaisesRegex(Exception, "[Ww]eights.only"):
            CNNTissueSegmentor(self.saved({"state_dict": self.weights, "code": Brightness()}))

    def test_wrong_settings_and_images_are_rejected(self) -> None:
        for settings in ({"tile_size": 64}, {"tile_size": 200}, {"tile_size": 0}, {"batch_size": 0}):
            with self.subTest(settings), self.assertRaisesRegex(ValueError, next(iter(settings))):
                self.segmentor(**settings)
        segmentor = self.segmentor(Brightness())
        for image in (
            np.zeros((9, 9), np.uint8),
            np.zeros((9, 9, 4), np.uint8),
            np.zeros((0, 9, 3), np.uint8),
            np.zeros((9, 9, 3), np.float32),
        ):
            with self.subTest(image.shape), self.assertRaisesRegex(ValueError, "uint8 RGB"):
                segmentor.predict(image)

    def test_every_package_folder_is_in_the_wheel(self) -> None:
        listed = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]
        found = {".".join(path.parent.relative_to(ROOT / "src").parts) for path in ROOT.glob("src/**/__init__.py")}
        self.assertEqual(set(listed), found)


if __name__ == "__main__":
    unittest.main()

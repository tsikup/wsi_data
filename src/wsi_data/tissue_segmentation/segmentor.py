"""Tissue mask of a whole slide image, from a trained U-Net."""
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch

from .unet import UNet


def _window(size: int) -> np.ndarray:
    """Blending weights ``(size, size)``, low at the tile edges; tiles with 50% overlap add up to 1."""
    position = 1 - np.abs(2 * np.arange(size) + 1 - size) / size
    weights = np.where(position < 0.5, 2 * position**2, 1 - 2 * (1 - position) ** 2)
    return np.outer(weights, weights).astype(np.float32)


def _to_input(tile: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    # The contrast step changes the hue, not the brightness. The weights expect it, so do not "correct" it.
    hsv = cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = clahe.apply(hsv[..., 0])
    tile = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return (tile.astype(np.float32) / 255 - 0.5).transpose(2, 0, 1) / 0.5


class CNNTissueSegmentor:
    """
    Finds tissue in a small image of a whole slide. Create it once and use it for many slides.

    Give it to `segment_tissue` of a slide, or call `predict` with an image that you read yourself.
    """

    def __init__(
        self,
        weights_path: Union[str, Path],
        tile_size: int = 512,
        batch_size: int = 32,
        min_object_size: int = 2500,
        device: Union[str, torch.device, None] = None,
    ):
        """
        :param weights_path: a state dict of ``UNet``, or a dict with one under "state_dict". Nothing is downloaded.
        :param tile_size: side of the tiles given to the network, which overlap by half; a multiple of 64, from 128.
        :param batch_size: tiles per forward pass
        :param min_object_size: smallest piece of tissue to keep, in pixels of the image
        :param device: CUDA if available, otherwise the CPU, by default
        """
        if tile_size < 128 or tile_size % 64:
            raise ValueError(f"tile_size must be a multiple of 64, and at least 128, got {tile_size}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.tile_size = tile_size
        self.batch_size = batch_size
        self.min_object_size = min_object_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        weights = weights.get("state_dict", weights)
        # nn.DataParallel, used in training, puts "module." before every name.
        weights = {name.removeprefix("module."): value for name, value in weights.items()}
        self.model = UNet()
        self.model.load_state_dict(weights)
        self.model.to(self.device).eval()

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Find the tissue in one image.

        :param image: ``uint8`` RGB image ``(H, W, 3)``, at the resolution the weights were made for
        :return: a ``uint8`` mask ``(H, W)``, 1 for tissue
        :raises ValueError: if the image has another type or shape, or is empty
        """
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or 0 in image.shape:
            raise ValueError(f"Expected a uint8 RGB image (H, W, 3), got {image.dtype} with shape {image.shape}")
        scores = self._scores(image)
        mask = (scores[..., 1] > scores[..., 0]).astype(np.uint8)

        _, pieces, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.min_object_size
        keep[0] = False  # the background
        return keep[pieces].astype(np.uint8)

    @torch.inference_mode()
    def _scores(self, image: np.ndarray) -> np.ndarray:
        """Background and tissue scores ``(H, W, 2)``, blended over the overlapping tiles."""
        size, step = self.tile_size, self.tile_size // 2
        height, width = image.shape[:2]
        # Half a tile on each side, and enough to complete the last tile: four tiles cover every pixel.
        padding = [(step, step + -length % step) for length in (height, width)]
        padded = np.pad(image, (*padding, (0, 0)), mode="reflect")
        corners = [
            (y, x)
            for y in range(0, padded.shape[0] - step, step)
            for x in range(0, padded.shape[1] - step, step)
        ]

        window = _window(size)[..., None]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        scores = np.zeros((*padded.shape[:2], 2), dtype=np.float32)
        for start in range(0, len(corners), self.batch_size):
            batch = corners[start : start + self.batch_size]
            tiles = np.stack([_to_input(padded[y : y + size, x : x + size], clahe) for y, x in batch])
            output = self.model(torch.from_numpy(tiles).to(self.device)).permute(0, 2, 3, 1).cpu().numpy()
            for (y, x), tile_scores in zip(batch, output):
                scores[y : y + size, x : x + size] += tile_scores * window
        return scores[step : step + height, step : step + width]

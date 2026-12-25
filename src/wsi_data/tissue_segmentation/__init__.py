"""Find the tissue on a slide with a trained network."""
from .segmentor import CNNTissueSegmentor
from .unet import UNet

__all__ = ["CNNTissueSegmentor", "UNet"]

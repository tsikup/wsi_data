"""The U-Net of the tissue segmentor.

The attribute names are the keys of the trained weights: renaming one makes existing weight files unreadable.
"""
import torch
from torch import nn


class _DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, down_size: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.InstanceNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.InstanceNorm2d(out_channels)
        self.max_pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.down_size = down_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.down_size:
            x = self.max_pool(x)
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class _UpBlock(nn.Module):
    def __init__(self, skip_channels: int, in_channels: int, out_channels: int):
        super().__init__()
        self.up_sampling = nn.Upsample(scale_factor=2, mode="bilinear")
        self.conv1 = nn.Conv2d(skip_channels + in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.InstanceNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.InstanceNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(p=0.2)

    def forward(self, skip: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self.up_sampling(x), self.dropout(skip)), dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class UNet(nn.Module):
    """Scores for background and tissue, ``(N, 2, H, W)``, from RGB tiles ``(N, 3, H, W)``.

    ``H`` and ``W`` must be multiples of 64, and at least 128. CNNTissueSegmentor creates this network and loads its
    weights; use it directly only to train the weights.
    """

    def __init__(self):
        super().__init__()
        self.down_block1 = _DownBlock(3, 16, down_size=False)
        self.down_block2 = _DownBlock(16, 32)
        self.down_block3 = _DownBlock(32, 64)
        self.down_block4 = _DownBlock(64, 128)
        self.down_block5 = _DownBlock(128, 256)
        self.down_block6 = _DownBlock(256, 512)
        self.down_block7 = _DownBlock(512, 1024)

        self.mid_conv1 = nn.Conv2d(1024, 1024, 3, padding=1)
        self.bn1 = nn.InstanceNorm2d(1024)
        self.mid_conv2 = nn.Conv2d(1024, 1024, 3, padding=1)
        self.bn2 = nn.InstanceNorm2d(1024)

        self.up_block1 = _UpBlock(512, 1024, 512)
        self.up_block2 = _UpBlock(256, 512, 256)
        self.up_block3 = _UpBlock(128, 256, 128)
        self.up_block4 = _UpBlock(64, 128, 64)
        self.up_block5 = _UpBlock(32, 64, 32)
        self.up_block6 = _UpBlock(16, 32, 16)

        self.last_conv1 = nn.Conv2d(16, 16, 3, padding=1)
        self.last_bn = nn.InstanceNorm2d(16)
        self.last_conv2 = nn.Conv2d(16, 2, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the scores for background and tissue, before softmax.

        :param x: RGB tiles (N, 3, H, W) as float32, with values from -1 to 1 in the segmentor
        :return: tensor (N, 2, H, W): channel 0 for background, channel 1 for tissue
        """
        x1 = self.down_block1(x)
        x2 = self.down_block2(x1)
        x3 = self.down_block3(x2)
        x4 = self.down_block4(x3)
        x5 = self.down_block5(x4)
        x6 = self.down_block6(x5)
        x = self.down_block7(x6)
        x = self.relu(self.bn1(self.mid_conv1(x)))
        x = self.relu(self.bn2(self.mid_conv2(x)))
        x = self.up_block1(x6, x)
        x = self.up_block2(x5, x)
        x = self.up_block3(x4, x)
        x = self.up_block4(x3, x)
        x = self.up_block5(x2, x)
        x = self.up_block6(x1, x)
        return self.last_conv2(self.relu(self.last_bn(self.last_conv1(x))))

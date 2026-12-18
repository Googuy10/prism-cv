"""A small convolutional backbone implemented from scratch.

No pretrained models or ``torchvision`` builders are used: every layer is
written explicitly so the network is fully auditable and easy to modify.
"""

from __future__ import annotations

import torch.nn as nn


class ConvNormAct(nn.Module):
    """Conv2d -> BatchNorm2d -> SiLU, the elementary convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """A two-convolution residual unit with a single activation after the sum."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.conv2(self.conv1(x)) + x)


class Stage(nn.Module):
    """One resolution level: an optional strided projection plus residual blocks."""

    def __init__(self, in_channels: int, out_channels: int, blocks: int, stride: int) -> None:
        super().__init__()
        layers = [ConvNormAct(in_channels, out_channels, 3, stride, 1)]
        layers.extend(ResidualBlock(out_channels) for _ in range(blocks))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class ResNetTiny(nn.Module):
    """Compact residual backbone yielding feature maps at stride 4, 8 and 16.

    ``width_mult`` scales every channel count, which makes it easy to trade
    capacity for latency without touching the architecture.
    """

    def __init__(self, in_channels: int = 3, width_mult: float = 1.0) -> None:
        super().__init__()

        def width(channels: int) -> int:
            return max(8, int(channels * width_mult))

        self.stem = ConvNormAct(in_channels, width(32), 3, 2, 1)  # stride 2
        self.stage2 = Stage(width(32), width(64), 1, 1)  # stride 4
        self.stage3 = Stage(width(64), width(128), 2, 2)  # stride 8
        self.stage4 = Stage(width(128), width(256), 2, 2)  # stride 16
        self.out_channels = [width(64), width(128), width(256)]

    def forward(self, x):
        c2 = self.stage2(self.stem(x))
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        return [c2, c3, c4]

"""Six-channel inference network for the MetaHuman RCAN ×4 checkpoint.

Architecture: Zhang et al., Residual Channel Attention Networks (ECCV 2018).
"""
from torch import nn


def _conv(inputs, outputs):
    return nn.Conv2d(inputs, outputs, kernel_size=3, padding=1)


class _ChannelAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_du = nn.Sequential(nn.Conv2d(64, 4, 1), nn.ReLU(), nn.Conv2d(4, 64, 1), nn.Sigmoid())
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return x * self.conv_du(self.pool(x))


class _Residual(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x) + x


def _group():
    blocks = [_Residual(_conv(64, 64), nn.ReLU(), _conv(64, 64), _ChannelAttention()) for _ in range(20)]
    return _Residual(*blocks, _conv(64, 64))


class MaterialRCAN(nn.Module):
    def __init__(self):
        super().__init__()
        # The trained weights include both six-channel normalization transforms.
        self.sub_mean = nn.Conv2d(6, 6, 1)
        self.add_mean = nn.Conv2d(6, 6, 1)
        self.head = nn.Sequential(_conv(6, 64))
        self.body = nn.Sequential(*(_group() for _ in range(10)), _conv(64, 64))
        upsample = nn.Sequential(_conv(64, 256), nn.PixelShuffle(2), _conv(64, 256), nn.PixelShuffle(2))
        self.tail = nn.Sequential(upsample, _conv(64, 6))

    def forward(self, x):
        features = self.head(self.sub_mean(x))
        return self.add_mean(self.tail(self.body(features) + features))

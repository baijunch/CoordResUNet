"""
Coord-style UNet ablations (same depth / channel schedule as CoordResUNet).

v1: plain UNet backbone + standard 3x3 grasp head (no CABottleneck in path, no decoupled head).
v2: backbone with CABottleneck blocks (as CoordResUNet) + standard head.
v3: plain backbone + DecoupledCAHead (CA only inside head branches).
v4: registered as coordnet_ablate_v4 -> CoordResUNet in __init__.py (full model).
"""
import torch.nn as nn
import torch.nn.functional as F

from inference.models.grasp_model import GraspModel
from inference.models.coordnetgrasp import Down, Up, DecoupledCAHead
from .senet.coord_resnet import CABottleneck


class StandardGraspHead(nn.Module):
    """Same output style as SEResUNet: four 3x3 convs on fused decoder features."""

    def __init__(self, in_channels, output_channels, dropout=False, prob=0.0):
        super().__init__()
        self.dropout = dropout
        self.pos_output = nn.Conv2d(in_channels, output_channels, kernel_size=3, padding=1)
        self.cos_output = nn.Conv2d(in_channels, output_channels, kernel_size=3, padding=1)
        self.sin_output = nn.Conv2d(in_channels, output_channels, kernel_size=3, padding=1)
        self.width_output = nn.Conv2d(in_channels, output_channels, kernel_size=3, padding=1)
        self.dropout_pos = nn.Dropout(p=prob)
        self.dropout_cos = nn.Dropout(p=prob)
        self.dropout_sin = nn.Dropout(p=prob)
        self.dropout_wid = nn.Dropout(p=prob)

    def forward(self, x):
        if self.dropout:
            return (
                self.pos_output(self.dropout_pos(x)),
                self.cos_output(self.dropout_cos(x)),
                self.sin_output(self.dropout_sin(x)),
                self.width_output(self.dropout_wid(x)),
            )
        return (
            self.pos_output(x),
            self.cos_output(x),
            self.sin_output(x),
            self.width_output(x),
        )


class CoordResUNetAblationV1(GraspModel):
    """Baseline ResUNet: no Coordinate-Attention blocks, no decoupled head."""

    def __init__(self, input_channels=4, output_channels=1, channel_size=32, dropout=False, prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, channel_size, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(channel_size)
        self.conv2 = nn.Conv2d(channel_size, channel_size * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_size * 2)
        self.conv3 = nn.Conv2d(channel_size * 2, channel_size * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_size * 4)

        self.max_pool1 = Down(128, 256)
        self.max_pool2 = Down(256, 512)

        self.up1 = Up(1024, 256)
        self.up2 = Up(512, 128)
        self.up3 = Up(256, 64)
        self.up4 = Up(128, 32)

        self.head = StandardGraspHead(channel_size, output_channels, dropout=dropout, prob=prob)

    def forward(self, x_in):
        x = F.relu(self.bn1(self.conv1(x_in)))
        x = F.relu(self.bn2(self.conv2(x)))
        x0 = x
        x = F.relu(self.bn3(self.conv3(x)))
        x1 = x

        x = self.max_pool1(x)
        x2 = x
        x = self.max_pool2(x)
        x3 = x

        x = self.up1(x, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return self.head(x)


class CoordResUNetAblationV2(GraspModel):
    """Baseline + CA in encoder/decoder; standard unified head (no decoupled head)."""

    def __init__(self, input_channels=4, output_channels=1, channel_size=32, dropout=False, prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, channel_size, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(channel_size)
        self.conv2 = nn.Conv2d(channel_size, channel_size * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_size * 2)
        self.conv3 = nn.Conv2d(channel_size * 2, channel_size * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_size * 4)

        self.cares2 = CABottleneck(128, 128)
        self.cares3 = CABottleneck(256, 256)
        self.cares4 = CABottleneck(512, 512)

        self.max_pool1 = Down(128, 256)
        self.max_pool2 = Down(256, 512)

        self.up1 = Up(1024, 256)
        self.up2 = Up(512, 128)
        self.up3 = Up(256, 64)
        self.up4 = Up(128, 32)

        self.head = StandardGraspHead(channel_size, output_channels, dropout=dropout, prob=prob)

    def forward(self, x_in):
        x = F.relu(self.bn1(self.conv1(x_in)))
        x = F.relu(self.bn2(self.conv2(x)))
        x0 = x
        x = F.relu(self.bn3(self.conv3(x)))
        x1 = x
        x = self.cares2(x)

        x = self.max_pool1(x)
        x2 = x
        x = self.cares3(x)

        x = self.max_pool2(x)
        x3 = x
        x = self.cares4(x)

        x = self.up1(x, x3)
        x = self.cares3(x)
        x = self.up2(x, x2)
        x = self.cares2(x)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return self.head(x)


class CoordResUNetAblationV3(GraspModel):
    """Decoupled head only: no CABottleneck along the main UNet path (CA remains inside head branches)."""

    def __init__(self, input_channels=4, output_channels=1, channel_size=32, dropout=False, prob=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, channel_size, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(channel_size)
        self.conv2 = nn.Conv2d(channel_size, channel_size * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_size * 2)
        self.conv3 = nn.Conv2d(channel_size * 2, channel_size * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_size * 4)

        self.max_pool1 = Down(128, 256)
        self.max_pool2 = Down(256, 512)

        self.up1 = Up(1024, 256)
        self.up2 = Up(512, 128)
        self.up3 = Up(256, 64)
        self.up4 = Up(128, 32)

        self.decoupled_head = DecoupledCAHead(channel_size, output_channels, prob=prob)

    def forward(self, x_in):
        x = F.relu(self.bn1(self.conv1(x_in)))
        x = F.relu(self.bn2(self.conv2(x)))
        x0 = x
        x = F.relu(self.bn3(self.conv3(x)))
        x1 = x

        x = self.max_pool1(x)
        x2 = x
        x = self.max_pool2(x)
        x3 = x

        x = self.up1(x, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return self.decoupled_head(x)

import torch.nn as nn
import torch.nn.functional as F
import torch
from inference.models.grasp_model import GraspModel
# 确保此路径能找到你的 CABottleneck 定义
from .senet.coord_resnet import CABottleneck

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """下采样：Maxpool + DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """上采样：Upsample + Cat + DoubleConv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels , in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 这里的 pad 是为了防止输入图像尺寸不是 2 的倍数导致的对齐问题
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)



class DecoupledCAHead(nn.Module):
    """
    解耦精炼头：将抓取位置定位与抓取姿态回归解耦。
    创新点：利用独立的 CA 模块分别精炼位置特征和角度特征。
    """
    def __init__(self, in_channels, out_channels, prob=0.0):
        super(DecoupledCAHead, self).__init__()
        
        # 定位分支：专注于中心点(pos)和宽度(width)的空间精度
        self.loc_branch = nn.Sequential(
            CABottleneck(in_channels, in_channels),
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_channels // 2, in_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(p=prob)
        )
        
        # 旋转分支：专注于余弦(cos)和正弦(sin)的方向感知
        self.ang_branch = nn.Sequential(
            CABottleneck(in_channels, in_channels),
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_channels // 2, in_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(p=prob)
        )

        # 最终输出层
        self.pos_out = nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
        self.wid_out = nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
        self.cos_out = nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
        self.sin_out = nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)

    def forward(self, x):
        feat_loc = self.loc_branch(x)
        feat_ang = self.ang_branch(x)
        
        pos = self.pos_out(feat_loc)
        wid = self.wid_out(feat_loc)
        cos = self.cos_out(feat_ang)
        sin = self.sin_out(feat_ang)
        
        return pos, cos, sin, wid

class CoordResUNet(GraspModel):
    def __init__(self, input_channels=4, output_channels=1, channel_size=32, dropout=False, prob=0.0):
        super(CoordResUNet, self).__init__()
        
        # --- Encoder (下采样) ---
        self.conv1 = nn.Conv2d(input_channels, channel_size, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(channel_size)
        self.conv2 = nn.Conv2d(channel_size, channel_size * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_size * 2)
        self.conv3 = nn.Conv2d(channel_size * 2, channel_size * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_size * 4)

        # 核心 CA 模块
        self.cares2 = CABottleneck(128, 128)
        self.cares3 = CABottleneck(256, 256)
        self.cares4 = CABottleneck(512, 512)

        self.max_pool1 = Down(128, 256)
        self.max_pool2 = Down(256, 512)

        # --- Decoder (上采样) ---
        self.up1 = Up(1024, 256) # 512 + 512
        self.up2 = Up(512, 128)  # 256 + 256
        self.up3 = Up(256, 64)   # 128 + 128
        self.up4 = Up(128, 32)   # 64 + 64

        # 🚀 创新点：解耦精炼头 🚀
        self.decoupled_head = DecoupledCAHead(channel_size, output_channels, prob=prob)

    def forward(self, x_in):
        # Encoder 流程
        x = F.relu(self.bn1(self.conv1(x_in)))
        x = F.relu(self.bn2(self.conv2(x)))
        x0 = x # 150x150
        
        x = F.relu(self.bn3(self.conv3(x)))
        x1 = x # 75x75
        x = self.cares2(x)

        x = self.max_pool1(x)
        x2 = x # 37x37
        x = self.cares3(x)

        x = self.max_pool2(x)
        x3 = x # 18x18
        x = self.cares4(x)

        # Decoder 流程
        x = self.up1(x, x3)
        x = self.cares3(x)
        x = self.up2(x, x2)
        x = self.cares2(x)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        
        # 🚀 最终通过解耦头输出 🚀
        return self.decoupled_head(x)

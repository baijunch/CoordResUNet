import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_
from inference.models.grasp_model import GraspModel
from .senet.se_resnet import SEBottleneck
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
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

    
class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels , in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x2 = self.up(x2)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class ParC_operator(nn.Module):
    """
        dim: 模块输入输出的通道数
        type: H / W
        global_kernel_size: 模块输入的宽或高维度
    """
    def __init__(self, dim, type, global_kernel_size, use_pe=True, groups=1):
        super().__init__()
        self.type = type  # H or W
        self.dim = dim
        self.use_pe = use_pe
        self.global_kernel_size = global_kernel_size
        self.kernel_size = (global_kernel_size, 1) if self.type == 'H' else (1, global_kernel_size)
        self.gcc_conv = nn.Conv2d(dim, dim, kernel_size=self.kernel_size, groups=groups)
        if use_pe:
            if self.type=='H':
                self.pe = nn.Parameter(torch.randn(1, dim, self.global_kernel_size, 1))
            elif self.type=='W':
                self.pe = nn.Parameter(torch.randn(1, dim, 1, self.global_kernel_size))
            trunc_normal_(self.pe, std=.02)

    def forward(self, x):
        if self.use_pe:
            x = x + self.pe.expand(1, self.dim, self.global_kernel_size, self.global_kernel_size)

        x_cat = torch.cat((x, x[:, :, :-1, :]), dim=2) if self.type == 'H' else torch.cat((x, x[:, :, :, :-1]), dim=3)
        x = self.gcc_conv(x_cat)

        return x

    
class ParC_block(nn.Module):

    expansion: int = 1

    def __init__(self, inplanes, planes, stride=1, global_kernel_size=14, use_pe=True, downsample=None, groups=1, base_width=64, norm_layer=None):
        super(ParC_block, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = nn.Conv2d(inplanes, width, kernel_size=1, stride=stride, bias=False)
        self.bn1 = norm_layer(width)
        self.parc_H = ParC_operator(width//2, 'H', global_kernel_size, use_pe, groups=groups)
        self.parc_W = ParC_operator(width//2, 'W', global_kernel_size, use_pe, groups=groups)
        self.parc_H1 = ParC_operator(width//2, 'H', global_kernel_size, use_pe, groups=groups)
        self.parc_W1 = ParC_operator(width//2, 'W', global_kernel_size, use_pe, groups=groups)
        self.bn2 = norm_layer(width)
        self.conv3 = nn.Conv2d(width, planes * self.expansion, kernel_size=1, stride=stride, bias=False)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        # print(out.shape)
        out_H, out_W = torch.chunk(out, 2, dim=1)
        out_H, out_W = self.parc_H(out_H), self.parc_W(out_W)
        out_H, out_W = self.parc_H1(out_W), self.parc_W1(out_H)
        out = torch.cat((out_H, out_W), dim=1)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class CAParCUNet(GraspModel):

    def __init__(self, input_channels=4, output_channels=1, channel_size=32, dropout=False, prob=0.0):
        super(CAParCUNet, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, channel_size, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(channel_size)

        self.conv2 = nn.Conv2d(channel_size, channel_size * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_size * 2)

        self.conv3 = nn.Conv2d(channel_size * 2, channel_size * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(channel_size * 4)

        self.parc1 = ParC_block(128, 128, global_kernel_size=75)
        self.parc2 = ParC_block(256, 256, global_kernel_size=37)
        self.parc3 = ParC_block(512, 512, global_kernel_size=18)
        # se
        # self.se1 = SEBottleneck(256, 256)
        # self.se2 = SEBottleneck(128, 128)
        # self.se3 = SEBottleneck(64, 64)
        # ca
        self.ca1 = CABottleneck(256, 256)
        self.ca2 = CABottleneck(128, 128)
        self.ca3 = CABottleneck(64, 64)

        self.max_pool1 = Down(128,256)
        self.max_pool2 = Down(256,512)

        self.up = nn.Upsample(scale_factor=2)
        factor = 2
        self.up1 = Up(1024, 512//factor)
        self.up2 = Up(512, 256//factor)
        self.up3 = Up(256, 128//factor)
        self.up4 = Up(128, 64// factor)

        self.conv6 = nn.ConvTranspose2d(channel_size, channel_size, kernel_size=9, stride=1, padding=4)

        self.pos_output = nn.Conv2d(in_channels=channel_size, out_channels=output_channels, kernel_size=3,padding=1)
        self.cos_output = nn.Conv2d(in_channels=channel_size, out_channels=output_channels, kernel_size=3,padding=1)
        self.sin_output = nn.Conv2d(in_channels=channel_size, out_channels=output_channels, kernel_size=3,padding=1)
        self.width_output = nn.Conv2d(in_channels=channel_size, out_channels=output_channels, kernel_size=3,padding=1)

        self.dropout = dropout
        self.dropout_pos = nn.Dropout(p=prob)
        self.dropout_cos = nn.Dropout(p=prob)
        self.dropout_sin = nn.Dropout(p=prob)
        self.dropout_wid = nn.Dropout(p=prob)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight, gain=1)

    def forward(self, x_in):
        # [1, 4, 300, 300]
        x = F.relu(self.bn1(self.conv1(x_in))) # [1, 32, 300, 300]
        x = F.relu(self.bn2(self.conv2(x))) # [1, 64, 150, 150]
        x0 = x
        x = F.relu(self.bn3(self.conv3(x))) # [1, 128, 75, 75]
        x1 = x

        x = self.parc1(x) # [1, 128, 75, 75]
        
        x = self.max_pool1(x) # [1, 256, 37, 37]
        x2 = x
        x = self.parc2(x)
        x = self.max_pool2(x) # [1, 512, 18, 18]
        x3 = x
        x = self.parc3(x)
        x = self.up1(x, x3) # [1, 256, 36, 36]
        # se
        # x = self.se1(x)
        # x = self.up2(x, x2) # [1, 128, 74, 74]
        #
        # x = self.se2(x)
        # x = self.up3(x,x1) # [1, 64, 150, 150]
        #
        # x = self.se3(x)
        # x = self.up4(x, x0) # [1, 32, 300, 300]
        # ca
        x = self.ca1(x)
        x = self.up2(x, x2)  # [1, 128, 74, 74]

        x = self.ca2(x)
        x = self.up3(x, x1)  # [1, 64, 150, 150]

        x = self.ca3(x)
        x = self.up4(x, x0)  # [1, 32, 300, 300]
        
        if self.dropout:
            pos_output = self.pos_output(self.dropout_pos(x))
            cos_output = self.cos_output(self.dropout_cos(x))
            sin_output = self.sin_output(self.dropout_sin(x))
            width_output = self.width_output(self.dropout_wid(x))
        else:
            pos_output = self.pos_output(x)
            cos_output = self.cos_output(x)
            sin_output = self.sin_output(x)
            width_output = self.width_output(x)

        return pos_output, cos_output, sin_output, width_output

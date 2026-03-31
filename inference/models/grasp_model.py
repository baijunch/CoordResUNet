import torch
import torch.nn as nn
import torch.nn.functional as F


class GraspModel(nn.Module):
    """
    An abstract model for grasp network in a common format.
    """

    def __init__(self):
        super(GraspModel, self).__init__()

    def forward(self, x_in):
        raise NotImplementedError()

    # def compute_loss(self, xc, yc):
    #     y_pos, y_cos, y_sin, y_width = yc
    #     pos_pred, cos_pred, sin_pred, width_pred = self(xc)

    #     p_loss = F.smooth_l1_loss(pos_pred, y_pos)
    #     cos_loss = F.smooth_l1_loss(cos_pred, y_cos)
    #     sin_loss = F.smooth_l1_loss(sin_pred, y_sin)
    #     width_loss = F.smooth_l1_loss(width_pred, y_width)

    #     return {
    #         'loss': p_loss + cos_loss + sin_loss + width_loss,
    #         'losses': {
    #             'p_loss': p_loss,
    #             'cos_loss': cos_loss,
    #             'sin_loss': sin_loss,
    #             'width_loss': width_loss
    #         },
    #         'pred': {
    #             'pos': pos_pred,
    #             'cos': cos_pred,
    #             'sin': sin_pred,
    #             'width': width_pred
    #         }
    #     }
    def compute_loss(self, xc, yc):
        y_pos, y_cos, y_sin, y_width = yc
        pos_pred, cos_pred, sin_pred, width_pred = self(xc)

        # Align model output size to label size when a head predicts lower-resolution maps.
        target_size = y_pos.shape[-2:]
        if pos_pred.shape[-2:] != target_size:
            pos_pred = F.interpolate(pos_pred, size=target_size, mode='bilinear', align_corners=False)
            cos_pred = F.interpolate(cos_pred, size=target_size, mode='bilinear', align_corners=False)
            sin_pred = F.interpolate(sin_pred, size=target_size, mode='bilinear', align_corners=False)
            width_pred = F.interpolate(width_pred, size=target_size, mode='bilinear', align_corners=False)

        # 核心修改点：为不同任务分配权重
        # Grasp-Focal on quality map to handle extreme foreground/background imbalance.
        # y_pos is a soft mask in [0, 1]; use focal BCE-with-logits for stable gradients.
        focal_alpha = 0.25
        focal_gamma = 2.0
        bce = F.binary_cross_entropy_with_logits(pos_pred, y_pos, reduction='none')
        pos_prob = torch.sigmoid(pos_pred)
        pt = y_pos * pos_prob + (1.0 - y_pos) * (1.0 - pos_prob)
        alpha_t = y_pos * focal_alpha + (1.0 - y_pos) * (1.0 - focal_alpha)
        p_loss = (alpha_t * (1.0 - pt).pow(focal_gamma) * bce).mean()
        cos_loss = F.smooth_l1_loss(cos_pred, y_cos)
        sin_loss = F.smooth_l1_loss(sin_pred, y_sin)
        width_loss = F.smooth_l1_loss(width_pred, y_width)

        # DecoupledCAHead separates localization and orientation paths.
        # Keep a stronger localization signal while preserving angle supervision.
        pos_weight = 2.0
        width_weight = 1.5
        angle_weight = 1.0
        total_loss = (
            pos_weight * p_loss
            + angle_weight * cos_loss
            + angle_weight * sin_loss
            + width_weight * width_loss
        )

        return {
            'loss': total_loss,
            'losses': {
                'p_loss': p_loss,
                'cos_loss': cos_loss,
                'sin_loss': sin_loss,
                'width_loss': width_loss
            },
            'pred': {
                'pos': pos_pred,
                'cos': cos_pred,
                'sin': sin_pred,
                'width': width_pred
            }
        }

    def predict(self, xc):
        pos_pred, cos_pred, sin_pred, width_pred = self(xc)
        return {
            'pos': pos_pred,
            'cos': cos_pred,
            'sin': sin_pred,
            'width': width_pred
        }


class ResidualBlock(nn.Module):
    """
    A residual block with dropout option
    """

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)

    def forward(self, x_in):
        x = self.bn1(self.conv1(x_in))
        x = F.relu(x)
        x = self.bn2(self.conv2(x))
        return x + x_in

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraspModel(nn.Module):
    """
    An abstract model for grasp network in a common format.
    """

    def __init__(self):
        super(GraspModel, self).__init__()
        # Overridden by train_network.py via set_loss_options().
        self.use_focal_pos = False
        self.focal_alpha = 0.25
        self.focal_gamma = 2.0
        self.loss_pos_weight = 2.0
        self.loss_width_weight = 1.5
        self.loss_angle_weight = 1.0

    def set_loss_options(
        self,
        use_focal_pos=True,
        focal_alpha=0.25,
        focal_gamma=2.0,
        loss_pos_weight=2.0,
        loss_width_weight=1.5,
        loss_angle_weight=1.0,
    ):
        self.use_focal_pos = bool(use_focal_pos)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.loss_pos_weight = float(loss_pos_weight)
        self.loss_width_weight = float(loss_width_weight)
        self.loss_angle_weight = float(loss_angle_weight)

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

        # Pos map: optional focal BCE (--use-focal-pos) or Smooth L1 (Iter-1-style).
        if self.use_focal_pos:
            fa = self.focal_alpha
            fg = self.focal_gamma
            bce = F.binary_cross_entropy_with_logits(pos_pred, y_pos, reduction='none')
            pos_prob = torch.sigmoid(pos_pred)
            pt = y_pos * pos_prob + (1.0 - y_pos) * (1.0 - pos_prob)
            alpha_t = y_pos * fa + (1.0 - y_pos) * (1.0 - fa)
            p_loss = (alpha_t * (1.0 - pt).pow(fg) * bce).mean()
        else:
            p_loss = F.smooth_l1_loss(pos_pred, y_pos)

        cos_loss = F.smooth_l1_loss(cos_pred, y_cos)
        sin_loss = F.smooth_l1_loss(sin_pred, y_sin)
        width_loss = F.smooth_l1_loss(width_pred, y_width)

        pw = self.loss_pos_weight
        ww = self.loss_width_weight
        aw = self.loss_angle_weight
        total_loss = (
            pw * p_loss
            + aw * cos_loss
            + aw * sin_loss
            + ww * width_loss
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

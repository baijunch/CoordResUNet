import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import argparse
import datetime
import json
import logging
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from diffusers import UNet2DModel, DDPMScheduler
from torch.utils.tensorboard import SummaryWriter

# 解决某些环境下的库冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# --- 导入项目依赖 ---
from hardware.device import get_device
from inference.models.caparc_enconder import CAParC_Encoder
from utils.data import get_dataset
from inference.post_process import post_process_output
from utils.dataset_processing import evaluation


# ==========================================
# 🚀 炼丹神装 1：EMA (指数移动平均) 工具类
# 用于平滑模型权重，防止灾难性震荡
# ==========================================
class EMAModel:
    def __init__(self, model, decay=0.995):
        self.model = copy.deepcopy(model)
        self.model.eval()
        self.decay = decay

    @torch.no_grad()
    def step(self, new_model):
        for ema_param, new_param in zip(self.model.parameters(), new_model.parameters()):
            ema_param.data.mul_(self.decay).add_(new_param.data, alpha=1 - self.decay)


def parse_args():
    parser = argparse.ArgumentParser(description='Train Diffusion Grasping')

    parser.add_argument('--dataset', type=str, default='jacquard')
    parser.add_argument('--dataset-path', type=str, default='E:/SE-ResUNet/SE-ResUNet/cornell/cornell grasp data')
    parser.add_argument('--batch-size', type=int, default=16)

    # 🚨 配合退火策略，训练周期拉长到 200
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--num-workers', type=int, default=8)

    parser.add_argument('--description', type=str, default='Diffusion_Full_EMA_DynamicNorm',
                        help='Training description for folder naming')
    parser.add_argument('--logdir', type=str, default='logs/',
                        help='Log directory')
    parser.add_argument('--split', type=float, default=0.9,
                        help='Fraction of data for training')
    parser.add_argument('--ds-shuffle', action='store_true', default=True,
                        help='Shuffle the dataset')
    parser.add_argument('--random-seed', type=int, default=123,
                        help='Random seed for numpy')
    parser.add_argument('--cpu', dest='force_cpu', action='store_true', default=False,
                        help='Force code to run in CPU mode')
    return parser.parse_args()


def validate_diffusion(encoder, diff_model, noise_scheduler, device, val_data):
    encoder.eval()
    diff_model.eval()

    results = {'correct': 0, 'failed': 0, 'loss': 0.0}
    ld = len(val_data)

    with torch.no_grad():
        for x, y, didx, rot, zoom in val_data:
            xc = x.to(device)
            bs = xc.shape[0]

            pos_gt = y[0].to(device)
            cos_gt = y[1].to(device)
            sin_gt = y[2].to(device)
            width_gt = y[3].to(device)

            # 前向 MSE 监控
            pos_norm = pos_gt * 2.0 - 1.0
            cos_norm = cos_gt
            sin_norm = sin_gt
            width_norm = (width_gt / 150.0) * 2.0 - 1.0
            grasp_gt = torch.cat([pos_norm, cos_norm, sin_norm, width_norm], dim=1)
            grasp_gt_small = F.interpolate(grasp_gt, size=(64, 64), mode='bilinear')

            features = encoder(xc)
            noise = torch.randn_like(grasp_gt_small).to(device)
            timesteps = torch.randint(0, 1000, (bs,), device=device).long()
            noisy_image = noise_scheduler.add_noise(grasp_gt_small, noise, timesteps)

            model_input = torch.cat([noisy_image, features], dim=1)
            noise_pred = diff_model(model_input, timesteps).sample

            val_loss = F.mse_loss(noise_pred, noise)
            results['loss'] += val_loss.item() / ld

            # 逆向采样 50 步 (加速验证)
            latents = torch.randn((bs, 4, 64, 64), device=device)
            noise_scheduler.set_timesteps(50)
            for t in noise_scheduler.timesteps:
                latent_model_input = torch.cat([latents, features], dim=1)
                noise_pred_sample = diff_model(latent_model_input, t).sample
                latents = noise_scheduler.step(noise_pred_sample, t, latents).prev_sample

            pred_full = F.interpolate(latents, size=(300, 300), mode='bilinear')

            # ==========================================
            # 🚀 采用动态 min-max 归一化 (相对物理映射)
            # ==========================================
            pos_raw = pred_full[:, 0:1, :, :]
            cos_raw = pred_full[:, 1:2, :, :]
            sin_raw = pred_full[:, 2:3, :, :]
            width_raw = pred_full[:, 3:4, :, :]

            # 约束 1: 概率图动态归一化 (强行拉高抓取点的置信度)
            pos_pred = (pos_raw - pos_raw.min()) / (pos_raw.max() - pos_raw.min() + 1e-8)
            # 保留底线防乱抓
            pos_pred[pos_pred < 0.2] = 0.0

            # 约束 2: 角度 L2 流形投影
            angle_norm = torch.sqrt(cos_raw ** 2 + sin_raw ** 2 + 1e-8)
            cos_pred = cos_raw / angle_norm
            sin_pred = sin_raw / angle_norm

            # 约束 3: 夹爪宽度归一化
            width_pred = (width_raw - width_raw.min()) / (width_raw.max() - width_raw.min() + 1e-8)
            width_pred = torch.clamp(width_pred, 0.0, 1.0)
            # ==========================================

            q_img, ang_img, width_img = post_process_output(pos_pred, cos_pred, sin_pred, width_pred)
            s = evaluation.calculate_iou_match(q_img, ang_img,
                                               val_data.dataset.get_gtbb(didx, rot, zoom),
                                               no_grasps=1, grasp_width=width_img)
            if s:
                results['correct'] += 1
            else:
                results['failed'] += 1

    return results


def run():
    args = parse_args()

    dt = datetime.datetime.now().strftime('%y%m%d_%H%M')
    net_desc = '{}_{}'.format(dt, '_'.join(args.description.split()))
    save_folder = os.path.join(args.logdir, net_desc)
    os.makedirs(save_folder, exist_ok=True)

    tb = SummaryWriter(save_folder)

    params_path = os.path.join(save_folder, 'commandline_args.json')
    with open(params_path, 'w') as f:
        json.dump(vars(args), f, indent=4)

    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        filename=os.path.join(save_folder, 'log.log'),
        format='[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

    device = get_device(args.force_cpu)

    logging.info('Loading {} Dataset...'.format(args.dataset.title()))
    Dataset = get_dataset(args.dataset)
    dataset = Dataset(args.dataset_path, ds_rotate=0.0, random_rotate=True, random_zoom=True, include_depth=1,
                      include_rgb=1)

    indices = list(range(dataset.length))
    split = int(np.floor(args.split * dataset.length))
    if args.ds_shuffle:
        np.random.seed(args.random_seed)
        np.random.shuffle(indices)
    train_indices, val_indices = indices[:split], indices[split:]

    logging.info('Training size: {}'.format(len(train_indices)))
    logging.info('Validation size: {}'.format(len(val_indices)))

    train_sampler = torch.utils.data.sampler.SubsetRandomSampler(train_indices)
    val_sampler = torch.utils.data.sampler.SubsetRandomSampler(val_indices)

    train_data = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                                             sampler=train_sampler)
    val_data = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=args.num_workers, sampler=val_sampler)

    logging.info('Done Loading Data')

    logging.info('Initializing Models...')
    encoder = CAParC_Encoder(input_channels=4, channel_size=32).to(device)
    diff_model = UNet2DModel(
        sample_size=64, in_channels=4 + 128, out_channels=4,
        layers_per_block=2, block_out_channels=(64, 128, 256),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    ).to(device)

    # 🚀 炼丹神装 2：Cosine 余弦加噪调度
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule='squaredcos_cap_v2')
    optimizer = AdamW(list(encoder.parameters()) + list(diff_model.parameters()), lr=args.lr)

    # 🚀 炼丹神装 3：余弦退火学习率
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 初始化 EMA 模型
    ema_diff_model = EMAModel(diff_model, decay=0.995)
    ema_encoder = EMAModel(encoder, decay=0.995)

    with open(os.path.join(save_folder, 'arch.txt'), 'w') as f:
        f.write("=== Encoder Architecture ===\n")
        f.write(str(encoder) + "\n\n")
        f.write("=== Diffusion U-Net Architecture ===\n")
        f.write(str(diff_model) + "\n")

    best_iou = 0.0
    for epoch in range(args.epochs):
        logging.info('Beginning Epoch {:02d} | LR: {:.6f}'.format(epoch, optimizer.param_groups[0]['lr']))
        encoder.train()
        diff_model.train()
        train_loss = 0.0

        for step, (x, y, _, _, _) in enumerate(train_data):
            rgbd_input = x.to(device)

            pos_gt = y[0].to(device)
            cos_gt = y[1].to(device)
            sin_gt = y[2].to(device)
            width_gt = y[3].to(device)

            pos_norm = pos_gt * 2.0 - 1.0
            cos_norm = cos_gt
            sin_norm = sin_gt
            width_norm = (width_gt / 150.0) * 2.0 - 1.0
            grasp_gt = torch.cat([pos_norm, cos_norm, sin_norm, width_norm], dim=1)

            features = encoder(rgbd_input)
            grasp_gt_small = F.interpolate(grasp_gt, size=(64, 64), mode='bilinear')

            noise = torch.randn_like(grasp_gt_small).to(device)
            bs = rgbd_input.shape[0]
            timesteps = torch.randint(0, 1000, (bs,), device=device).long()

            noisy_image = noise_scheduler.add_noise(grasp_gt_small, noise, timesteps)
            model_input = torch.cat([noisy_image, features], dim=1)

            noise_pred = diff_model(model_input, timesteps).sample

            # ==========================================
            # 🚀 损失函数：空间掩膜 + 通道加权
            # ==========================================
            # 1. 抓取质量掩膜，聚焦物体区域
            pos_gt_mask = F.interpolate(pos_gt, size=(64, 64), mode='bilinear')
            weight_mask = (pos_gt_mask * 5.0) + 1.0

            # 2. 原始 MSE 损失
            loss_raw = F.mse_loss(noise_pred, noise, reduction='none')

            # 2.5. 🚀 diffusion timestep reweighting (p2 / SNR weighting)
            # Focus learning on mid/late timesteps where reconstruction is harder.
            alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
            alpha_t = alphas_cumprod[timesteps].view(bs, 1, 1, 1)
            snr = alpha_t / (1.0 - alpha_t + 1e-8)
            p2_gamma = 1.0
            p2_weight = (snr + 1.0).pow(-p2_gamma)

            # 3. 通道加权 (重点惩罚角度和宽度)
            channel_weights = torch.tensor([1.0, 2.0, 2.0, 1.5]).view(1, 4, 1, 1).to(device)

            # 4. 组合惩罚
            loss = (loss_raw * p2_weight * weight_mask.expand_as(loss_raw) * channel_weights).mean()
            # ==========================================

            # 🚀 反向传播与优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 🚀 更新平滑权重
            ema_diff_model.step(diff_model)
            ema_encoder.step(encoder)

            train_loss += loss.item()

            if step % 50 == 0:
                logging.info('Epoch: {}, Step: {}, Loss: {:0.4f}'.format(epoch, step, loss.item()))

        # 学习率平滑衰减
        lr_scheduler.step()

        avg_train_loss = train_loss / len(train_data)
        tb.add_scalar('loss/train_loss', avg_train_loss, epoch)

        # 🚨 使用平滑后的 EMA 模型进行验证！
        logging.info('Validating (using EMA weights)...')
        val_results = validate_diffusion(ema_encoder.model, ema_diff_model.model, noise_scheduler, device, val_data)

        total_val = val_results['correct'] + val_results['failed']
        iou = val_results['correct'] / total_val if total_val > 0 else 0

        logging.info('Validation Result: %d/%d = %f' % (val_results['correct'], total_val, iou))
        logging.info('Validation Loss: %f' % val_results['loss'])

        tb.add_scalar('loss/val_loss', val_results['loss'], epoch)
        tb.add_scalar('loss/IOU', iou, epoch)

        # 保存权重
        save_name = 'epoch_%02d_iou_%0.2f.pth' % (epoch, iou)
        torch.save({
            'encoder': ema_encoder.model,
            'diff_model': ema_diff_model.model
        }, os.path.join(save_folder, save_name))

        if iou > best_iou:
            best_iou = iou

    tb.close()


if __name__ == '__main__':
    run()
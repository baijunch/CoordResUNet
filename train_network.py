import argparse
import datetime
import json
import logging
import os
import shutil
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import types
from PIL import Image as PILImage

import cv2
import numpy as np
import tensorboardX
import torch
import torch.optim as optim
import torch.utils.data
from torchsummary import summary

# Compatibility for older code expecting deprecated numpy aliases.
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]

from hardware.device import get_device
from inference.models import get_network
from inference.models.grasp_model import GraspModel
from utils.data import get_dataset
from utils.visualisation.gridshow import gridshow


class _LineBufferedFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        try:
            self.flush()
        except Exception:
            pass

try:
    from inference.post_process import post_process_output
except Exception:
    # Fallback when skimage binary wheels are incompatible with the current numpy build.
    def _gaussian_blur_np(img, sigma):
        img = np.asarray(img, dtype=np.float32)
        k = max(3, int(2 * round(3 * sigma) + 1))
        if k % 2 == 0:
            k += 1
        return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)

    def post_process_output(q_img, cos_img, sin_img, width_img):
        q_img = q_img.cpu().numpy().squeeze()
        ang_img = (torch.atan2(sin_img, cos_img) / 2.0).cpu().numpy().squeeze()
        width_img = width_img.cpu().numpy().squeeze() * 150.0

        q_img = _gaussian_blur_np(q_img, 2.0)
        ang_img = _gaussian_blur_np(ang_img, 2.0)
        width_img = _gaussian_blur_np(width_img, 1.0)
        return q_img, ang_img, width_img


def _install_skimage_shim():
    skimage_mod = types.ModuleType("skimage")
    filters_mod = types.ModuleType("skimage.filters")
    draw_mod = types.ModuleType("skimage.draw")
    feature_mod = types.ModuleType("skimage.feature")
    transform_mod = types.ModuleType("skimage.transform")

    def gaussian(image, sigma=1.0, preserve_range=True):
        img = np.asarray(image, dtype=np.float32)
        k = max(3, int(2 * round(3 * sigma) + 1))
        if k % 2 == 0:
            k += 1
        return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)

    def polygon(r, c, shape=None):
        rr = np.asarray(r, dtype=np.float32)
        cc = np.asarray(c, dtype=np.float32)
        if shape is None:
            h = int(np.ceil(rr.max() + 1))
            w = int(np.ceil(cc.max() + 1))
        else:
            h, w = int(shape[0]), int(shape[1])
        h = max(h, 1)
        w = max(w, 1)
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.stack([cc, rr], axis=1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        return np.where(mask > 0)

    def peak_local_max(image, min_distance=1, threshold_abs=0.0, num_peaks=np.inf):
        img = np.asarray(image, dtype=np.float32)
        if img.ndim != 2:
            img = np.squeeze(img)
        if img.ndim != 2:
            raise ValueError("peak_local_max expects a 2D image")
        k = max(1, int(min_distance) * 2 + 1)
        kernel = np.ones((k, k), dtype=np.uint8)
        local_max = cv2.dilate(img, kernel)
        mask = (img >= threshold_abs) & (img == local_max)
        coords = np.argwhere(mask)
        if coords.size == 0:
            return np.zeros((0, 2), dtype=np.int64)
        scores = img[coords[:, 0], coords[:, 1]]
        order = np.argsort(-scores)
        coords = coords[order]
        if num_peaks is not None and np.isfinite(num_peaks):
            coords = coords[: int(num_peaks)]
        return coords.astype(np.int64)

    def resize(image, output_shape, preserve_range=True, mode='reflect'):
        img = np.asarray(image)
        out_h = int(output_shape[0])
        out_w = int(output_shape[1])
        if img.ndim == 2:
            out = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        else:
            out = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            if len(output_shape) == 3 and out.ndim == 2:
                out = out.reshape((out_h, out_w, output_shape[2]))
        return out

    def rotate(image, angle, center=None, mode='symmetric', preserve_range=True):
        img = np.asarray(image)
        h, w = img.shape[:2]
        if center is None:
            center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        border_mode = cv2.BORDER_REFLECT_101 if mode == 'symmetric' else cv2.BORDER_REFLECT
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border_mode)

    filters_mod.gaussian = gaussian
    draw_mod.polygon = polygon
    feature_mod.peak_local_max = peak_local_max
    transform_mod.resize = resize
    transform_mod.rotate = rotate

    skimage_mod.filters = filters_mod
    skimage_mod.draw = draw_mod
    skimage_mod.feature = feature_mod
    skimage_mod.transform = transform_mod

    sys.modules["skimage"] = skimage_mod
    sys.modules["skimage.filters"] = filters_mod
    sys.modules["skimage.draw"] = draw_mod
    sys.modules["skimage.feature"] = feature_mod
    sys.modules["skimage.transform"] = transform_mod


def _install_imageio_shim():
    imageio_mod = types.ModuleType("imageio")

    def imread(uri, format=None, **kwargs):
        with PILImage.open(uri) as img:
            return np.array(img)

    imageio_mod.imread = imread
    sys.modules["imageio"] = imageio_mod


try:
    from utils.dataset_processing import evaluation
except Exception:
    _install_skimage_shim()
    from utils.dataset_processing import evaluation


class _ModelEMA:
    """Exponential moving average of trainable parameters (validation / export use shadow weights)."""

    def __init__(self, model, decay: float):
        if not (0.0 < decay < 1.0):
            raise ValueError('ema_decay must be in (0, 1), got %s' % decay)
        self.decay = float(decay)
        self.shadow = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self._backup = {}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_shadow(self, model):
        self._backup.clear()
        for name, p in model.named_parameters():
            if name not in self.shadow:
                continue
            self._backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model):
        for name, p in model.named_parameters():
            if name in self._backup:
                p.data.copy_(self._backup[name])
        self._backup.clear()


def parse_args():
    parser = argparse.ArgumentParser(description='Train network')

    # Network
    parser.add_argument('--network', type=str, default='coordnet',
                        help='Network name in inference/models')
    parser.add_argument('--use-depth', type=int, default=1,
                        help='Use Depth image for training (1/0)')
    parser.add_argument('--use-rgb', type=int, default=1,
                        help='Use RGB image for training (1/0)')
    parser.add_argument('--use-dropout', type=int, default=1,
                        help='Use dropout for training (1/0)')
    parser.add_argument('--dropout-prob', type=float, default=0.1,
                        help='Dropout prob for training (0-1)')
    parser.add_argument('--channel-size', type=int, default=32,
                        help='Internal channel size for the network')
    parser.add_argument(
        '--weights',
        type=str,
        default='',
        help='Path to a full-model .pth (torch.save(net)) to fine-tune; skips random init.',
    )

    # Datasets
    parser.add_argument('--dataset', type=str,default='cornell',
                        help='Dataset Name ("cornell" or "jacquard")')
    parser.add_argument('--dataset-path', type=str,default='E:/SE-ResUNet/SE-ResUNet/dataset/dataset_cornell1',
                        help='Path to dataset')
    parser.add_argument('--split', type=float, default=0.9,
                        help='Fraction of data for training (remainder is validation)')
    parser.add_argument('--ds-shuffle', action='store_true', default=False,
                        help='Shuffle the dataset')
    parser.add_argument('--ds-rotate', type=float, default=0.0,
                        help='Shift the start point of the dataset to use a different test/train split')
    parser.add_argument('--num-workers', type=int, default=16,
                        help='Dataset workers')

    # Training
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Training epochs')
    parser.add_argument('--batches-per-epoch', type=int, default=1000,
                        help='Batches per Epoch')
    parser.add_argument('--optim', type=str, default='adamw',
                        help='Optimizer for training. (adamw, adam or sgd)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay for optimizers that support it')

    # Loss (GraspModel pos branch + multi-task weights; only used when network subclasses GraspModel).
    focal_grp = parser.add_mutually_exclusive_group()
    focal_grp.add_argument(
        '--use-focal-pos',
        dest='use_focal_pos',
        action='store_true',
        help='Train pos map with focal BCE-with-logits (soft y_pos).',
    )
    focal_grp.add_argument(
        '--no-use-focal-pos',
        dest='use_focal_pos',
        action='store_false',
        help='Train pos map with Smooth L1 (Iter-1-style).',
    )
    parser.set_defaults(use_focal_pos=False)
    parser.add_argument('--focal-alpha', type=float, default=0.25,
                        help='Focal loss alpha (foreground balance) when --use-focal-pos.')
    parser.add_argument('--focal-gamma', type=float, default=2.0,
                        help='Focal focusing parameter when --use-focal-pos.')
    parser.add_argument('--loss-pos-weight', type=float, default=2.0,
                        help='Multiplier for pos / focal term in total loss.')
    parser.add_argument('--loss-width-weight', type=float, default=1.5,
                        help='Multiplier for width (smooth L1) term.')
    parser.add_argument('--loss-angle-weight', type=float, default=1.0,
                        help='Multiplier for cos and sin (smooth L1) terms.')

    parser.add_argument(
        '--save-clean-val-per-sample',
        action='store_true',
        default=False,
        help='If set, write clean-val per-sample success JSON each epoch under <run>/clean_val_per_sample/.',
    )

    # Logging etc.
    parser.add_argument('--description', type=str, default='',
                        help='Training description')
    parser.add_argument('--logdir', type=str, default='logs/',
                        help='Log directory')
    parser.add_argument('--vis', action='store_true',
                        help='Visualise the training process')
    parser.add_argument('--cpu', dest='force_cpu', action='store_true', default=False,
                        help='Force code to run in CPU mode')
    parser.add_argument('--random-seed', type=int, default=123,
                        help='Random seed for numpy')
    parser.add_argument(
        '--save-epoch-checkpoints',
        action='store_true',
        default=False,
        help='If set, save a full checkpoint every epoch (large). Otherwise only best_model.pth is updated.',
    )
    parser.add_argument(
        '--export-checkpoint-dir',
        type=str,
        default='',
        help='Optional directory (e.g. UNC path on Server 2) to copy best_model.pth when validation IoU improves.',
    )
    parser.add_argument(
        '--ema-decay',
        type=float,
        default=0.0,
        help='If in (0,1), maintain EMA of trainable weights; validate and save best_model with EMA weights.',
    )
    parser.add_argument(
        '--target-val-correct',
        type=int,
        default=0,
        help='If > 0, stop training after the first epoch where clean-val correct count reaches this value.',
    )

    args = parser.parse_args()
    args.logdir = os.path.abspath(args.logdir)
    return args


def validate(net, device, val_data, *, watch_dataset_idx=None, save_per_sample_path=None):
    """
    Run validation.
    :param net: Network
    :param device: Torch device
    :param val_data: Validation Dataset
    :return: Successes, Failures and Losses
    """
    net.eval()

    results = {
        'correct': 0,
        'failed': 0,
        'loss': 0,
        'losses': {

        }
    }

    ld = len(val_data)

    per_sample = [] if (watch_dataset_idx is not None or save_per_sample_path) else None
    watch_ok = 0
    watch_total = len(watch_dataset_idx) if watch_dataset_idx is not None else 0

    with torch.no_grad():
        for x, y, didx, rot, zoom_factor in val_data:
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)

            loss = lossd['loss']

            results['loss'] += loss.item() / ld
            for ln, l in lossd['losses'].items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item() / ld

            q_out, ang_out, w_out = post_process_output(lossd['pred']['pos'], lossd['pred']['cos'],
                                                        lossd['pred']['sin'], lossd['pred']['width'])

            s = evaluation.calculate_iou_match(q_out,
                                               ang_out,
                                               val_data.dataset.get_gtbb(didx, rot, zoom_factor),
                                               no_grasps=1,
                                               grasp_width=w_out,
                                               )

            if s:
                results['correct'] += 1
            else:
                results['failed'] += 1

            if per_sample is not None:
                didx_i = int(didx)
                succ = bool(s)
                per_sample.append({'dataset_idx': didx_i, 'success': succ})
                if watch_dataset_idx is not None and didx_i in watch_dataset_idx and succ:
                    watch_ok += 1

    if save_per_sample_path and per_sample is not None:
        os.makedirs(os.path.dirname(save_per_sample_path), exist_ok=True)
        with open(save_per_sample_path, 'w', encoding='utf-8') as f:
            json.dump(per_sample, f)
        results['clean_val_per_sample_path'] = save_per_sample_path

    if watch_dataset_idx is not None:
        results['watch_success'] = int(watch_ok)
        results['watch_total'] = int(watch_total)

    return results


def train(epoch, net, device, train_data, optimizer, batches_per_epoch, vis=False, ema=None):
    """
    Run one training epoch
    :param epoch: Current epoch
    :param net: Network
    :param device: Torch device
    :param train_data: Training Dataset
    :param optimizer: Optimizer
    :param batches_per_epoch:  Data batches to train on
    :param vis:  Visualise training progress
    :return:  Average Losses for Epoch
    """
    results = {
        'loss': 0,
        'losses': {
        }
    }

    net.train()

    batch_idx = 0
    # Use batches per epoch to make training on different sized datasets (cornell/jacquard) more equivalent.
    while batch_idx <= batches_per_epoch:
        for x, y, _, _, _ in train_data:
            batch_idx += 1
            if batch_idx >= batches_per_epoch:
                break

            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)

            loss = lossd['loss']

            if batch_idx % 100 == 0:
                logging.info('Epoch: {}, Batch: {}, Loss: {:0.4f}'.format(epoch, batch_idx, loss.item()))

            results['loss'] += loss.item()
            for ln, l in lossd['losses'].items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(net)

            # Display the images
            if vis:
                imgs = []
                n_img = min(4, x.shape[0])
                for idx in range(n_img):
                    imgs.extend([x[idx,].numpy().squeeze()] + [yi[idx,].numpy().squeeze() for yi in y] + [
                        x[idx,].numpy().squeeze()] + [pc[idx,].detach().cpu().numpy().squeeze() for pc in
                                                      lossd['pred'].values()])
                gridshow('Display', imgs,
                         [(xc.min().item(), xc.max().item()), (0.0, 1.0), (0.0, 1.0), (-1.0, 1.0),
                          (0.0, 1.0)] * 2 * n_img,
                         [cv2.COLORMAP_BONE] * 10 * n_img, 10)
                cv2.waitKey(2)

    results['loss'] /= batch_idx
    for l in results['losses']:
        results['losses'][l] /= batch_idx

    return results


def run():
    args = parse_args()
    _repo_root = os.path.abspath(os.path.dirname(__file__))
    _defer_v34 = (
        os.path.isfile(os.path.join(_repo_root, 'DEFER_ABLATION_V3_V4'))
        or os.path.isfile(os.path.join(_repo_root, 'logs', 'ablation', 'DEFER_V3_V4'))
    )
    if args.network in ('coordnet_ablate_v3', 'coordnet_ablate_v4') and _defer_v34:
        print(
            'Blocked: {} is deferred while logs/ablation/DEFER_V3_V4 exists.'.format(
                args.network,
            ),
            file=sys.stderr,
        )
        sys.exit(3)
    _install_imageio_shim()
    # On Windows, DataLoader uses spawn() workers that don't inherit our runtime shims.
    # Force single-process loading to avoid binary-incompatible wheels (skimage/imagecodecs).
    if os.name == "nt" and args.num_workers != 0:
        args.num_workers = 0

    # Set-up output directories
    dt = datetime.datetime.now().strftime('%y%m%d_%H%M')
    net_desc = '{}_{}'.format(dt, '_'.join(args.description.split()))

    save_folder = os.path.join(args.logdir, net_desc)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    tb = tensorboardX.SummaryWriter(save_folder)

    # Save commandline args
    if args is not None:
        params_path = os.path.join(save_folder, 'commandline_args.json')
        with open(params_path, 'w') as f:
            json.dump(vars(args), f)

    # Initialize logging
    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            _LineBufferedFileHandler("{0}/{1}.log".format(save_folder, 'log'), mode='w', encoding='utf-8')
        ],
        format='[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
        datefmt='%H:%M:%S',
        force=True,
    )
    # set up logging to console
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    # set a format which is simpler for console use
    formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    # add the handler to the root logger
    logging.getLogger('').addHandler(console)

    root_drive, _ = os.path.splitdrive(os.path.abspath(save_folder))
    if root_drive.upper() == 'C:':
        logging.warning(
            'Checkpoint logdir is on C: (%s). Prefer an E: path so weights stay off the system drive.',
            save_folder,
        )

    # Get the compute device
    device = get_device(args.force_cpu)

    # Load Dataset
    logging.info('Loading {} Dataset...'.format(args.dataset.title()))
    Dataset = get_dataset(args.dataset)
    # IMPORTANT: keep training augmentation on, but make validation deterministic to match evaluate.py.
    train_dataset = Dataset(
        args.dataset_path,
        ds_rotate=args.ds_rotate,
        random_rotate=True,
        random_zoom=True,
        include_depth=args.use_depth,
        include_rgb=args.use_rgb,
    )
    val_dataset = Dataset(
        args.dataset_path,
        ds_rotate=args.ds_rotate,
        random_rotate=False,
        random_zoom=False,
        include_depth=args.use_depth,
        include_rgb=args.use_rgb,
    )
    logging.info('Dataset size is {}'.format(train_dataset.length))

    # Creating data indices for training and validation splits
    indices = list(range(train_dataset.length))
    split = int(np.floor(args.split * train_dataset.length))
    
    if args.ds_shuffle:
        np.random.seed(args.random_seed)
        np.random.shuffle(indices)
    train_indices, val_indices = indices[:split], indices[split:]
    logging.info('Training size: {}'.format(len(train_indices)))
    logging.info('Validation size: {}'.format(len(val_indices)))

    # Creating data samplers and loaders
    train_sampler = torch.utils.data.sampler.SubsetRandomSampler(train_indices)
    val_sampler = torch.utils.data.sampler.SubsetRandomSampler(val_indices)

    train_data = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler=train_sampler
    )
    val_data = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=args.num_workers,
        sampler=val_sampler
    )
    logging.info('Done')

    # Load the network
    logging.info('Loading Network...')
    input_channels = 1 * args.use_depth + 3 * args.use_rgb
    if args.weights:
        wpath = os.path.abspath(os.path.expanduser(args.weights.strip()))
        if not os.path.isfile(wpath):
            raise FileNotFoundError('weights not found: %s' % wpath)
        logging.info('Fine-tune: loading full model from %s', wpath)
        net = torch.load(wpath, map_location=device)
    else:
        network = get_network(args.network)
        net = network(
            input_channels=input_channels,
            dropout=args.use_dropout,
            prob=args.dropout_prob,
            channel_size=args.channel_size
        )

    net = net.to(device)
    if isinstance(net, GraspModel):
        net.set_loss_options(
            use_focal_pos=args.use_focal_pos,
            focal_alpha=args.focal_alpha,
            focal_gamma=args.focal_gamma,
            loss_pos_weight=args.loss_pos_weight,
            loss_width_weight=args.loss_width_weight,
            loss_angle_weight=args.loss_angle_weight,
        )
    logging.info('Done')

    if args.optim.lower() == 'adamw':
        optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optim.lower() == 'adam':
        optimizer = optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    ema = None
    if args.ema_decay > 0.0:
        ema = _ModelEMA(net, decay=args.ema_decay)
        logging.info('EMA enabled (decay=%s); validation and best checkpoint use EMA weights.', args.ema_decay)

    # Print model architecture.
    summary(net, (input_channels, 300, 300))
    f = open(os.path.join(save_folder, 'arch.txt'), 'w')
    sys.stdout = f
    summary(net, (input_channels, 300, 300))
    sys.stdout = sys.__stdout__
    f.close()

    best_iou = -1.0
    watchlist = {
        3904, 3929, 3963, 3967, 3984, 3996, 3998, 4012, 4040, 4107, 4119, 4131,
        4155, 4190, 4194, 4214, 4235, 4236, 4239, 4260, 4268, 4270, 4286, 4289,
    }

    hit_target_stop = False
    for epoch in range(args.epochs):
        logging.info('Beginning Epoch {:02d}'.format(epoch))
        train_results = train(
            epoch,
            net,
            device,
            train_data,
            optimizer,
            args.batches_per_epoch,
            vis=args.vis,
            ema=ema,
        )
        
        # 🚀 每个 Epoch 结束记得步进
        scheduler.step()
        logging.info(f"Current LR: {optimizer.param_groups[0]['lr']}")
        # Log training losses to tensorboard
        tb.add_scalar('loss/train_loss', train_results['loss'], epoch)
        for n, l in train_results['losses'].items():
            tb.add_scalar('train_loss/' + n, l, epoch)

        # Run Validation
        logging.info('Validating...')
        per_sample_path = None
        if args.save_clean_val_per_sample:
            per_sample_path = os.path.join(save_folder, 'clean_val_per_sample', f'epoch_{epoch:02d}.json')
        if ema is not None:
            ema.apply_shadow(net)
        try:
            test_results = validate(
                net,
                device,
                val_data,
                watch_dataset_idx=watchlist,
                save_per_sample_path=per_sample_path,
            )
        finally:
            if ema is not None:
                ema.restore(net)
        logging.info('%d/%d = %f' % (test_results['correct'], test_results['correct'] + test_results['failed'],
                                     test_results['correct'] / (test_results['correct'] + test_results['failed'])))
        if 'watch_total' in test_results and test_results['watch_total']:
            logging.info(
                'Watchlist (regressed24) success: %d/%d',
                test_results['watch_success'],
                test_results['watch_total'],
            )

        # Log validation results to tensorbaord
        tb.add_scalar('loss/IOU', test_results['correct'] / (test_results['correct'] + test_results['failed']), epoch)
        tb.add_scalar('loss/val_loss', test_results['loss'], epoch)
        for n, l in test_results['losses'].items():
            tb.add_scalar('val_loss/' + n, l, epoch)

        iou = test_results['correct'] / (test_results['correct'] + test_results['failed'])
        if args.save_epoch_checkpoints:
            torch.save(net, os.path.join(save_folder, 'epoch_%02d_iou_%0.2f' % (epoch, iou)))
        if iou > best_iou:
            best_iou = iou
            best_path = os.path.join(save_folder, 'best_model.pth')
            if ema is not None:
                ema.apply_shadow(net)
            try:
                torch.save(net, best_path)
            finally:
                if ema is not None:
                    ema.restore(net)
            if not os.path.isfile(best_path) or os.path.getsize(best_path) < 1024:
                raise RuntimeError('best_model.pth was not written correctly: %s' % best_path)
            hit_tgt = bool(
                args.target_val_correct > 0
                and test_results['correct'] >= args.target_val_correct
            )
            manifest = {
                'epoch': int(epoch),
                'val_iou': float(iou),
                'val_correct': int(test_results['correct']),
                'val_total': int(test_results['correct'] + test_results['failed']),
                'description': args.description,
                'network': args.network,
                'dataset': args.dataset,
                'commit_export': 'best_model.pth',
                'ema_decay': float(args.ema_decay) if args.ema_decay > 0 else None,
                'hit_clean_val_target': hit_tgt,
            }
            with open(os.path.join(save_folder, 'best_manifest.json'), 'w', encoding='utf-8') as mf:
                json.dump(manifest, mf, indent=2)
            if args.export_checkpoint_dir:
                export_root = os.path.expanduser(args.export_checkpoint_dir.strip())
                if export_root:
                    os.makedirs(export_root, exist_ok=True)
                    export_name = 'best_{}_{}.pth'.format(args.network, args.dataset)
                    export_path = os.path.join(export_root, export_name)
                    shutil.copy2(best_path, export_path)
                    with open(os.path.join(export_root, 'best_manifest.json'), 'w', encoding='utf-8') as mf:
                        json.dump({**manifest, 'exported_to': export_path}, mf, indent=2)
                    logging.info('Exported best checkpoint to %s', export_path)

        if args.target_val_correct > 0 and test_results['correct'] >= args.target_val_correct:
            logging.info(
                'Target clean-val correct %d >= %d — stopping (surgical stop).',
                test_results['correct'],
                args.target_val_correct,
            )
            hit_target_stop = True
            break

    if hit_target_stop:
        logging.info('Training ended early after reaching --target-val-correct.')


if __name__ == '__main__':
    run()

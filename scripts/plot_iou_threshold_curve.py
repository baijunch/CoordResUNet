"""
Grasp validation success rate vs IoU matching threshold (common paper-style sensitivity curve).

This is not a classification PR curve; it summarizes how strict the IoU test is.

Example:
  conda run -n SE-ResUNet python scripts/plot_iou_threshold_curve.py ^
    --checkpoint logs/.../best_model.pth ^
    --dataset-path E:\\...\\Jacquard_Dataset_3 ^
    --out-dir results/paper_exports
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.utils.data

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hardware.device import get_device
from inference.models import get_network
from inference.post_process import post_process_output
from utils.data import get_dataset
from utils.dataset_processing import evaluation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--network", type=str, default="coordnet")
    p.add_argument("--dataset", type=str, default="jacquard")
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--split", type=float, default=0.9)
    p.add_argument("--random-seed", type=int, default=123)
    p.add_argument("--ds-shuffle", action="store_true")
    p.add_argument("--use-depth", type=int, default=1)
    p.add_argument("--use-rgb", type=int, default=1)
    p.add_argument("--use-dropout", type=int, default=0)
    p.add_argument("--dropout-prob", type=float, default=0.1)
    p.add_argument("--channel-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--threshold-min", type=float, default=0.1)
    p.add_argument("--threshold-max", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--out-dir", type=str, default="results/paper_exports")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    if os.name == "nt" and args.num_workers != 0:
        args.num_workers = 0

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device(args.cpu)

    Dataset = get_dataset(args.dataset)
    dataset = Dataset(
        args.dataset_path,
        ds_rotate=0.0,
        random_rotate=True,
        random_zoom=True,
        include_depth=bool(args.use_depth),
        include_rgb=bool(args.use_rgb),
    )
    indices = list(range(dataset.length))
    split = int(np.floor(args.split * dataset.length))
    if args.ds_shuffle:
        np.random.seed(args.random_seed)
        np.random.shuffle(indices)
    val_indices = indices[split:]
    val_sampler = torch.utils.data.sampler.SubsetRandomSampler(val_indices)
    val_data = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.num_workers,
        sampler=val_sampler,
    )

    network = get_network(args.network)
    net = network(
        input_channels=int(args.use_depth) + 3 * int(args.use_rgb),
        dropout=bool(args.use_dropout),
        prob=args.dropout_prob,
        channel_size=args.channel_size,
    )
    net = torch.load(args.checkpoint, map_location=device)
    net = net.to(device)
    net.eval()

    thresholds = np.linspace(args.threshold_min, args.threshold_max, args.steps)
    rates = []

    for thr in thresholds:
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y, didx, rot, zoom_factor in val_data:
                xc = x.to(device)
                yc = [yy.to(device) for yy in y]
                lossd = net.compute_loss(xc, yc)
                q_out, ang_out, w_out = post_process_output(
                    lossd["pred"]["pos"],
                    lossd["pred"]["cos"],
                    lossd["pred"]["sin"],
                    lossd["pred"]["width"],
                )
                s = evaluation.calculate_iou_match(
                    q_out,
                    ang_out,
                    val_data.dataset.get_gtbb(didx, rot, zoom_factor),
                    no_grasps=1,
                    grasp_width=w_out,
                    threshold=float(thr),
                )
                total += 1
                if s:
                    correct += 1
        rates.append(correct / total if total else 0.0)

    out_png = os.path.join(args.out_dir, "iou_threshold_vs_success.png")
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, rates, marker="o", markersize=3)
    plt.xlabel("IoU match threshold")
    plt.ylabel("Validation success rate")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print("Wrote", os.path.abspath(out_png))


if __name__ == "__main__":
    main()

"""
Export failure-case snapshots for Jacquard grasp evaluation.

This finds validation samples where IoU-match fails and writes overlay PNGs
to --out-dir (useful for paper qualitative results).

Example:
  conda run -n SE-ResUNet python scripts/save_failure_snapshots.py ^
    --checkpoint logs\\260330_1046_iter1_coordnet_decoupled\\best_model.pth ^
    --dataset-path E:\\SE-ResUNet\\SE-ResUNet\\dataset\\Jacquard_Dataset_3 ^
    --out-dir results\\paper_exports\\snapshots --max 24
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
from utils.visualisation.plot import plot_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--network", type=str, default="coordnet")
    p.add_argument("--dataset", type=str, default="jacquard")
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--split", type=float, default=0.9)
    p.add_argument("--ds-shuffle", action="store_true", default=False)
    p.add_argument("--random-seed", type=int, default=123)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--iou-threshold", type=float, default=0.25)
    p.add_argument("--max", type=int, default=24)
    p.add_argument("--out-dir", type=str, default="results/paper_exports/snapshots")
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
        include_depth=True,
        include_rgb=True,
    )

    indices = list(range(dataset.length))
    split = int(np.floor(args.split * dataset.length))
    if args.ds_shuffle:
        np.random.seed(args.random_seed)
        np.random.shuffle(indices)
    val_indices = indices[split:]
    val_sampler = torch.utils.data.sampler.SubsetRandomSampler(val_indices)
    val_data = torch.utils.data.DataLoader(
        dataset, batch_size=1, num_workers=args.num_workers, sampler=val_sampler
    )

    # Instantiate then load weights via torch.load (repo stores full module).
    _ = get_network(args.network)(
        input_channels=4, dropout=False, prob=0.0, channel_size=32
    )
    net = torch.load(args.checkpoint, map_location=device)
    net = net.to(device)
    net.eval()

    saved = 0
    with torch.no_grad():
        for x, y, didx, rot, zoom_factor in val_data:
            if saved >= args.max:
                break
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)
            q_out, ang_out, w_out = post_process_output(
                lossd["pred"]["pos"],
                lossd["pred"]["cos"],
                lossd["pred"]["sin"],
                lossd["pred"]["width"],
            )
            ok = evaluation.calculate_iou_match(
                q_out,
                ang_out,
                val_data.dataset.get_gtbb(didx, rot, zoom_factor),
                no_grasps=1,
                grasp_width=w_out,
                threshold=float(args.iou_threshold),
            )
            if ok:
                continue

            rgb_vis = val_data.dataset.get_rgb(didx, rot, zoom_factor, normalise=False)
            depth_vis = val_data.dataset.get_depth(didx, rot, zoom_factor)
            fig = plt.figure(figsize=(14, 10))
            plot_results(
                fig=fig,
                rgb_img=rgb_vis,
                depth_img=depth_vis,
                grasp_q_img=q_out,
                grasp_angle_img=ang_out,
                no_grasps=1,
                grasp_width_img=w_out,
            )

            name = f"fail_{saved:03d}_idx_{int(didx)}"
            if hasattr(val_data.dataset, "get_jname"):
                name = name + "_" + val_data.dataset.get_jname(didx)
            out_png = os.path.join(args.out_dir, name.replace(os.sep, "_") + ".png")
            fig.savefig(out_png, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved += 1

    print(f"Wrote {saved} failure snapshots to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()


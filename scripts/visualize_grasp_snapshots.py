"""
Save RGB + grasp overlay figures for specific Jacquard dataset indices (paper figures).

Example (after training):
  conda run -n SE-ResUNet python scripts/visualize_grasp_snapshots.py ^
    --checkpoint logs/.../best_model.pth ^
    --dataset-path E:\\...\\Jacquard_Dataset_3 ^
    --indices 1205,3401,88 ^
    --out-dir results/paper_exports/snapshots

Note: "surgical tool" scenes are not in this repo; pass indices or a list file from your
own failure analysis (same split as training: default split=0.9, no shuffle matches train_network defaults).
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hardware.device import get_device
from inference.models import get_network
from inference.post_process import post_process_output
from utils.data import get_dataset
from utils.visualisation.plot import plot_results


def parse_indices(s):
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--network", type=str, default="coordnet")
    p.add_argument("--dataset", type=str, default="jacquard")
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--split", type=float, default=0.9)
    p.add_argument("--use-depth", type=int, default=1)
    p.add_argument("--use-rgb", type=int, default=1)
    p.add_argument("--use-dropout", type=int, default=0)
    p.add_argument("--dropout-prob", type=float, default=0.1)
    p.add_argument("--channel-size", type=int, default=32)
    p.add_argument("--indices", type=str, default="", help="Comma-separated dataset indices")
    p.add_argument("--indices-file", type=str, default="", help="One index per line")
    p.add_argument("--out-dir", type=str, default="results/paper_exports/snapshots")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    idx_list = parse_indices(args.indices)
    if args.indices_file:
        with open(args.indices_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    idx_list.append(int(line.split()[0]))
    if not idx_list:
        print("Provide --indices or --indices-file")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device(args.cpu)

    Dataset = get_dataset(args.dataset)
    dataset = Dataset(
        args.dataset_path,
        ds_rotate=0.0,
        random_rotate=False,
        random_zoom=False,
        include_depth=bool(args.use_depth),
        include_rgb=bool(args.use_rgb),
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

    for idx in idx_list:
        if idx < 0 or idx >= dataset.length:
            print("Skip invalid index", idx)
            continue
        x, y, didx, rot, zoom = dataset[idx]
        xc = x.unsqueeze(0).to(device)
        yc = [yy.unsqueeze(0).to(device) for yy in y]
        with torch.no_grad():
            lossd = net.compute_loss(xc, yc)
        q_img, ang_img, width_img = post_process_output(
            lossd["pred"]["pos"],
            lossd["pred"]["cos"],
            lossd["pred"]["sin"],
            lossd["pred"]["width"],
        )
        rgb_vis = dataset.get_rgb(didx, rot, zoom, normalise=False)
        depth_vis = (
            dataset.get_depth(didx, rot, zoom) if args.use_depth else None
        )
        fig = plt.figure(figsize=(14, 10))
        plot_results(
            fig=fig,
            rgb_img=rgb_vis,
            depth_img=depth_vis,
            grasp_q_img=q_img,
            grasp_angle_img=ang_img,
            no_grasps=1,
            grasp_width_img=width_img,
        )
        name = "idx_{:05d}".format(idx)
        if hasattr(dataset, "get_jname"):
            name = "{}_{}".format(name, dataset.get_jname(didx))
        out_png = os.path.join(args.out_dir, name.replace(os.sep, "_") + ".png")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Wrote", out_png)


if __name__ == "__main__":
    main()

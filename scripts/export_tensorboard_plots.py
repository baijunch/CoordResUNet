"""
Export loss / IoU curves from a TensorBoard run directory (tensorboardX events).

Writes PNG plots and CSV scalars under --out-dir.
Requires: pip install tensorboard (usually present with PyTorch tooling).
"""
import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_scalars(logdir):
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as e:
        raise SystemExit(
            "Need the `tensorboard` package to read event files. "
            "Install with: conda run -n SE-ResUNet pip install tensorboard"
        ) from e

    acc = EventAccumulator(logdir, size_guidance={0: 0})
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    out = {}
    for tag in tags:
        events = acc.Scalars(tag)
        out[tag] = [(e.step, e.value) for e in events]
    return out


def _write_csv(path, series):
    if not series:
        return
    steps = sorted({s for s, _ in series})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "value"])
        for s, v in sorted(series):
            w.writerow([s, v])


def _plot_pair(steps_vals, title, ylabel, out_png):
    if not steps_vals:
        return
    xs = [s for s, _ in steps_vals]
    ys = [v for _, v in steps_vals]
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, linewidth=2)
    plt.title(title)
    plt.xlabel("step / epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--logdir",
        type=str,
        required=True,
        help="Run folder containing events.out.tfevents.* (e.g. logs/260327_1911_)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="results/paper_exports",
        help="Output directory for PNG + CSV",
    )
    args = p.parse_args()

    logdir = os.path.abspath(args.logdir)
    os.makedirs(args.out_dir, exist_ok=True)

    scalars = _load_scalars(logdir)
    if not scalars:
        print("No scalar tags found in", logdir)
        return

    # Map common tensorboardX tag names to filenames
    preferred = [
        ("loss/train_loss", "train_loss.png", "train_loss.csv"),
        ("loss/val_loss", "val_loss.png", "val_loss.csv"),
        ("loss/IOU", "val_iou.png", "val_iou.csv"),
    ]

    for tag, png_name, csv_name in preferred:
        if tag in scalars:
            _write_csv(os.path.join(args.out_dir, csv_name), scalars[tag])
            _plot_pair(
                scalars[tag],
                tag.replace("/", " — "),
                tag.split("/")[-1],
                os.path.join(args.out_dir, png_name),
            )

    # Dump all remaining tags as CSV for custom comparisons
    for tag, series in scalars.items():
        safe = tag.replace("/", "_").replace("\\", "_")
        _write_csv(os.path.join(args.out_dir, f"scalar_{safe}.csv"), series)

    print("Wrote plots under:", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()

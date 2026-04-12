"""
Iteration 6: low learning-rate fine-tune from Iteration 5 best checkpoint.

Iter 5 used lr=1e-3 (AdamW); this run uses lr=2e-4 (5x smaller) for a short
polish phase with the same Jacquard split and clean validation as train_network.py.

Default: 8 epochs (override with --epochs). Logs under logs/sprint/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--weights',
        type=Path,
        default=root / 'logs/sprint/260409_1656_iter5_cleanval_smoothl1_20ep/best_model.pth',
        help='Iter 5 (or other) full-model checkpoint to load.',
    )
    p.add_argument(
        '--dataset-path',
        type=Path,
        default=root / 'dataset/Jacquard_Dataset_3',
        help='Jacquard dataset root.',
    )
    p.add_argument('--epochs', type=int, default=8, help='Fine-tune epochs (try 5–10).')
    p.add_argument(
        '--lr',
        type=float,
        default=2e-4,
        help='Base LR (Iter 5 default 1e-3 / 5 = 2e-4).',
    )
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--batches-per-epoch', type=int, default=1000)
    p.add_argument('--description', type=str, default='iter6_finetune_lowlr5x')
    p.add_argument(
        '--logdir',
        type=Path,
        default=root / 'logs/sprint',
        help='Run folder will be created under this directory.',
    )
    p.add_argument('--dry-run', action='store_true', help='Print command and exit.')
    args = p.parse_args()

    weights = args.weights.resolve()
    if not weights.is_file():
        print('Checkpoint not found:', weights, file=sys.stderr)
        return 2

    train_py = root / 'train_network.py'
    cmd = [
        sys.executable,
        str(train_py),
        '--network',
        'coordnet',
        '--dataset',
        'jacquard',
        '--dataset-path',
        str(args.dataset_path.resolve()),
        '--weights',
        str(weights),
        '--lr',
        str(args.lr),
        '--epochs',
        str(args.epochs),
        '--batch-size',
        str(args.batch_size),
        '--batches-per-epoch',
        str(args.batches_per_epoch),
        '--optim',
        'adamw',
        '--weight-decay',
        '0.0001',
        '--no-use-focal-pos',
        '--loss-pos-weight',
        '2.0',
        '--loss-width-weight',
        '1.5',
        '--loss-angle-weight',
        '1.0',
        '--use-depth',
        '1',
        '--use-rgb',
        '1',
        '--use-dropout',
        '1',
        '--dropout-prob',
        '0.1',
        '--channel-size',
        '32',
        '--split',
        '0.9',
        '--num-workers',
        '0',
        '--save-clean-val-per-sample',
        '--description',
        args.description,
        '--logdir',
        str(args.logdir.resolve()),
    ]
    print('Running:', ' '.join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(root))


if __name__ == '__main__':
    raise SystemExit(main())

"""
Iteration 7: EMA-smoothed fine-tune with angle-loss nudge and surgical stop at 419/432.

Starts from Iteration 6 best (418/432). Prevents regression via --ema-decay, slightly
sharpens angle supervision (--loss-angle-weight 1.2), and exits as soon as clean val
hits --target-val-correct 419.

SWA note: This run relies on EMA (online Polyak averaging). torch.optim.swa_utils SWA
can be added later if you want a second averaging pass on top of EMA.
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
        default=root / 'logs/sprint/260412_1555_final_sprint_to_097/best_model.pth',
        help='Checkpoint to fine-tune (default: Iter 6 best, epoch 4).',
    )
    p.add_argument(
        '--dataset-path',
        type=Path,
        default=root / 'dataset/Jacquard_Dataset_3',
        help='Jacquard dataset root.',
    )
    p.add_argument('--epochs', type=int, default=20, help='Max epochs (early stop may end sooner).')
    p.add_argument('--lr', type=float, default=1e-4, help='Conservative LR vs Iter 6 (2e-4).')
    p.add_argument('--ema-decay', type=float, default=0.9999, help='EMA decay; set 0 to disable.')
    p.add_argument('--target-val-correct', type=int, default=419, help='Stop when clean val correct >= this.')
    p.add_argument('--loss-angle-weight', type=float, default=1.2, help='Slight nudge vs 1.0 baseline.')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--batches-per-epoch', type=int, default=1000)
    p.add_argument('--description', type=str, default='iter7_ema_angle12_stop419')
    p.add_argument('--logdir', type=Path, default=root / 'logs/sprint')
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
        str(args.loss_angle_weight),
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
        '--ema-decay',
        str(args.ema_decay),
        '--target-val-correct',
        str(args.target_val_correct),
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

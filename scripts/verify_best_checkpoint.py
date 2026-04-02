"""Verify train_network best_model.pth exists and is non-trivial size."""
import argparse
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', help='Folder containing best_model.pth (e.g. logs/ablation/YYMMDD_HHMM_tag)')
    args = p.parse_args()
    path = os.path.join(args.run_dir, 'best_model.pth')
    if not os.path.isfile(path):
        print('MISSING', path, file=sys.stderr)
        sys.exit(1)
    sz = os.path.getsize(path)
    if sz < 1024:
        print('TOO_SMALL', path, sz, file=sys.stderr)
        sys.exit(2)
    print('OK', path, sz)


if __name__ == '__main__':
    main()

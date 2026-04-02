"""
Sequential ablation training: v1 -> v2 -> v3 -> v4 on Jacquard.
- Waits if an in-progress run already exists for v1 (or any variant).
- After each run, updates ablation_results.tsv and appends a line to ablation_progress.log.

Usage (from repo root, after activating env or via conda run):
  conda run -n SE-ResUNet python scripts/ablation_queue.py
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, Optional
from datetime import datetime, timezone

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOGDIR = os.environ.get(
    "ABLATION_LOGDIR", os.path.join(REPO_ROOT, "logs", "ablation")
)
DATASET_PATH = os.environ.get(
    "ABLATION_DATASET", os.path.join(REPO_ROOT, "dataset", "Jacquard_Dataset_3")
)
TSV_PATH = os.path.join(REPO_ROOT, "ablation_results.tsv")
PROGRESS_LOG = os.path.join(REPO_ROOT, "ablation_progress.log")
CONDA_ENV = os.environ.get("ABLATION_CONDA_ENV", "SE-ResUNet")

COMMON = [
    "conda",
    "run",
    "-n",
    CONDA_ENV,
    "python",
    "-u",
    os.path.join(REPO_ROOT, "train_network.py"),
    "--dataset",
    "jacquard",
    "--dataset-path",
    DATASET_PATH,
    "--batch-size",
    "8",
    "--epochs",
    "15",
    "--num-workers",
    "4",
    "--logdir",
    LOGDIR,
]

VARIANTS = [
    ("ablation_v1_baseline", "coordnet_ablate_v1", "ablation_v1_baseline"),
    ("ablation_v2_baseline_CA", "coordnet_ablate_v2", "ablation_v2_baseline_CA"),
    (
        "ablation_v3_baseline_decoupled",
        "coordnet_ablate_v3",
        "ablation_v3_baseline_decoupled",
    ),
    ("ablation_v4_ours_final", "coordnet_ablate_v4", "ablation_v4_ours_final"),
]


def _log_progress(msg: str) -> None:
    line = "[{}] {}\n".format(
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), msg
    )
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print(msg, flush=True)


def find_latest_run_dir(description: str) -> Optional[str]:
    suffix = "_".join(description.split())
    pattern = os.path.join(LOGDIR, "*_" + suffix)
    dirs = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    if not dirs:
        return None
    return max(dirs, key=os.path.getmtime)


def is_run_complete(run_dir: str) -> bool:
    log_path = os.path.join(run_dir, "log.log")
    if not os.path.isfile(log_path):
        return False
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if "Beginning Epoch 14" not in text:
        return False
    tail = text.split("Beginning Epoch 14")[-1]
    return "/432 =" in tail or "= 0." in tail


def wait_for_run(description: str, poll_s: int = 120) -> str:
    while True:
        run_dir = find_latest_run_dir(description)
        if run_dir and is_run_complete(run_dir):
            return run_dir
        if run_dir:
            _log_progress(
                "WAIT {} (dir={})".format(description, os.path.basename(run_dir))
            )
        else:
            _log_progress("WAIT {} (no run dir yet)".format(description))
        time.sleep(poll_s)


def run_training(network: str, description: str) -> int:
    cmd = COMMON + [
        "--network",
        network,
        "--description",
        description,
    ]
    _log_progress("START train {} {}".format(network, description))
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    return proc.returncode


def read_manifest(run_dir: str) -> Optional[Dict[str, Any]]:
    p = os.path.join(run_dir, "best_manifest.json")
    if not os.path.isfile(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_pth(run_dir: str) -> bool:
    p = os.path.join(run_dir, "best_model.pth")
    return os.path.isfile(p) and os.path.getsize(p) >= 1024


def update_tsv_row(
    variant_key: str,
    best_epoch: str,
    val_iou: str,
    best_pth: str,
    folder: str,
    status: str,
) -> None:
    with open(TSV_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if not lines:
        return
    header = lines[0].rstrip("\n").split("\t")
    out = [lines[0]]
    for line in lines[1:]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            out.append(line)
            continue
        if parts[0] == variant_key:
            # variant, network, tag, description, epochs, best_epoch, best_val_iou,
            # best_model_path, log_folder, status, notes
            while len(parts) < len(header):
                parts.append("")
            parts[5] = best_epoch
            parts[6] = val_iou
            parts[7] = best_pth
            parts[8] = folder
            parts[9] = status
            out.append("\t".join(parts) + "\n")
        else:
            out.append(line)
    with open(TSV_PATH, "w", encoding="utf-8") as f:
        f.writelines(out)


def finalize_variant(variant_key: str, run_dir: str) -> None:
    man = read_manifest(run_dir)
    best_ep = str(man.get("epoch", "")) if man else ""
    val = ""
    if man and "val_iou" in man:
        val = str(man["val_iou"])
    bp = os.path.join(run_dir, "best_model.pth")
    ok = verify_pth(run_dir)
    status = "complete" if ok else "complete_no_pth"
    update_tsv_row(
        variant_key,
        best_ep,
        val,
        bp if ok else "",
        run_dir + os.sep,
        status,
    )
    msg = "DONE {} best_epoch={} best_val_iou={} dir={} pth_ok={}".format(
        variant_key, best_ep, val, os.path.basename(run_dir), ok
    )
    _log_progress(msg)


def main() -> int:
    os.makedirs(LOGDIR, exist_ok=True)
    _log_progress("ablation_queue: starting sequence v1->v4")

    for variant_key, network, description in VARIANTS:
        existing = find_latest_run_dir(description)
        if existing and is_run_complete(existing):
            _log_progress("SKIP (already complete) {} -> {}".format(variant_key, existing))
            finalize_variant(variant_key, existing)
            continue

        if existing and not is_run_complete(existing):
            _log_progress(
                "Waiting for in-progress run: {} at {}".format(
                    variant_key, os.path.basename(existing)
                )
            )
            run_dir = wait_for_run(description)
        else:
            rc = run_training(network, description)
            if rc != 0:
                _log_progress("FAIL {} train exit code {}".format(variant_key, rc))
                return rc
            run_dir = find_latest_run_dir(description)
            if not run_dir:
                _log_progress("FAIL {} no run dir after train".format(variant_key))
                return 2

        if not is_run_complete(run_dir):
            _log_progress("FAIL {} incomplete log {}".format(variant_key, run_dir))
            return 3

        finalize_variant(variant_key, run_dir)

    _log_progress("ablation_queue: all variants complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())

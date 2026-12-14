"""
run_all.py
Single-command reproducible pipeline runner for Siamese Bearing Identification.

Executes in order:
  1. src/data_pipeline.py  (preprocess 240 N15_M07_F10 MAT files & verify splits)
  2. src/train.py          (train Siamese & Baseline models across seeds 0, 1, 2; skipped if --skip-training)
  3. src/evaluate.py       (1/5/10-shot x 10 repeats x seeds 0,1,2 + exports + figures 07-09)
  4. src/visualize.py      (data & domain-shift figures 01-06)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def run_step(cmd: list, label: str) -> None:
    print(f"\n{'=' * 70}\n[STEP] {label}\nCommand: {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {result.returncode}")
    print(f"[DONE] {label} finished in {time.time() - t0:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Siamese Bearing Identification software package")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory containing train/val/test")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds")
    parser.add_argument("--skip-training", action="store_true", help="Skip training if checkpoints already exist")
    parser.add_argument("--no-cache", action="store_true", help="Force raw .mat preprocessing without cache")
    args = parser.parse_args()

    py = sys.executable
    t_total = time.time()

    # 0. Auto-download Paderborn .mat files if missing or incomplete (< 240 files)
    data_path = Path(args.data_dir)
    resolved_data = data_path if (data_path / "train").exists() else data_path / "raw"
    mat_count = sum(1 for _ in resolved_data.glob("*/*/*N15_M07_F10*.mat")) if resolved_data.exists() else 0
    if mat_count < 240:
        dl_dest = data_path / "raw" if args.data_dir == "data" and not (data_path / "train").exists() else resolved_data
        run_step([py, "-u", "download_data.py", "--dest", str(dl_dest)], "Downloading Paderborn Dataset")

    # 1. Data pipeline
    dp_cmd = [py, "-u", "src/data_pipeline.py", "--data-dir", args.data_dir]
    if args.no_cache:
        dp_cmd.append("--no-cache")
    run_step(dp_cmd, "Data Preprocessing & Split Verification")

    # 2. Training (unless skipped when all checkpoints exist)
    all_ckpts_exist = all(
        (Path("models") / f"siamese_seed{s}.pth").exists()
        and (Path("models") / f"baseline_seed{s}.pth").exists()
        for s in args.seeds
    )
    if args.skip_training and all_ckpts_exist:
        print("\n[SKIP] Training skipped (--skip-training and all checkpoints exist).", flush=True)
    else:
        tr_cmd = [py, "-u", "src/train.py", "--data-dir", args.data_dir, "--seeds", *[str(s) for s in args.seeds]]
        if args.skip_training:
            tr_cmd.append("--skip-existing")
        run_step(tr_cmd, "Training Siamese & Baseline Models (Seeds 0, 1, 2)")

    # 3. Evaluation & evaluation figures (07-09)
    ev_cmd = [py, "-u", "src/evaluate.py", "--data-dir", args.data_dir, "--seeds", *[str(s) for s in args.seeds]]
    run_step(ev_cmd, "Multi-Shot Evaluation (1, 5, 10 shots x 10 repeats) & Exports")

    # 4. Data visualizations (01-06)
    viz_cmd = [py, "-u", "src/visualize.py", "--data-dir", args.data_dir, "--all"]
    run_step(viz_cmd, "Data & Domain-Shift Visualization Suite (Figures 01-06)")

    print(f"\n{'=' * 70}\nALL PIPELINE STEPS COMPLETED SUCCESSFULLY in {time.time() - t_total:.2f}s!\n{'=' * 70}", flush=True)


if __name__ == "__main__":
    main()

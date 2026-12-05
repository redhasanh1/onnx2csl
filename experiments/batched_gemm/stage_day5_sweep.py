"""v1.70 Day 5b: stage wafer-parallel emit dirs for each B value.

Runs on Windows host (needs onnx2csl + numpy). Emits one build dir per
B into /tmp/day5_sweep/B{B}/ (via WSL path).

The companion run_emitted_sweep.sh then drives each dir on simfab.

Usage:
    python stage_day5_sweep.py --M 768 --K 768 --seed 0

After staging, in WSL:
    bash run_emitted_sweep.sh
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from onnx2csl.cnn_emitter import _emit_gemm_layer_batched_parallel
from onnx2csl.parser import GemmLayer


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=64)
    p.add_argument("--K", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--Bs", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--out-root", default=None,
                   help="WSL path; default /tmp/day5_sweep mapped to "
                        r"\\wsl$\Ubuntu\tmp\day5_sweep via wsl cp")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    W = (rng.standard_normal((args.M, args.K)) * 0.1).astype(np.float32)
    b = (rng.standard_normal(args.M) * 0.05).astype(np.float32)
    gemm = GemmLayer(name="day5_sweep", in_dim=args.K, out_dim=args.M,
                     weight=W, bias=b)

    # Stage to a windows-side scratch first, then copy to WSL via cp -r.
    stage_root = Path(__file__).resolve().parent / "_day5_sweep_stage"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True)

    for B in args.Bs:
        layer_dir = stage_root / f"B{B}"
        _emit_gemm_layer_batched_parallel(layer_dir, gemm, batch_size=B)
        print(f"  staged B={B} at {layer_dir}")

    # Copy to WSL /tmp/day5_sweep.
    wsl_root = args.out_root or "/tmp/day5_sweep"
    src_wsl = "/mnt/c/" + str(stage_root).replace("C:\\", "").replace("\\", "/").replace("C:/", "")
    print(f"\n  copying {src_wsl} -> WSL {wsl_root}")
    r = subprocess.run(
        ["wsl.exe", "-d", "Ubuntu", "--",
         "bash", "-lc",
         f'rm -rf "{wsl_root}" && cp -r "{src_wsl}" "{wsl_root}" && ls "{wsl_root}"'],
        capture_output=True, text=True, timeout=120,
    )
    print(r.stdout)
    if r.returncode != 0:
        print("  cp FAILED:", r.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())

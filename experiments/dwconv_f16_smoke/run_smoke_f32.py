"""v1.65 Day 9: f32 dwconv baseline at same shape as f16 smoke.

Mirrors run_smoke.py exactly but drives dwconv.csl (f32 sibling) for
a head-to-head cycle comparison.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _u48(row):
    words = row.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--C",  type=int, default=64)
    p.add_argument("--K",  type=int, default=10)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()
    C, K = args.C, args.K

    print(f"v1.65 Day 9 dwconv f32 baseline: C={C} K={K}")

    rng = np.random.default_rng(args.seed)
    # Same seed/scale as f16 smoke so the comparison is apples-to-apples
    # at the data level (modulo the f16 cast).
    W = (rng.standard_normal((C, K)) * 0.2).astype(np.float32)
    b = (rng.standard_normal(C) * 0.1).astype(np.float32)
    x = (rng.standard_normal((C, K)) * 0.5).astype(np.float32)
    y_ref = (W * x).sum(axis=1) + b

    runner = SdkRuntime(args.bindir)
    sW = runner.get_id("W"); sb = runner.get_id("b")
    sx = runner.get_id("x"); sy = runner.get_id("y")
    sts = runner.get_id("tsc_start"); ste = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sW, W.ravel(), 0, 0, C, 1, K, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb, b.ravel(), 0, 0, C, 1, 1, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sx, x.ravel(), 0, 0, C, 1, K, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y = np.zeros(C, dtype=np.float32)
    runner.memcpy_d2h(y, sy, 0, 0, C, 1, 1, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((C, 2), dtype=np.uint32)
    tsc_e = np.zeros((C, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sts, 0, 0, C, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, ste, 0, 0, C, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    err = np.abs(y - y_ref)
    max_abs_err = float(err.max())

    cycles = np.array([_u48(tsc_e[c]) - _u48(tsc_s[c]) for c in range(C)], dtype=np.int64)
    cyc_max = int(cycles.max()); cyc_min = int(cycles.min()); cyc_mean = float(cycles.mean())
    print(f"  max abs err: {max_abs_err:.4e}")
    print(f"  cycles (per PE): max={cyc_max} min={cyc_min} mean={cyc_mean:.1f}")
    print(f"  silicon @850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us per launch")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "C": C, "K": K, "dtype": "fp32",
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "silicon_us": cyc_max / 0.85e9 * 1e6,
            "max_abs_err": max_abs_err,
        }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

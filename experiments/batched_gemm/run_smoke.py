"""v1.70 Day 3 smoke: wafer-parallel 1-Gemm + ReLU per slice, with TSC.

Same correctness checks as Day 2 (slice independence + abs_err) PLUS
per-PE cycle measurement via tsc_start/tsc_end. The Day 3 question is
NOT "does B work?" — Day 2 answered yes at B=2. It is:

    cycles_max(B) vs cycles_max(B=1) at FIXED compute shape

If flat → independent slices, wafer-parallel is real.
If linear in B → sequential in disguise, the slices serialize somehow.

Compile:
  cslc layout.csl --params=batch_size:{B},width:{W},M_per_pe:{Mp},K:{K} \\
       --memcpy --channels=1 --arch=wse2 \\
       --fabric-dims={W+7},{B+2} --fabric-offsets=4,1 -o out
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr):
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def _u48(row_2u32):
    """Convert a (2,) u32 row into a u48 cycle count. tsc is 3 u16 words
    packed as 2 u32 (last u16 of second u32 is padding zero)."""
    words = row_2u32.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--width",      type=int, default=2)
    p.add_argument("--M_per_pe",   type=int, default=8)
    p.add_argument("--K",          type=int, default=16)
    p.add_argument("--bindir",     default="out")
    p.add_argument("--seed",       type=int, default=0)
    p.add_argument("--json-out",   default=None,
                   help="if set, append a one-line JSON record with the run summary")
    args = p.parse_args()
    B, W, Mp, K = args.batch_size, args.width, args.M_per_pe, args.K
    M = Mp * W
    print(f"v1.70 Day 3 smoke: batch_size={B} width={W} M_per_pe={Mp} K={K} (M={M})")

    rng = np.random.default_rng(args.seed)
    W_f16 = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    b_f16 = (rng.standard_normal(M)     * 0.05).astype(np.float16)
    X_f16 = rng.standard_normal((B, K)).astype(np.float16)
    Y_expected = np.maximum(
        X_f16.astype(np.float32) @ W_f16.astype(np.float32).T
        + b_f16.astype(np.float32), 0.0)

    W_shards = W_f16.reshape(W, Mp, K)
    W_col_major = np.ascontiguousarray(np.transpose(W_shards, (0, 2, 1)))
    W_replicated = np.broadcast_to(W_col_major[None, :, :, :], (B, W, K, Mp)).copy()
    W_packed = _pack_f16_pairs(W_replicated.ravel())

    b_shards = b_f16.reshape(W, Mp)
    b_replicated = np.broadcast_to(b_shards[None, :, :], (B, W, Mp)).copy()
    b_packed = _pack_f16_pairs(b_replicated.ravel())

    runner = SdkRuntime(args.bindir)
    sym_W = runner.get_id("W")
    sym_b = runner.get_id("b")
    sym_x = runner.get_id("x")
    sym_y = runner.get_id("y")
    sym_tsc_s = runner.get_id("tsc_start")
    sym_tsc_e = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sym_W, W_packed,
        0, 0, W, B, (Mp * K) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b, b_packed,
        0, 0, W, B, Mp // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)

    X_packed = _pack_f16_pairs(X_f16.ravel())
    runner.memcpy_h2d_rowbcast(sym_x, X_packed,
        0, 0, W, B, K // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y_u32 = np.zeros(W * B * (Mp // 2), dtype=np.uint32)
    runner.memcpy_d2h(y_u32, sym_y,
        0, 0, W, B, Mp // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)

    # tsc_start, tsc_end: 2 u32 per PE (3 u16 padded to 4 u16 = 2 u32).
    tsc_s = np.zeros((W * B, 2), dtype=np.uint32)
    tsc_e = np.zeros((W * B, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_tsc_s,
        0, 0, W, B, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, sym_tsc_e,
        0, 0, W, B, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    y_f16 = y_u32.view(np.float16).astype(np.float32)
    Y = y_f16.reshape(B, W, Mp).reshape(B, M)

    starts = np.array([_u48(tsc_s[p]) for p in range(W * B)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(W * B)], dtype=np.int64)
    elapsed = ends - starts
    cyc_max  = int(elapsed.max())
    cyc_min  = int(elapsed.min())
    cyc_mean = float(elapsed.mean())
    cyc_std  = float(elapsed.std())
    # Per-slice: max cycle across the W PEs in that slice. The slowest
    # PE in each slice is the critical path for that slice.
    elapsed_per_pe = elapsed.reshape(B, W)
    per_slice_max = elapsed_per_pe.max(axis=1)

    err = np.abs(Y - Y_expected)
    max_abs_err = float(err.max())
    mean_abs_err = float(err.mean())
    slice_diff = float(np.abs(Y[0] - Y[min(1, B - 1)]).max()) if B > 1 else 0.0

    abs_ok = max_abs_err < 0.1
    slice_ok = (slice_diff > 1e-3) if B > 1 else True
    correct = abs_ok and slice_ok

    print(f"  correctness:")
    print(f"    max abs err:        {max_abs_err:.4e}")
    print(f"    mean abs err:       {mean_abs_err:.4e}")
    if B > 1:
        print(f"    ||y[0]-y[1]||_inf:  {slice_diff:.4f}")
    print(f"    abs_err < 0.1:      {abs_ok}")
    print(f"    slices differ:      {slice_ok}")
    print(f"    => {'PASS' if correct else 'FAIL'}")
    print(f"  cycles (per PE, {W*B} PEs total):")
    print(f"    cycles_max:   {cyc_max}")
    print(f"    cycles_min:   {cyc_min}")
    print(f"    cycles_mean:  {cyc_mean:.1f}")
    print(f"    cycles_std:   {cyc_std:.1f}")
    print(f"    per-slice max (slowest PE in each slice):")
    for py in range(B):
        print(f"      slice {py}: {int(per_slice_max[py])}")

    if args.json_out:
        record = {
            "batch_size": B,
            "width":      W,
            "M_per_pe":   Mp,
            "K":          K,
            "M":          M,
            "cycles_max":  cyc_max,
            "cycles_min":  cyc_min,
            "cycles_mean": cyc_mean,
            "cycles_std":  cyc_std,
            "per_slice_max": [int(x) for x in per_slice_max.tolist()],
            "max_abs_err":  max_abs_err,
            "mean_abs_err": mean_abs_err,
            "slice_diff":   slice_diff,
            "correct":      bool(correct),
        }
        Path(args.json_out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {args.json_out}")

    return 0 if correct else 1


if __name__ == "__main__":
    sys.exit(main())

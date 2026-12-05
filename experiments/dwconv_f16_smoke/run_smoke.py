"""v1.65 Day 9: dwconv_f16 simfab smoke.

Validates the f16 depthwise Conv sibling against the v1.20 f32 baseline:
  * Compiles + runs at C=64 K=9 (3x3 depthwise, MobileNetV2-canonical)
  * Compares cycle count from TSC counters
  * Validates output against numpy reference at fp16 precision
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


def _pack_f16_pairs(arr):
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even")
    return f16.view(np.uint32)


def _u48(row):
    words = row.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--C",  type=int, default=64)
    p.add_argument("--K",  type=int, default=9)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()
    C, K = args.C, args.K

    if C % 2 or (C * K) % 2:
        raise SystemExit(f"f16 dwconv needs C and C*K even (got C={C} K={K})")

    print(f"v1.65 Day 9 dwconv_f16 smoke: C={C} K={K}")

    rng = np.random.default_rng(args.seed)
    W = (rng.standard_normal((C, K)) * 0.2).astype(np.float16)
    b = (rng.standard_normal(C) * 0.1).astype(np.float16)
    x = (rng.standard_normal((C, K)) * 0.5).astype(np.float16)

    # numpy reference (f32 compute on f16-cast inputs)
    y_ref = (W.astype(np.float32) * x.astype(np.float32)).sum(axis=1) + b.astype(np.float32)

    # Pack: each PE owns K f16 of W, 2 f16 of b (1 real + 1 pad),
    # K f16 of x, 2 f16 of y. Host buffers are [C, K] / [C, 2] flat.
    W_packed = _pack_f16_pairs(W.ravel())
    x_packed = _pack_f16_pairs(x.ravel())
    b_padded = np.zeros((C, 2), dtype=np.float16)
    b_padded[:, 0] = b
    b_packed = _pack_f16_pairs(b_padded.ravel())

    runner = SdkRuntime(args.bindir)
    sW = runner.get_id("W"); sb = runner.get_id("b")
    sx = runner.get_id("x"); sy = runner.get_id("y")
    sts = runner.get_id("tsc_start"); ste = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sW, W_packed, 0, 0, C, 1, K // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb, b_packed, 0, 0, C, 1, 1, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sx, x_packed, 0, 0, C, 1, K // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y_u32 = np.zeros(C, dtype=np.uint32)
    runner.memcpy_d2h(y_u32, sy, 0, 0, C, 1, 1, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((C, 2), dtype=np.uint32)
    tsc_e = np.zeros((C, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sts, 0, 0, C, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, ste, 0, 0, C, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    y = y_u32.view(np.float16).astype(np.float32).reshape(C, 2)[:, 0]
    err = np.abs(y - y_ref)
    max_abs_err = float(err.max())
    ref_scale = float(np.abs(y_ref).max()) + 1e-12
    scaled_err = max_abs_err / ref_scale

    cycles = np.array([_u48(tsc_e[c]) - _u48(tsc_s[c]) for c in range(C)], dtype=np.int64)
    cyc_max = int(cycles.max()); cyc_min = int(cycles.min()); cyc_mean = float(cycles.mean())

    print(f"  max abs err: {max_abs_err:.4e}")
    print(f"  scaled abs err: {scaled_err:.4e}")
    print(f"  cycles (per PE): max={cyc_max} min={cyc_min} mean={cyc_mean:.1f}")
    print(f"  silicon @850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us per launch")

    ok = scaled_err < 0.05
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "C": C, "K": K, "dtype": "fp16",
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "silicon_us": cyc_max / 0.85e9 * 1e6,
            "max_abs_err": max_abs_err, "scaled_abs_err": scaled_err,
            "correctness_pass": ok,
        }, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

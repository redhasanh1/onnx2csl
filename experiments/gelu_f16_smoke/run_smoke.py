"""v1.65 Day 10: GELU polynomial kernel simfab smoke.

Validates polynomial GELU against scipy/numpy reference on x in [-4, 4]
range. Compares cycle count.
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


def gelu_ref(x):
    """Exact GELU via erf — the reference."""
    from scipy.special import erf
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--N",  type=int, default=1)
    p.add_argument("--D",  type=int, default=64)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()
    N, D = args.N, args.D

    if D % 2:
        raise SystemExit(f"D must be even for u32-paired f16 transfer (got {D})")

    print(f"v1.65 Day 10 gelu_f16 smoke: N={N} D={D}")

    rng = np.random.default_rng(args.seed)
    # Uniform on [-4, 4] — the polynomial's design range
    x = rng.uniform(-4.0, 4.0, size=(N, D)).astype(np.float16)
    y_ref = gelu_ref(x.astype(np.float32))

    x_packed = _pack_f16_pairs(x.ravel())

    runner = SdkRuntime(args.bindir)
    sx = runner.get_id("x"); sy = runner.get_id("y")
    sts = runner.get_id("tsc_start"); ste = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sx, x_packed, 0, 0, N, 1, D // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y_u32 = np.zeros(N * (D // 2), dtype=np.uint32)
    runner.memcpy_d2h(y_u32, sy, 0, 0, N, 1, D // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((N, 2), dtype=np.uint32)
    tsc_e = np.zeros((N, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sts, 0, 0, N, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, ste, 0, 0, N, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    y = y_u32.view(np.float16).astype(np.float32).reshape(N, D)
    err = np.abs(y - y_ref)
    max_abs_err = float(err.max())
    mean_abs_err = float(err.mean())
    ref_scale = float(np.abs(y_ref).max()) + 1e-12
    scaled_err = max_abs_err / ref_scale

    cycles = np.array([_u48(tsc_e[n]) - _u48(tsc_s[n]) for n in range(N)], dtype=np.int64)
    cyc_max = int(cycles.max())
    print(f"  max abs err: {max_abs_err:.4e}")
    print(f"  mean abs err: {mean_abs_err:.4e}")
    print(f"  scaled abs err: {scaled_err:.4e}")
    print(f"  cycles_max: {cyc_max}")
    print(f"  silicon @850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us per launch (D={D})")

    # GELU polynomial accuracy bar: max_abs_err < 1e-2 is argmax-stable.
    ok = max_abs_err < 1e-2
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "N": N, "D": D, "dtype": "fp16 (mixed: f32 poly internal)",
            "cycles_max": cyc_max,
            "silicon_us": cyc_max / 0.85e9 * 1e6,
            "max_abs_err": max_abs_err, "mean_abs_err": mean_abs_err,
            "scaled_abs_err": scaled_err, "correctness_pass": ok,
            "_poly_design_range": "x in [-4, 4]",
            "_poly_design_max_abs_err": 6.14e-4,
        }, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

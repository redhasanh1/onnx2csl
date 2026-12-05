"""v1.65 Day 2: multi-PE fused MLP smoke test.

Tests the width-sharded fused Gemm1+ReLU+Gemm2 kernel with intra-slice
all-gather of y1 between the two Gemms.

Compile:
    cslc layout.csl --params=HIDDEN:16,INTER:64,M_per_pe:32,M2_per_pe:8,width:2 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=9,3 --fabric-offsets=4,1 -o out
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
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-paired transfer")
    return f16.view(np.uint32)


def _u48(row):
    words = row.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--HIDDEN", type=int, default=16)
    p.add_argument("--INTER",  type=int, default=64)
    p.add_argument("--width",  type=int, default=2)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()
    H, I, W = args.HIDDEN, args.INTER, args.width
    if I % W != 0 or H % W != 0:
        raise SystemExit(f"HIDDEN ({H}) and INTER ({I}) must both be divisible by width ({W})")
    M_per_pe  = I // W
    M2_per_pe = H // W
    if M_per_pe % 2 or M2_per_pe % 2:
        raise SystemExit(f"M_per_pe ({M_per_pe}) and M2_per_pe ({M2_per_pe}) must be even")

    print(f"v1.65 Day 2 multi-PE fused MLP: HIDDEN={H} INTER={I} width={W} "
          f"(M_per_pe={M_per_pe} M2_per_pe={M2_per_pe})")

    rng = np.random.default_rng(args.seed)
    W1 = (rng.standard_normal((I, H)) * 0.1).astype(np.float16)
    b1 = (rng.standard_normal(I)     * 0.05).astype(np.float16)
    W2 = (rng.standard_normal((H, I)) * 0.1).astype(np.float16)
    b2 = (rng.standard_normal(H)     * 0.05).astype(np.float16)
    x  = rng.standard_normal(H).astype(np.float16)

    y1_ref = np.maximum(
        W1.astype(np.float32) @ x.astype(np.float32) + b1.astype(np.float32), 0.0)
    y2_ref = (W2.astype(np.float32) @ y1_ref + b2.astype(np.float32))

    # === Shard W1: each PE owns M_per_pe rows of W1 (= [M_per_pe, H]).
    # Per-PE storage is col-major: W1_shard[k * M_per_pe + i] = W1[Px*M_per_pe + i, k].
    # Layout in memcpy_h2d for width PEs: shape (1, width, M_per_pe * H).
    W1_shards = W1.reshape(W, M_per_pe, H)             # (Px, i_local, k)
    W1_col = np.ascontiguousarray(W1_shards.transpose(0, 2, 1)).reshape(W, M_per_pe * H)
    W1_packed = _pack_f16_pairs(W1_col.ravel())

    # === Shard W2 similarly: each PE owns M2_per_pe rows of W2 (= [M2_per_pe, I]).
    W2_shards = W2.reshape(W, M2_per_pe, I)
    W2_col = np.ascontiguousarray(W2_shards.transpose(0, 2, 1)).reshape(W, M2_per_pe * I)
    W2_packed = _pack_f16_pairs(W2_col.ravel())

    # === Shard biases ===
    b1_shards = b1.reshape(W, M_per_pe)
    b1_packed = _pack_f16_pairs(b1_shards.ravel())
    b2_shards = b2.reshape(W, M2_per_pe)
    b2_packed = _pack_f16_pairs(b2_shards.ravel())

    # === x replicated to all PEs in the row (memcpy_h2d_rowbcast)
    x_packed = _pack_f16_pairs(x.ravel())

    runner = SdkRuntime(args.bindir)
    sW1 = runner.get_id("W1"); sb1 = runner.get_id("b1")
    sW2 = runner.get_id("W2"); sb2 = runner.get_id("b2")
    sx  = runner.get_id("x");  sy2 = runner.get_id("y2")
    sts = runner.get_id("tsc_start"); ste = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sW1, W1_packed, 0, 0, W, 1, (M_per_pe * H) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb1, b1_packed, 0, 0, W, 1, M_per_pe // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sW2, W2_packed, 0, 0, W, 1, (M2_per_pe * I) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb2, b2_packed, 0, 0, W, 1, M2_per_pe // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d_rowbcast(sx, x_packed, 0, 0, W, 1, H // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y2_u32 = np.zeros(W * (M2_per_pe // 2), dtype=np.uint32)
    runner.memcpy_d2h(y2_u32, sy2, 0, 0, W, 1, M2_per_pe // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((W, 2), dtype=np.uint32)
    tsc_e = np.zeros((W, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sts, 0, 0, W, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, ste, 0, 0, W, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    # Reassemble y2: each PE contributes its M2_per_pe slice. Concatenate.
    y2 = y2_u32.view(np.float16).astype(np.float32).reshape(W, M2_per_pe).ravel()

    err = np.abs(y2 - y2_ref)
    max_abs_err = float(err.max())
    ref_scale = float(np.abs(y2_ref).max()) + 1e-12
    scaled_err = max_abs_err / ref_scale
    print(f"  max abs err: {max_abs_err:.4e}")
    print(f"  scaled abs err (abs/max|y_ref|): {scaled_err:.4e}")

    cycles_max = max(_u48(tsc_e[p]) - _u48(tsc_s[p]) for p in range(W))
    cycles_min = min(_u48(tsc_e[p]) - _u48(tsc_s[p]) for p in range(W))
    print(f"  cycles (per PE): max={cycles_max} min={cycles_min}")
    print(f"  silicon @850MHz: {cycles_max / 0.85e9 * 1e6:.2f} us")

    ok = scaled_err < 0.05
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "HIDDEN": H, "INTER": I, "width": W,
            "M_per_pe": M_per_pe, "M2_per_pe": M2_per_pe, "dtype": "fp16",
            "cycles_max": cycles_max, "cycles_min": cycles_min,
            "silicon_us": cycles_max / 0.85e9 * 1e6,
            "max_abs_err": max_abs_err, "scaled_abs_err": scaled_err,
            "correctness_pass": ok,
        }, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

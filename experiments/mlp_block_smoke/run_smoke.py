"""v1.65 Day 1: single-PE fused MLP smoke test.

Computes y2 = W2 @ ReLU(W1 @ x + b1) + b2 in one launch on one PE.
Validates against numpy reference at fp16 precision.

Compile (run inside the SDK apptainer):
    cslc layout.csl --params=HIDDEN:16,INTER:64 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=8,3 --fabric-offsets=4,1 -o out

Then:
    cs_python run_smoke.py --HIDDEN 16 --INTER 64 --bindir out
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
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()
    H, I = args.HIDDEN, args.INTER

    if (I * H) % 2 or (H * I) % 2 or I % 2 or H % 2:
        raise ValueError(f"f16 fused MLP requires INTER*HIDDEN, INTER, HIDDEN all even (got H={H}, I={I})")

    print(f"v1.65 Day 1 fused MLP smoke: HIDDEN={H} INTER={I}")

    rng = np.random.default_rng(args.seed)
    W1 = (rng.standard_normal((I, H)) * 0.1).astype(np.float16)
    b1 = (rng.standard_normal(I)     * 0.05).astype(np.float16)
    W2 = (rng.standard_normal((H, I)) * 0.1).astype(np.float16)
    b2 = (rng.standard_normal(H)     * 0.05).astype(np.float16)
    x  = rng.standard_normal(H).astype(np.float16)

    # numpy reference at fp16 precision (apples-to-apples).
    y1_ref = np.maximum(
        W1.astype(np.float32) @ x.astype(np.float32) + b1.astype(np.float32), 0.0)
    y2_ref = (W2.astype(np.float32) @ y1_ref + b2.astype(np.float32))

    # Pack column-major: W1[i, k] at offset k*I + i; in numpy that's W1.T.ravel(order='C').
    # Actually W1 has shape [I, H] (rows=output, cols=input). Col-major flat = W1.T.flatten().
    W1_col = np.ascontiguousarray(W1.T).ravel()         # shape [H*I]
    W2_col = np.ascontiguousarray(W2.T).ravel()         # shape [I*H]
    W1_packed = _pack_f16_pairs(W1_col)
    W2_packed = _pack_f16_pairs(W2_col)
    b1_packed = _pack_f16_pairs(b1.ravel())
    b2_packed = _pack_f16_pairs(b2.ravel())
    x_packed  = _pack_f16_pairs(x.ravel())

    runner = SdkRuntime(args.bindir)
    sW1 = runner.get_id("W1"); sb1 = runner.get_id("b1")
    sW2 = runner.get_id("W2"); sb2 = runner.get_id("b2")
    sx  = runner.get_id("x");  sy2 = runner.get_id("y2")
    sts = runner.get_id("tsc_start"); ste = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # Stage all static weights + bias to the single PE (width=1, height=1).
    runner.memcpy_h2d(sW1, W1_packed, 0, 0, 1, 1, (I * H) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb1, b1_packed, 0, 0, 1, 1, I // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sW2, W2_packed, 0, 0, 1, 1, (H * I) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb2, b2_packed, 0, 0, 1, 1, H // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sx,  x_packed,  0, 0, 1, 1, H // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y2_u32 = np.zeros(H // 2, dtype=np.uint32)
    runner.memcpy_d2h(y2_u32, sy2, 0, 0, 1, 1, H // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((1, 2), dtype=np.uint32)
    tsc_e = np.zeros((1, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sts, 0, 0, 1, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, ste, 0, 0, 1, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    y2 = y2_u32.view(np.float16).astype(np.float32)
    err = np.abs(y2 - y2_ref)
    max_abs_err = float(err.max())
    max_rel_err = float((err / (np.abs(y2_ref) + 1e-12)).max())
    print(f"  max abs err: {max_abs_err:.4e}")
    print(f"  max rel err: {max_rel_err:.4e}")

    cycles = _u48(tsc_e[0]) - _u48(tsc_s[0])
    print(f"  cycles (fused launch): {cycles}")
    print(f"  silicon @850MHz: {cycles / 0.85e9 * 1e6:.2f} us")

    # Use abs_err scaled by max(|y2_ref|) -- the "argmax-stable" bar.
    # rel_err alone is unreliable when y2_ref has near-zero entries
    # (denominator ~0 amplifies tiny absolute error). For fused MLP at
    # H=16 I=64 fp16, some y2 outputs sit ~8e-3 in magnitude, making
    # naive rel_err noisy. abs_err / max|y2_ref| is the right metric.
    ref_scale = float(np.abs(y2_ref).max()) + 1e-12
    scaled_err = max_abs_err / ref_scale
    print(f"  scaled abs err (abs/max|y_ref|): {scaled_err:.4e}")
    ok = scaled_err < 0.05
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "HIDDEN": H, "INTER": I, "dtype": "fp16",
            "cycles": int(cycles),
            "silicon_us": cycles / 0.85e9 * 1e6,
            "max_abs_err": max_abs_err, "max_rel_err": max_rel_err,
            "correctness_pass": ok,
            "_storage_per_pe_kb": (I*H + I + H*I + H + H + I + H) * 2 / 1024.0,
        }, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

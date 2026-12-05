#!/usr/bin/env cs_python
"""v0.8.0 prototype host driver: single Gemm with fabin/fabout streaming.

Strategy:
  1. memcpy_h2d W and b to PE (1,0) at session start (persistent weights).
  2. Streaming memcpy_h2d of x to PE (0,0) — the west edge forwards it via
     fabric color Cin to the gemm PE's fabin queue.
  3. Streaming memcpy_d2h of y from PE (2,0) — the east edge has been
     forwarded y by the gemm PE via fabric color Cout.
  4. Compare to numpy reference y = W @ x + b.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime,
    MemcpyDataType,
    MemcpyOrder,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="out", help="cslc output directory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(f"{args.name}/out.json", encoding="utf-8") as f:
        compile_data = json.load(f)
    M = int(compile_data["params"]["M"])
    K = int(compile_data["params"]["K"])
    print(f"M={M} K={K}")

    rng = np.random.default_rng(args.seed)
    W = rng.standard_normal((M, K), dtype=np.float32)
    b = rng.standard_normal(M, dtype=np.float32)
    x = rng.standard_normal(K, dtype=np.float32)

    # W column-major within the single PE (matches the kernel's DSD layout).
    W_col_major = np.ascontiguousarray(W.T).ravel()  # K rows of M each, ravel gives [col*M + row]

    runner = SdkRuntime(args.name)
    sym_W = runner.get_id("W")
    sym_b = runner.get_id("b")

    runner.load()
    runner.run()

    # Stage W and b to the gemm PE at (1, 0).
    runner.memcpy_h2d(
        sym_W, W_col_major,
        1, 0, 1, 1, M * K,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    runner.memcpy_h2d(
        sym_b, b,
        1, 0, 1, 1, M,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )

    # Streaming H2D of x to the west edge (PE 0,0); the fabric carries it east.
    # x is f32 → view as u32 for the 32-bit memcpy lane.
    x_u32 = x.view(np.uint32)
    runner.memcpy_h2d(
        0, x_u32,
        0, 0, 1, 1, K,
        streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=True, order=MemcpyOrder.COL_MAJOR,
    )

    # Streaming D2H of y from the east edge (PE 2,0).
    y_u32 = np.zeros(M, dtype=np.uint32)
    runner.memcpy_d2h(
        y_u32, 1,
        2, 0, 1, 1, M,
        streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.COL_MAJOR,
    )
    y = y_u32.view(np.float32).copy()

    runner.stop()

    y_ref = W @ x + b
    max_abs = float(np.max(np.abs(y_ref - y)))
    print(f"max abs err = {max_abs:.3e}")
    print(f"y[:5]     = {y[:5]}")
    print(f"y_ref[:5] = {y_ref[:5]}")

    if not np.allclose(y_ref, y, atol=1e-4, rtol=1e-4):
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

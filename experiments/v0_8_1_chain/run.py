#!/usr/bin/env cs_python
"""v0.8.1: chained Gemm -> ReLU -> Gemm with on-chip dataflow.

Strategy:
  * memcpy_h2d W_a, b_a, W_b, b_b at session start (persistent weights).
  * Per inference (looped --runs N times):
      - streaming H2D x to the west edge (PE 0,0);
      - the chain runs end-to-end on the fabric (gemm_a fires its WTT for
        each x[k], on the K-th wavelet adds bias + ReLU + streams hidden
        out; gemm_b's WTT fires for each hidden[k], on the K-th wavelet
        adds bias + streams logits to host D2H);
      - streaming D2H of M_b logits.

NOTE: on this SDK + sim, streaming H2D / D2H are issued in nonblock=True
mode, then we call runner.stop() which drains pending I/O. For multiple
inferences in one session we need each H2D/D2H pair to complete before
the next, so we use nonblock=False on the D2H call (it acts as the sync
point) and keep the H2D as nonblock=True so it can pipeline.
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
    parser.add_argument("--name", default="out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    with open(f"{args.name}/out.json", encoding="utf-8") as f:
        compile_data = json.load(f)
    M_a = int(compile_data["params"]["M_a"])
    K_a = int(compile_data["params"]["K_a"])
    M_b = int(compile_data["params"]["M_b"])
    print(f"M_a={M_a} K_a={K_a} M_b={M_b}  (chain: {K_a} -> {M_a} -> {M_b})")

    rng = np.random.default_rng(args.seed)
    W_a = rng.standard_normal((M_a, K_a), dtype=np.float32)
    b_a = rng.standard_normal(M_a, dtype=np.float32)
    W_b = rng.standard_normal((M_b, M_a), dtype=np.float32)
    b_b = rng.standard_normal(M_b, dtype=np.float32)
    x = rng.standard_normal(K_a, dtype=np.float32)

    # Column-major within each PE so column reads via fmacs are contiguous.
    W_a_col_major = np.ascontiguousarray(W_a.T).ravel()
    W_b_col_major = np.ascontiguousarray(W_b.T).ravel()

    runner = SdkRuntime(args.name)
    sym_W_a = runner.get_id("W_a")
    sym_b_a = runner.get_id("b_a")
    sym_W_b = runner.get_id("W_b")
    sym_b_b = runner.get_id("b_b")

    runner.load()
    runner.run()

    # Stage all four weight buffers ONCE at PE (1,0) for gemm_a and (2,0) for gemm_b.
    runner.memcpy_h2d(
        sym_W_a, W_a_col_major,
        1, 0, 1, 1, M_a * K_a,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    runner.memcpy_h2d(
        sym_b_a, b_a,
        1, 0, 1, 1, M_a,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    runner.memcpy_h2d(
        sym_W_b, W_b_col_major,
        2, 0, 1, 1, M_b * M_a,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    runner.memcpy_h2d(
        sym_b_b, b_b,
        2, 0, 1, 1, M_b,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )

    x_u32 = x.view(np.uint32)
    last_y = None
    for _ in range(args.runs):
        runner.memcpy_h2d(
            0, x_u32,
            0, 0, 1, 1, K_a,
            streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
            nonblock=True, order=MemcpyOrder.COL_MAJOR,
        )
        y_u32 = np.zeros(M_b, dtype=np.uint32)
        runner.memcpy_d2h(
            y_u32, 1,
            2, 0, 1, 1, M_b,
            streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
            nonblock=False, order=MemcpyOrder.COL_MAJOR,
        )
        last_y = y_u32.view(np.float32).copy()

    runner.stop()

    # Reference computation.
    h = np.maximum(W_a @ x + b_a, 0.0)
    y_ref = W_b @ h + b_b
    max_abs = float(np.max(np.abs(y_ref - last_y)))
    print(f"runs={args.runs}")
    print(f"  max abs err = {max_abs:.3e}")
    print(f"  y[:5]     = {last_y[:5]}")
    print(f"  y_ref[:5] = {y_ref[:5]}")

    if not np.allclose(y_ref, last_y, atol=1e-4, rtol=1e-4):
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

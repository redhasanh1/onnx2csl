#!/usr/bin/env cs_python
"""v0.9.2 width=4 sharded chain host driver."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime,
    MemcpyDataType,
    MemcpyOrder,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=1)
    args = p.parse_args()

    with open(f"{args.name}/out.json", encoding="utf-8") as f:
        compile_data = json.load(f)
    M_per_pe_0 = int(compile_data["params"]["M_per_pe_0"])
    K_0        = int(compile_data["params"]["K_0"])
    M_1        = int(compile_data["params"]["M_1"])
    M_0_total = 4 * M_per_pe_0
    print(f"K_0={K_0}, M_0={M_0_total} (sharded {M_per_pe_0} x 4), M_1={M_1}")

    rng = np.random.default_rng(args.seed)
    W_0 = rng.standard_normal((M_0_total, K_0), dtype=np.float32)
    b_0 = rng.standard_normal(M_0_total, dtype=np.float32)
    W_1 = rng.standard_normal((M_1, M_0_total), dtype=np.float32)
    b_1 = rng.standard_normal(M_1, dtype=np.float32)
    x = rng.standard_normal(K_0, dtype=np.float32)

    # gemm_0 weight staging: [width=4, M_per_pe_0, K_0] -> column-major per PE.
    W_0_shards = W_0.reshape(4, M_per_pe_0, K_0)
    W_0_col_major = np.transpose(W_0_shards, (0, 2, 1))
    W_0_flat = np.ascontiguousarray(W_0_col_major).ravel()
    b_0_flat = b_0.reshape(4, M_per_pe_0).ravel()

    # gemm_1 weight staging.
    W_1_col_major = np.ascontiguousarray(W_1.T).ravel()

    runner = SdkRuntime(args.name)
    sym_W0 = runner.get_id("W_0")
    sym_b0 = runner.get_id("b_0")
    sym_W1 = runner.get_id("W_1")
    sym_b1 = runner.get_id("b_1")

    runner.load()
    runner.run()

    # Stage W_0 / b_0 across the four gemm_0 PEs (columns 1..4 of the strip).
    runner.memcpy_h2d(
        sym_W0, W_0_flat,
        1, 0, 4, 1, M_per_pe_0 * K_0,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    runner.memcpy_h2d(
        sym_b0, b_0_flat,
        1, 0, 4, 1, M_per_pe_0,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    # gemm_1 sits at column 5.
    runner.memcpy_h2d(
        sym_W1, W_1_col_major,
        5, 0, 1, 1, M_1 * M_0_total,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )
    runner.memcpy_h2d(
        sym_b1, b_1,
        5, 0, 1, 1, M_1,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR,
    )

    x_u32 = x.view(np.uint32)
    last_y = None
    for _ in range(args.runs):
        runner.memcpy_h2d(
            0, x_u32,
            0, 0, 1, 1, K_0,
            streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
            nonblock=True, order=MemcpyOrder.COL_MAJOR,
        )
        y_u32 = np.zeros(M_1, dtype=np.uint32)
        runner.memcpy_d2h(
            y_u32, 1,
            5, 0, 1, 1, M_1,
            streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
            nonblock=False, order=MemcpyOrder.COL_MAJOR,
        )
        last_y = y_u32.view(np.float32).copy()

    runner.stop()

    h = np.maximum(W_0 @ x + b_0, 0.0)
    y_ref = W_1 @ h + b_1
    max_abs = float(np.max(np.abs(y_ref - last_y)))
    print(f"runs={args.runs}  max abs err = {max_abs:.3e}")
    print(f"  y[:5]     = {last_y[:5]}")
    print(f"  y_ref[:5] = {y_ref[:5]}")
    if not np.allclose(y_ref, last_y, atol=1e-3, rtol=1e-3):
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

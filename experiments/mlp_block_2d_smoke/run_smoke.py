"""v1.65 Day 16-2/16-3: 2D-grid fused MLP smoke test with real reduces.

Day 16-3 status: full state machine wired. mpi_y.reduce_fadds + broadcast
sums across rows; mpi_x.reduce_fadds + broadcast sums across cols.
Every PE in row r ends up with the same y_tile[B, H_per_pe] (replicated
across cols). Host reads from col=0 only as the canonical output and
concatenates along r to reconstruct y[B, H].

Usage in WSL: bash compile_tiny_wsl.sh && cs_python run_smoke.py --H 16 --I 32 --B 4 --P_row 2 --P_col 2 --bindir out
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr: np.ndarray) -> np.ndarray:
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 length {f16.size} must be even for u32-paired transfer")
    return f16.view(np.uint32)


def _u48(row):
    w = row.view(np.uint16)
    return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=16)
    p.add_argument("--I", type=int, default=32)
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--P_row", type=int, default=2)
    p.add_argument("--P_col", type=int, default=2)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    H, I, B = args.H, args.I, args.B
    P_row, P_col = args.P_row, args.P_col
    H_per_pe = H // P_row
    I_per_pe = I // P_col

    rng = np.random.default_rng(args.seed)
    x_full  = (rng.standard_normal((B, H))   * 0.5).astype(np.float16)
    W1_full = (rng.standard_normal((H, I))   * 0.1).astype(np.float16)
    b1_full = (rng.standard_normal(I)        * 0.05).astype(np.float16)
    W2_full = (rng.standard_normal((I, H))   * 0.1).astype(np.float16)
    b2_full = (rng.standard_normal(H)        * 0.05).astype(np.float16)

    # Numpy reference (what the full kernel SHOULD produce after Day 16-3):
    z1_ref = (x_full.astype(np.float32) @ W1_full.astype(np.float32)
              + b1_full.astype(np.float32))
    a1_ref = np.maximum(z1_ref, 0.0)
    y_ref  = (a1_ref @ W2_full.astype(np.float32)
              + b2_full.astype(np.float32)).astype(np.float16)

    # Stage per-PE tiles. PE (r, c) has:
    #   W1_tile = W1_full[r*H_per:(r+1)*H_per, c*I_per:(c+1)*I_per]
    #   W2_tile = W2_full[c*I_per:(c+1)*I_per, r*H_per:(r+1)*H_per]
    #   b1_slice = b1_full[c*I_per:(c+1)*I_per]   (col-shared)
    #   b2_slice = b2_full[r*H_per:(r+1)*H_per]   (row-shared)
    #   x_slice  = x_full[:, r*H_per:(r+1)*H_per] (row-shared)
    n_pe = P_row * P_col
    W1_tile = np.zeros((P_row, P_col, H_per_pe, I_per_pe), dtype=np.float16)
    W2_tile = np.zeros((P_row, P_col, I_per_pe, H_per_pe), dtype=np.float16)
    b1_tile = np.zeros((P_row, P_col, I_per_pe), dtype=np.float16)
    b2_tile = np.zeros((P_row, P_col, H_per_pe), dtype=np.float16)
    x_tile  = np.zeros((P_row, P_col, B, H_per_pe), dtype=np.float16)
    for r in range(P_row):
        for c in range(P_col):
            W1_tile[r, c] = W1_full[r*H_per_pe:(r+1)*H_per_pe,
                                     c*I_per_pe:(c+1)*I_per_pe]
            W2_tile[r, c] = W2_full[c*I_per_pe:(c+1)*I_per_pe,
                                     r*H_per_pe:(r+1)*H_per_pe]
            b1_tile[r, c] = b1_full[c*I_per_pe:(c+1)*I_per_pe]
            b2_tile[r, c] = b2_full[r*H_per_pe:(r+1)*H_per_pe]
            x_tile[r,  c] = x_full[:, r*H_per_pe:(r+1)*H_per_pe]

    runner = SdkRuntime(args.bindir)
    sW1 = runner.get_id("W1"); sW2 = runner.get_id("W2")
    sb1 = runner.get_id("b1"); sb2 = runner.get_id("b2")
    sx  = runner.get_id("x");  sy  = runner.get_id("y")
    sts = runner.get_id("tsc_start"); ste = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # Per-PE u32 element counts.
    W1_elems = (H_per_pe * I_per_pe) // 2
    W2_elems = (I_per_pe * H_per_pe) // 2
    b1_elems = I_per_pe // 2
    b2_elems = H_per_pe // 2
    x_elems  = (B * H_per_pe) // 2
    y_elems  = (B * H_per_pe) // 2

    runner.memcpy_h2d(sW1, _pack_f16_pairs(W1_tile.reshape(n_pe, -1).ravel()),
                       0, 0, P_col, P_row, W1_elems, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sW2, _pack_f16_pairs(W2_tile.reshape(n_pe, -1).ravel()),
                       0, 0, P_col, P_row, W2_elems, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb1, _pack_f16_pairs(b1_tile.reshape(n_pe, -1).ravel()),
                       0, 0, P_col, P_row, b1_elems, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sb2, _pack_f16_pairs(b2_tile.reshape(n_pe, -1).ravel()),
                       0, 0, P_col, P_row, b2_elems, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sx, _pack_f16_pairs(x_tile.reshape(n_pe, -1).ravel()),
                       0, 0, P_col, P_row, x_elems, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y_buf = np.zeros(n_pe * y_elems, dtype=np.uint32)
    runner.memcpy_d2h(y_buf, sy, 0, 0, P_col, P_row, y_elems, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((n_pe, 2), dtype=np.uint32)
    tsc_e = np.zeros((n_pe, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sts, 0, 0, P_col, P_row, 2, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, ste, 0, 0, P_col, P_row, 2, streaming=False,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
                       order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    # Reconstruct y: every PE in row r holds the same y_tile[B, H_per_pe]
    # (replicated across cols after mpi_x.broadcast). Read col=0 as the
    # canonical writer and concatenate across rows.
    y_tile = y_buf.view(np.float16).reshape(P_row, P_col, B, H_per_pe)
    starts = np.array([_u48(tsc_s[p]) for p in range(n_pe)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(n_pe)], dtype=np.int64)
    elapsed = ends - starts

    assert np.all(np.isfinite(y_tile)), "non-finite output — kernel may have crashed silently"

    # Concatenate row-replicated outputs.
    y_us = np.concatenate([y_tile[r, 0] for r in range(P_row)], axis=1)
    print(f"shape: y_us {y_us.shape}  y_ref {y_ref.shape}")
    err = np.abs(y_us.astype(np.float32) - y_ref.astype(np.float32))
    max_abs_err = float(err.max())
    mean_abs_err = float(err.mean())
    print(f"per-PE cycles: max={int(elapsed.max())} min={int(elapsed.min())}")
    print(f"max_abs_err vs numpy: {max_abs_err:.4e}")
    print(f"mean_abs_err: {mean_abs_err:.4e}")

    # Replication check: every col in a row should be identical (post-broadcast).
    repl_ok = True
    for r in range(P_row):
        for c in range(1, P_col):
            if not np.array_equal(y_tile[r, c], y_tile[r, 0]):
                repl_ok = False
                break
    print(f"row replication intact: {repl_ok}")

    bar = 0.5  # f16 + cross-PE precision tolerance
    if max_abs_err < bar:
        print(f"PASS: max_abs_err {max_abs_err:.4e} < {bar}")
        return 0
    else:
        print(f"FAIL: max_abs_err {max_abs_err:.4e} >= {bar}")
        print(f"  y_us[0]:  {y_us[0]}")
        print(f"  y_ref[0]: {y_ref[0]}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

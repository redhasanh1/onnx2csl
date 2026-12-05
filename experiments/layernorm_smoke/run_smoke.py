"""Smoke test for the on-PE LayerNorm kernel.

Stages random x, gamma, beta to a 1xN PE strip; launches main();
gathers y; compares to numpy LayerNorm. Also dumps per-PE cycle
counts (max/min/mean) for the v1.17 baseline table.
"""
from __future__ import annotations
import argparse
import os
import struct
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def numpy_layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """[N, D] -> [N, D], per-row LayerNorm. Reference for comparison."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps) * gamma + beta).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--D", type=int, default=8)
    p.add_argument("--bindir", default="out")
    args = p.parse_args()
    N, D = args.N, args.D

    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, D), dtype=np.float32)
    # gamma and beta are shared per-feature across the batch, but our
    # PE memory holds them per-PE — replicate to [N, D] for memcpy.
    gamma_1d = rng.standard_normal(D, dtype=np.float32)
    beta_1d  = rng.standard_normal(D, dtype=np.float32) * 0.1
    gamma = np.tile(gamma_1d, (N, 1))
    beta  = np.tile(beta_1d,  (N, 1))

    runner = SdkRuntime(args.bindir)
    sym_x     = runner.get_id("x")
    sym_gamma = runner.get_id("gamma")
    sym_beta  = runner.get_id("beta")
    sym_y     = runner.get_id("y")
    sym_tsc_s = runner.get_id("tsc_start")
    sym_tsc_e = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # Stage everything per-PE.
    runner.memcpy_h2d(sym_x, x.ravel(), 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_gamma, gamma.ravel(), 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_beta, beta.ravel(), 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y_buf = np.zeros(N * D, dtype=np.float32)
    runner.memcpy_d2h(y_buf, sym_y, 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((N, 2), dtype=np.uint32)
    tsc_e = np.zeros((N, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_tsc_s, 0, 0, N, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, sym_tsc_e, 0, 0, N, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.stop()

    y_us = y_buf.reshape(N, D)
    y_ref = numpy_layernorm(x, gamma, beta, eps=1e-5)

    err = np.abs(y_us - y_ref)
    print(f"shape: us={y_us.shape}  ref={y_ref.shape}")
    print(f"max abs err: {err.max():.2e}")
    print(f"mean abs err: {err.mean():.2e}")
    print(f"match (atol 1e-5): {np.allclose(y_us, y_ref, atol=1e-5)}")
    print(f"match (atol 1e-4): {np.allclose(y_us, y_ref, atol=1e-4)}")

    def _u48(row):
        words = row.view(np.uint16)
        return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)
    starts = np.array([_u48(tsc_s[p]) for p in range(N)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(N)], dtype=np.int64)
    elapsed = ends - starts
    print(f"per-PE cycles: max={int(elapsed.max())} min={int(elapsed.min())} mean={float(elapsed.mean()):.1f}")
    print(f"wall-clock at 850MHz: {float(elapsed.max()) / 0.85e9 * 1e6:.2f} us")
    return 0 if np.allclose(y_us, y_ref, atol=1e-4) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Smoke test for the on-PE LayerNorm kernel — FP16 variant. v1.50.

Stages random x, gamma, beta to a 1xN PE strip (packed as u32 pairs of
f16, since SDK 2.10 rejects MEMCPY_16BIT for blocking memcpy); launches
main(); gathers y; compares to a numpy LayerNorm reference computed on
the f16-cast inputs (apples-to-apples). Also dumps per-PE cycle counts
for the v1.50 benchmark JSON.

Compile (run inside the SDK apptainer):
    cslc layout.csl --params=N:16,D:768,eps_bits:925353900 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=23,3 --fabric-offsets=4,1 -o out

(eps_bits=925353900 is the u32 bit pattern for f32(1e-5). For N=16 the
fabric must be N+7,3 = 23,3.)
"""
from __future__ import annotations
import argparse
import os
import struct
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr: np.ndarray) -> np.ndarray:
    """Cast to f16, view as u32 pairs (little-endian). See emitter.py:280."""
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def numpy_layernorm_f16ref(x_f16: np.ndarray, gamma_f16: np.ndarray, beta_f16: np.ndarray, eps: float) -> np.ndarray:
    """[N, D] -> [N, D]. Reference computed in f32 on the f16-cast inputs.
    This is the apples-to-apples comparison for the kernel: both sides see
    the same lossy f16 input, so the only delta vs the kernel is the f16
    reductions inside the device."""
    x = x_f16.astype(np.float32)
    gamma = gamma_f16.astype(np.float32)
    beta = beta_f16.astype(np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps) * gamma + beta).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=16)
    p.add_argument("--D", type=int, default=768)
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None,
                   help="If set, dump cycles + accuracy stats here.")
    args = p.parse_args()
    N, D = args.N, args.D
    if D % 2:
        raise ValueError("D must be even for f16 u32-packed memcpy.")

    rng = np.random.default_rng(args.seed)
    # Cast inputs to f16 NOW so the host reference sees the same lossy input.
    x_f16 = rng.standard_normal((N, D)).astype(np.float16)
    gamma_1d = rng.standard_normal(D).astype(np.float16)
    beta_1d  = (rng.standard_normal(D) * 0.1).astype(np.float16)
    gamma_f16 = np.tile(gamma_1d, (N, 1))
    beta_f16  = np.tile(beta_1d,  (N, 1))

    # Pack everything to u32 for the 32-bit memcpy path.
    x_u32     = _pack_f16_pairs(x_f16.ravel())
    gamma_u32 = _pack_f16_pairs(gamma_f16.ravel())
    beta_u32  = _pack_f16_pairs(beta_f16.ravel())

    runner = SdkRuntime(args.bindir)
    sym_x     = runner.get_id("x")
    sym_gamma = runner.get_id("gamma")
    sym_beta  = runner.get_id("beta")
    sym_y     = runner.get_id("y")
    sym_tsc_s = runner.get_id("tsc_start")
    sym_tsc_e = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # Per-PE elements in u32 = D / 2 (two f16 per u32).
    elems_per_pe_u32 = D // 2
    runner.memcpy_h2d(sym_x, x_u32, 0, 0, N, 1, elems_per_pe_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_gamma, gamma_u32, 0, 0, N, 1, elems_per_pe_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_beta, beta_u32, 0, 0, N, 1, elems_per_pe_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    y_u32 = np.zeros(N * elems_per_pe_u32, dtype=np.uint32)
    runner.memcpy_d2h(y_u32, sym_y, 0, 0, N, 1, elems_per_pe_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((N, 2), dtype=np.uint32)
    tsc_e = np.zeros((N, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_tsc_s, 0, 0, N, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, sym_tsc_e, 0, 0, N, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.stop()

    y_us = y_u32.view(np.float16).astype(np.float32).reshape(N, D)
    y_ref = numpy_layernorm_f16ref(x_f16, gamma_f16, beta_f16, eps=args.eps)

    err = np.abs(y_us - y_ref)
    rel = err / (np.abs(y_ref) + 1e-12)
    max_abs_err = float(err.max())
    max_rel_err = float(rel.max())

    print(f"shape: us={y_us.shape}  ref={y_ref.shape}")
    print(f"max abs err: {max_abs_err:.4e}")
    print(f"max rel err: {max_rel_err:.4e}")
    print(f"mean abs err: {err.mean():.4e}")

    def _u48(row):
        words = row.view(np.uint16)
        return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)
    starts = np.array([_u48(tsc_s[p]) for p in range(N)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(N)], dtype=np.int64)
    elapsed = ends - starts
    cyc_max = int(elapsed.max())
    cyc_min = int(elapsed.min())
    cyc_mean = float(elapsed.mean())
    print(f"per-PE cycles: max={cyc_max} min={cyc_min} mean={cyc_mean:.1f}")
    print(f"wall-clock at 850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us")

    # 0.1 abs is the v1.50 plan's argmax-stability threshold; if we blow
    # past it the variance identity is unstable and we need the mixed-
    # precision variant.
    ok = max_abs_err < 0.1

    if args.out_json:
        import json
        Path(args.out_json).write_text(json.dumps({
            "N": N, "D": D, "eps": args.eps,
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "max_abs_err_vs_f16_ref": max_abs_err,
            "max_rel_err_vs_f16_ref": max_rel_err,
            "argmax_stable": ok,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Smoke test for the on-PE RMSNorm kernel — FP16 variant. v1.50.

Same harness as experiments/layernorm_f16_smoke/run_smoke.py minus the
beta vector. Reference is computed in f32 on the f16-cast inputs (apples-
to-apples).

Compile (run inside the SDK apptainer):
    cslc layout.csl --params=N:16,D:768,eps_bits:925353900 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=23,3 --fabric-offsets=4,1 -o out

(eps_bits=925353900 = u32(f32(1e-5)). Llama-family typically uses 1e-6
which would be eps_bits=894813629; pass --eps 1e-6 and the matching
bit pattern in commands.sh if you want to stress that.)
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr: np.ndarray) -> np.ndarray:
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def numpy_rmsnorm_f16ref(x_f16: np.ndarray, gamma_f16: np.ndarray, eps: float) -> np.ndarray:
    """[N, D] -> [N, D]. Reference computed in f32 on the f16-cast inputs."""
    x = x_f16.astype(np.float32)
    gamma = gamma_f16.astype(np.float32)
    rms_sq = (x * x).mean(axis=-1, keepdims=True)
    return (x / np.sqrt(rms_sq + eps) * gamma).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=16)
    p.add_argument("--D", type=int, default=768)
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    N, D = args.N, args.D
    if D % 2:
        raise ValueError("D must be even for f16 u32-packed memcpy.")

    rng = np.random.default_rng(args.seed)
    x_f16 = rng.standard_normal((N, D)).astype(np.float16)
    gamma_1d = rng.standard_normal(D).astype(np.float16)
    gamma_f16 = np.tile(gamma_1d, (N, 1))

    x_u32     = _pack_f16_pairs(x_f16.ravel())
    gamma_u32 = _pack_f16_pairs(gamma_f16.ravel())

    runner = SdkRuntime(args.bindir)
    sym_x     = runner.get_id("x")
    sym_gamma = runner.get_id("gamma")
    sym_y     = runner.get_id("y")
    sym_tsc_s = runner.get_id("tsc_start")
    sym_tsc_e = runner.get_id("tsc_end")
    runner.load(); runner.run()

    elems_per_pe_u32 = D // 2
    runner.memcpy_h2d(sym_x, x_u32, 0, 0, N, 1, elems_per_pe_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_gamma, gamma_u32, 0, 0, N, 1, elems_per_pe_u32, streaming=False,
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
    y_ref = numpy_rmsnorm_f16ref(x_f16, gamma_f16, eps=args.eps)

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

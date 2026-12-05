"""v1.62 Day 4: rectangular SUMMA (Option A) simfab correctness smoke.

Drives summa_gemm_f16_rect.csl on a P_col x P_row PE grid where K
shards along X (P_col axis) and B is held full-K per Nt-slice.

Cliff distribution:
  A: M on Y, K on X. PE(Px, Py) holds A[Py*Mt:..., Px*Kt:...] (col-major
     Mt x Kt tile, flattened col-major: A_tile[ik*Mt + im] = A[Py*Mt+im, Px*Kt+ik])
  B: K replicated on Y, N on X. PE(Px, Py) holds B[:, Px*Nt:..(Px+1)*Nt]
     (row-major K_full x Nt: B_local[k*Nt + n] = B[k, Px*Nt + n])
  C: M on Y, N on X. PE(Px, Py) computes C[Py*Mt:..., Px*Nt:...] (col-major Mt x Nt).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr):
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def _u48(row):
    words = row.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--P_row", type=int, default=2)
    p.add_argument("--P_col", type=int, default=4)
    p.add_argument("--Mt",    type=int, default=4)
    p.add_argument("--Kt",    type=int, default=4)
    p.add_argument("--Nt",    type=int, default=4)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed",  type=int, default=7)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    Pr, Pc, Mt, Kt, Nt = args.P_row, args.P_col, args.Mt, args.Kt, args.Nt

    if Pc < Pr:
        raise SystemExit(
            f"Option A requires P_col >= P_row (K shards on wider axis). "
            f"Got P_row={Pr} P_col={Pc}. Transpose the problem if needed."
        )

    M = Pr * Mt
    N = Pc * Nt
    K_full = Pc * Kt
    K = K_full

    if (Mt * Kt) % 2 or (K_full * Nt) % 2 or (Mt * Nt) % 2:
        raise ValueError(
            f"f16 SUMMA-rect requires Mt*Kt, K_full*Nt, Mt*Nt all even "
            f"(Mt={Mt} Kt={Kt} Nt={Nt} K_full={K_full})"
        )
    print(f"SUMMA-rect f16 Option-A smoke: P_row={Pr} P_col={Pc}, "
          f"Mt={Mt} Kt={Kt} Nt={Nt} K_full={K_full}, full M={M} K={K} N={N}")

    rng = np.random.default_rng(args.seed)
    A_f16 = rng.random((M, K)).astype(np.float16)
    B_f16 = rng.random((K, N)).astype(np.float16)
    C_expected = (A_f16.astype(np.float32) @ B_f16.astype(np.float32))

    # === A cliff: PE(Px, Py) gets A[Py*Mt:..., Px*Kt:...] col-major ===
    # A.shape = (M, K) = (Pr*Mt, Pc*Kt). Reshape -> (Pr, Mt, Pc, Kt).
    # Index (Py, im, Px, ik). Want host buffer indexed (Py, Px, ik*Mt + im)
    # so col-major flattening within the tile. Transpose to (Pr, Pc, Kt, Mt).
    A1 = A_f16.astype(np.float32).reshape(Pr, Mt, Pc, Kt)
    A2 = A1.transpose(0, 2, 3, 1)                # (Pr, Pc, Kt, Mt)
    A3 = A2.reshape(Pr, Pc, Mt * Kt)              # per-PE col-major flat
    A_packed = _pack_f16_pairs(A3.ravel())
    A_u32_per_pe = (Mt * Kt) // 2

    # === B cliff: PE(Px, Py) gets B[:, Px*Nt:(Px+1)*Nt] row-major full-K ===
    # B.shape = (K_full, N) = (K_full, Pc*Nt). Reshape -> (K_full, Pc, Nt).
    # Index (k, Px, n_in_tile). Want host buffer (Py, Px, k*Nt + n).
    # So for each Px: build the K_full x Nt slice, then replicate Pr times.
    B_sliced = B_f16.astype(np.float32).reshape(K_full, Pc, Nt)    # (K_full, Pc, Nt)
    B_per_px = B_sliced.transpose(1, 0, 2)                          # (Pc, K_full, Nt)
    B_per_px_flat = B_per_px.reshape(Pc, K_full * Nt)               # (Pc, K_full*Nt) row-major
    # Replicate across Pr rows: (Pr, Pc, K_full*Nt)
    B_replicated = np.broadcast_to(B_per_px_flat[None, :, :], (Pr, Pc, K_full * Nt)).copy()
    B_packed = _pack_f16_pairs(B_replicated.ravel())
    B_u32_per_pe = (K_full * Nt) // 2

    runner = SdkRuntime(args.bindir)
    sym_A = runner.get_id("A"); sym_B = runner.get_id("B"); sym_C = runner.get_id("C")
    sym_ts = runner.get_id("tsc_start"); sym_te = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sym_A, A_packed,
        0, 0, Pc, Pr, A_u32_per_pe, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)
    runner.memcpy_h2d(sym_B, B_packed,
        0, 0, Pc, Pr, B_u32_per_pe, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)

    runner.launch("main", nonblock=False)

    # === C readback: per-PE col-major (Mt, Nt). Layout (Pr, Pc, Nt, Mt). ===
    C_u32_per_pe = (Mt * Nt) // 2
    C_u32 = np.zeros(Pr * Pc * C_u32_per_pe, dtype=np.uint32)
    runner.memcpy_d2h(C_u32, sym_C,
        0, 0, Pc, Pr, C_u32_per_pe, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    tsc_s = np.zeros((Pr * Pc, 2), dtype=np.uint32)
    tsc_e = np.zeros((Pr * Pc, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_ts, 0, 0, Pc, Pr, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    runner.memcpy_d2h(tsc_e, sym_te, 0, 0, Pc, Pr, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    runner.stop()

    C_f16 = C_u32.view(np.float16).astype(np.float32)
    # (Pr, Pc, Nt, Mt) col-major tile -> (Pr, Mt, Pc, Nt) -> (M, N)
    C3 = C_f16.reshape((Pr, Pc, Nt, Mt))
    C2 = C3.transpose(0, 3, 1, 2)
    C  = C2.reshape(M, N)

    err = np.abs(C - C_expected)
    max_abs_err = float(err.max())
    max_rel_err = float((err / (np.abs(C_expected) + 1e-12)).max())
    mean_abs_err = float(err.mean())
    print(f"max abs err:  {max_abs_err:.4e}")
    print(f"max rel err:  {max_rel_err:.4e}")
    print(f"mean abs err: {mean_abs_err:.4e}")

    starts = np.array([_u48(tsc_s[p]) for p in range(Pr * Pc)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(Pr * Pc)], dtype=np.int64)
    elapsed = ends - starts
    cyc_max  = int(elapsed.max());  cyc_min = int(elapsed.min())
    cyc_mean = float(elapsed.mean())
    print(f"per-PE cycles: max={cyc_max} min={cyc_min} mean={cyc_mean:.1f}")
    print(f"silicon-time @850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us")

    ok = max_rel_err < 0.05
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({
            "P_row": Pr, "P_col": Pc, "Mt": Mt, "Kt": Kt, "Nt": Nt,
            "K_full": K_full, "M": M, "K": K, "N": N,
            "dtype": "fp16", "algorithm": "OptionA",
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "max_abs_err": max_abs_err, "max_rel_err": max_rel_err,
            "correctness_pass": ok,
            "_storage_per_pe_kb": (2 * Mt * Kt + K_full * Nt + Mt * Nt) * 2 / 1024.0,
            "_silicon_us": cyc_max / 0.85e9 * 1e6,
        }, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

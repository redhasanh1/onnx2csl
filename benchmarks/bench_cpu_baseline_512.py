"""CPU baseline for the 512x512x512 SUMMA comparison.

Runs numpy A @ B at f32 and f16 (cast in/out) at the same shape SUMMA
ran on simfab. Reports best-of-N timings so warm-up doesn't dominate.
"""
import numpy as np
import time
import json
import sys


def bench(fn, *args, n=20, warmup=3):
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return min(times), float(np.mean(times)), float(np.median(times)), out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    M = K = N = args.size
    rng = np.random.default_rng(7)
    A_f32 = rng.standard_normal((M, K), dtype=np.float32)
    B_f32 = rng.standard_normal((K, N), dtype=np.float32)
    A_f16 = A_f32.astype(np.float16)
    B_f16 = B_f32.astype(np.float16)

    print(f"Shape: {M}x{K}x{N} = {M*K*N:,} MACs")
    print(f"Numpy backend: {np.show_config()}")
    print()

    print("=== fp32 ===")
    t_min, t_mean, t_med, _ = bench(lambda a, b: a @ b, A_f32, B_f32, n=20)
    print(f"min:    {t_min*1000:7.3f} ms")
    print(f"median: {t_med*1000:7.3f} ms")
    print(f"mean:   {t_mean*1000:7.3f} ms")
    f32_min_ms = t_min * 1000

    print()
    print("=== fp16 (compute as fp32, cast in/out) ===")
    def f16_cast(A16, B16):
        return (A16.astype(np.float32) @ B16.astype(np.float32)).astype(np.float16)
    t_min, t_mean, t_med, _ = bench(f16_cast, A_f16, B_f16, n=20)
    print(f"min:    {t_min*1000:7.3f} ms")
    print(f"median: {t_med*1000:7.3f} ms")
    print(f"mean:   {t_mean*1000:7.3f} ms")
    f16_cast_min_ms = t_min * 1000

    out = {
        "shape": [M, K, N],
        "macs": M * K * N,
        "fp32_min_ms": f32_min_ms,
        "fp32_median_ms": t_med * 1000,
        "fp16_cast_min_ms": f16_cast_min_ms,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

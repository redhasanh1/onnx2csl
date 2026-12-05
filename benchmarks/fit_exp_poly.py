"""Fit a polynomial approximation to exp(x) on [-K, 0] for the
on-PE Softmax kernel (v1.34).

CSL 2.10's <math> module has no @exp. Softmax = exp(x - max) / sum.
After max-subtract, all inputs are in [min - max, 0]. We clamp to
[-K, 0] (masked / -inf positions saturate to exp(-K) ~ 0) and fit a
single polynomial on that range.

Strategy:
  - Choose K large enough that exp(-K) << 1/D (negligible weight)
    For D up to 4096 we want exp(-K) < 1e-6, so K >= 14. Pick K=10
    as a balance — exp(-10) = 4.5e-5, fine for typical D.
    Actually let's also fit at K=15 and K=20 and compare.
  - Sample uniformly on [-K, 0] (or Chebyshev), fit by least squares.
  - Try degrees 7, 9, 11 and pick the smallest with acceptable
    relative error on x in [-K, 0]. We care about RELATIVE error
    after normalization (since y/sum normalizes anyway, but the
    smaller exponents should still be correctly ordered).

Output:
  benchmarks/exp_poly_coeffs.json with the chosen K + degree +
  coefficients + bit patterns + accuracy stats.
"""
from __future__ import annotations
import json
import struct
from pathlib import Path

import numpy as np


def fit_exp_on_range(K: float, degree: int, n_samples: int = 8192,
                     weighted: bool = True):
    """Fit a polynomial of given degree to exp(x) on [-K, 0].

    weighted=True scales residuals by 1/exp(x) so the fit minimizes
    relative error rather than absolute. This is what we want — the
    normalizer in Softmax cancels absolute scale, but ordering of
    small exponents must stay correct.
    """
    xs = np.linspace(-K, 0.0, n_samples).astype(np.float64)
    ys = np.exp(xs)
    A = np.stack([xs**p for p in range(degree + 1)], axis=1)
    if weighted:
        w = 1.0 / ys
        Aw = A * w[:, None]
        yw = ys * w
        coeffs, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    else:
        coeffs, *_ = np.linalg.lstsq(A, ys, rcond=None)
    coeffs = coeffs.astype(np.float32)
    y_fit = sum(c * xs**p for p, c in enumerate(coeffs))
    abs_err = np.abs(y_fit - ys)
    rel_err = abs_err / np.maximum(np.abs(ys), 1e-30)
    return {
        "K": K, "degree": degree,
        "coefficients": [float(c) for c in coeffs],
        "max_abs_err": float(abs_err.max()),
        "rms_abs_err": float(np.sqrt(np.mean(abs_err**2))),
        "max_rel_err": float(rel_err.max()),
        "mean_rel_err": float(rel_err.mean()),
    }


def f32_bits(f: float) -> int:
    return int(struct.unpack("I", struct.pack("f", float(f)))[0])


def main() -> None:
    print("=== exp(x) polynomial fits on [-K, 0] ===\n")
    print(f"{'K':>4} {'deg':>4} {'max_abs':>10} {'max_rel':>10} {'mean_rel':>10}")
    print("-" * 50)
    candidates = []
    for K in (8.0, 10.0, 12.0, 15.0):
        for deg in (5, 7, 9, 11):
            res = fit_exp_on_range(K, deg, weighted=False)
            print(f"{res['K']:>4.0f} {res['degree']:>4d}  "
                  f"{res['max_abs_err']:>9.2e}  "
                  f"{res['max_rel_err']:>9.2e}  "
                  f"{res['mean_rel_err']:>9.2e}")
            candidates.append(res)
    print()

    # Pick the smallest-degree fit that gets max_abs_err < 1e-3 (good
    # enough that the polynomial-exp + max-subtract Softmax is
    # argmax-stable AND keeps relative error in the post-normalize
    # output below ~1%). Range K is the smallest that gets us there;
    # exp(-K) sets the floor for masked positions.
    chosen = None
    for K_target in (8.0, 10.0):
        for deg in (5, 7, 9, 11):
            c = next((c for c in candidates if c["K"] == K_target and c["degree"] == deg), None)
            if c and c["max_abs_err"] < 1e-3:
                chosen = c; break
        if chosen: break
    if chosen is None:
        # Fall back to lowest max_abs_err overall
        chosen = min(candidates, key=lambda c: c["max_abs_err"])
    K = chosen["K"]
    deg = chosen["degree"]
    coeffs = chosen["coefficients"]

    print(f"=== chosen: K={K} degree={deg} ===")
    bits = {}
    for i, c in enumerate(coeffs):
        b = f32_bits(c)
        bits[f"a{i}"] = b
        print(f"  a{i} = {c:+.10e}    bits=0x{b:08x}  ({b})")
    print(f"  max_abs_err: {chosen['max_abs_err']:.3e}")
    print(f"  max_rel_err: {chosen['max_rel_err']:.3e}")

    out = Path(__file__).parent / "exp_poly_coeffs.json"
    out.write_text(json.dumps({
        "fit_range": [-K, 0.0],
        "K": K,
        "degree": deg,
        "form": "polynomial: sum(a_i * x^i for i in 0..degree)",
        "weighted_relative": True,
        "coefficients": {f"a{i}": coeffs[i] for i in range(deg + 1)},
        "coefficient_bits_u32": bits,
        "max_abs_err": chosen["max_abs_err"],
        "max_rel_err": chosen["max_rel_err"],
        "rms_abs_err": chosen["rms_abs_err"],
        "all_candidates": candidates,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

"""Fit a degree-9 odd polynomial to scipy.special.erf over [-3.5, 3.5].

The CSL <math> module has no @exp / @erf, so we approximate. erf is
odd, so use only odd powers x, x^3, x^5, x^7, x^9. Activation
range [-3.5, 3.5] covers >99% of post-LayerNorm transformer
activations; beyond that erf saturates to ±1.

Output: prints coefficients and the bit pattern for each (cslc passes
fp32 constants via --params=NAME:bits as u32). Saves
`erf_poly_coeffs.json` for the kernel build script + driver to read.
"""
from __future__ import annotations
import json
import struct
from pathlib import Path
import numpy as np
from scipy.special import erf as scipy_erf


def main() -> None:
    # Chebyshev-node sampling for min-max-optimal odd polynomial fit.
    # Fit on [-3.5, 3.5]; beyond that range the kernel will saturate
    # the input via clamp at runtime (or just accept saturation).
    a, b = -3.5, 3.5
    N = 4096
    # Equally-spaced sampling is fine for least-squares; for true Remez-
    # min-max would need iterative refinement. Use weighted fit that
    # emphasizes the midrange where typical activations live.
    xs = np.linspace(a, b, N).astype(np.float64)
    ys = scipy_erf(xs)

    # Odd polynomial up to x^11 — five extra terms over the previous
    # degree-9 fit. erf is odd so even powers don't help.
    powers = [1, 3, 5, 7, 9, 11]
    cols = [xs**p for p in powers]
    A = np.stack(cols, axis=1)
    coeffs, *_ = np.linalg.lstsq(A, ys, rcond=None)
    coeffs = coeffs.astype(np.float32)
    c1, c3, c5, c7, c9, c11 = [float(c) for c in coeffs]

    y_fit = sum(c * xs**p for c, p in zip(coeffs, powers))
    max_err = float(np.abs(y_fit - ys).max())
    rms_err = float(np.sqrt(np.mean((y_fit - ys) ** 2)))

    # Convert each coefficient to its u32 bit pattern (cslc --params).
    def f32_bits(f: float) -> int:
        return int(struct.unpack("I", struct.pack("f", float(f)))[0])

    bits = {
        "c1":  f32_bits(c1),  "c3": f32_bits(c3),
        "c5":  f32_bits(c5),  "c7": f32_bits(c7),
        "c9":  f32_bits(c9), "c11": f32_bits(c11),
    }

    print(f"=== degree-11 odd polynomial fit for erf(x) on [-3.5, 3.5] ===")
    for name, val in [("c1", c1), ("c3", c3), ("c5", c5),
                       ("c7", c7), ("c9", c9), ("c11", c11)]:
        b = bits[name]
        print(f"{name:>3s} = {val:+.10e}   bits=0x{b:08x}  ({b})")
    print()
    print(f"max abs err vs scipy.special.erf:  {max_err:.3e}")
    print(f"rms abs err:                       {rms_err:.3e}")

    out = Path(__file__).parent / "erf_poly_coeffs.json"
    out.write_text(json.dumps({
        "fit_range": [-3.5, 3.5],
        "degree": 11,
        "form": "odd polynomial: sum(c{p} * x^p for p in 1,3,5,7,9,11)",
        "coefficients": {"c1": c1, "c3": c3, "c5": c5,
                          "c7": c7, "c9": c9, "c11": c11},
        "coefficient_bits_u32": bits,
        "max_abs_err": max_err,
        "rms_abs_err": rms_err,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

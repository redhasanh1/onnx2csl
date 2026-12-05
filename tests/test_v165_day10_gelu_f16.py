"""v1.65 Day 10: on-PE GELU polynomial kernel.

Validates polynomial coefficients (degree-7 fit of Q(u) where
GELU(x) = 0.5*x + 0.5*x^2 * Q(x^2)) and kernel structure.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy.special import erf

REPO = Path(__file__).resolve().parent.parent
KER  = REPO / "onnx2csl" / "kernels"


def _strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_gelu_f16_files_exist():
    assert (KER / "gelu_f16.csl").exists()
    assert (KER / "gelu_f16_layout.csl").exists()


def test_gelu_kernel_takes_8_coefficient_params():
    """Degree-7 Q(u) polynomial requires 8 coefficients (q0..q7).
    Catches accidental coefficient-count mismatch with the host driver."""
    code = _strip_comments((KER / "gelu_f16.csl").read_text())
    for i in range(8):
        assert f"param q{i}_bits: u32" in code, f"missing q{i}_bits param"


def test_gelu_kernel_uses_horner_evaluation():
    """Horner's method: 7 fmuls + 6 fadds (one per coefficient from
    q1 down to q0, with q7 as the initial fmacs)."""
    code = _strip_comments((KER / "gelu_f16.csl").read_text())
    # q7 enters via fmacs scalar broadcast; the rest are paired fmuls/fadds.
    assert "@fmacs(acc_dsd" in code
    fmuls_count = code.count("@fmuls(acc_dsd")
    fadds_count = code.count("@fadds(acc_dsd")
    # 7 fmuls (one per recurrence step including the final 0.5*x^2 multiply)
    # 6 fadds (one per non-leading coefficient)
    assert fmuls_count >= 6, f"expected >=6 @fmuls(acc_dsd, got {fmuls_count}"
    assert fadds_count >= 6, f"expected >=6 @fadds(acc_dsd, got {fadds_count}"


def test_gelu_kernel_is_mixed_precision():
    """f16 I/O at the host boundary, f32 internally for the polynomial
    body — same pattern as erf_f16 / softmax_f16."""
    code = _strip_comments((KER / "gelu_f16.csl").read_text())
    assert "var x: [D]f16" in code  # input is f16
    assert "var y: [D]f16" in code  # output is f16
    assert "var x_f32: [D]f32" in code  # internal cast scratch
    assert "var xsq:   [D]f32" in code or "var xsq: [D]f32" in code
    assert "var acc:   [D]f32" in code or "var acc: [D]f32" in code


def test_gelu_kernel_does_final_assembly():
    """y = 0.5*x + 0.5*x^2 * Q(x^2). The kernel must:
      1) compute Q(x^2) via Horner -> acc
      2) multiply by 0.5*x^2 (xsq * acc, then * 0.5)
      3) add 0.5 * x_f32
      4) cast back to f16"""
    code = _strip_comments((KER / "gelu_f16.csl").read_text())
    # The 0.5*x_f32 + acc step
    assert "half * x_f32[i] + acc[i]" in code
    # Cast back to f16
    assert "@as(f16," in code
    # Multiply by 0.5 somewhere
    assert "0.5" in code


def test_gelu_polynomial_coefficients_recover_true_function():
    """Pure-Python check: the documented coefficients (from the
    derivation script) must reproduce GELU on [-4, 4] within 1e-3."""
    coeffs_bits = [
        1061961879,  # q0
        3188192363,  # q1
        1017172652,  # q2
        3138365315,  # q3
        960060539,   # q4
        3072321092,  # q5
        883021198,   # q6
        2978959616,  # q7
    ]
    coeffs = [struct.unpack('f', struct.pack('I', b))[0] for b in coeffs_bits]
    x = np.linspace(-4.0, 4.0, 2001)
    u = x ** 2
    q = sum(c * u**k for k, c in enumerate(coeffs))
    gelu_poly = 0.5 * x + 0.5 * (x ** 2) * q
    gelu_true = 0.5 * x * (1 + erf(x / np.sqrt(2)))
    err = np.abs(gelu_poly - gelu_true).max()
    assert err < 1e-3, f"polynomial max_abs_err {err} > 1e-3 — coefficients may have drifted"


def test_gelu_layout_takes_strip_width():
    """Layout takes N (strip width) and D (per-PE vector length).
    Catches accidental hardcoding."""
    layout = (KER / "gelu_f16_layout.csl").read_text()
    assert "param N: u16" in layout
    assert "param D: u16" in layout
    assert "@set_rectangle(N, 1)" in layout


def test_gelu_layout_exports_f16_io():
    layout = (KER / "gelu_f16_layout.csl").read_text()
    assert '@export_name("x", [*]f16, true)' in layout
    assert '@export_name("y", [*]f16, true)' in layout
    assert '@export_name("tsc_start", [*]u16, true)' in layout
    assert '@export_name("tsc_end",   [*]u16, true)' in layout


def test_gelu_layout_threads_all_8_coefficients():
    """Coefficient bits flow layout->kernel via @set_tile_code. All 8
    must propagate or the kernel sees zero where a coefficient should be."""
    layout = (KER / "gelu_f16_layout.csl").read_text()
    for i in range(8):
        assert f".q{i}_bits = q{i}_bits" in layout, f"layout drops q{i}_bits"

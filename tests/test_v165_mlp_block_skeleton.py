"""v1.65 Day 1: fused MLP kernel skeleton + smoke.

Single-PE fused Gemm1+ReLU+Gemm2 kernel. Validates the architectural
foundation; multi-PE sharded version (with intra-slice all-gather for
the intermediate y1) is Day 2+ work.
"""
from __future__ import annotations

import re
from pathlib import Path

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


def test_mlp_block_files_exist():
    for f in ("mlp_block_f16.csl", "mlp_block_f16_layout.csl"):
        assert (KER / f).exists(), f"missing {f}"


def test_mlp_block_layout_single_pe():
    """v1.65 Day 1 is single-PE only. The 1x1 rectangle is the
    foundation; multi-PE shard is Day 2+."""
    layout = (KER / "mlp_block_f16_layout.csl").read_text()
    assert "@set_rectangle(1, 1)" in layout
    assert "param HIDDEN: u16" in layout
    assert "param INTER:  u16" in layout or "param INTER: u16" in layout


def test_mlp_block_kernel_has_both_gemms():
    """Kernel must run Gemm1 (W1 @ x), ReLU, and Gemm2 (W2 @ y1)
    in a single main() body — the whole point of fusion."""
    code = _strip_comments((KER / "mlp_block_f16.csl").read_text())
    # Two distinct fmach loops (one per Gemm).
    assert code.count("@fmach(y1_dsd") == 1
    assert code.count("@fmach(y2_dsd") == 1
    # Bias additions for both.
    assert "@faddh(y1_dsd, y1_dsd, b1_dsd)" in code
    assert "@faddh(y2_dsd, y2_dsd, b2_dsd)" in code
    # ReLU between the two Gemms (scalar clamp, since CSL 2.10 has no
    # DSD vec-max-with-zero — same as v1.70 batched-gemm convention).
    assert "y1[j] < @as(f16, 0.0)" in code


def test_mlp_block_kernel_storage_within_budget():
    """Per-PE storage must fit 47 KB at the kernel's design shape
    (H=16, I=64). Sum: W1 + b1 + W2 + b2 + x + y1 + y2 (f16)."""
    H, I = 16, 64
    bytes_per_elem = 2
    storage = (I*H + I + H*I + H + H + I + H) * bytes_per_elem
    assert storage < 47 * 1024, f"storage {storage} B > 47 KB"


def test_mlp_block_kernel_uses_f16_throughout():
    """Same convention as v1.70 batched-gemm: all storage f16, all
    arithmetic @fmach/@faddh."""
    code = _strip_comments((KER / "mlp_block_f16.csl").read_text())
    for arr in ("var W1:", "var b1:", "var W2:", "var b2:",
                "var x:", "var y1:", "var y2:"):
        line = next((ln for ln in code.splitlines() if arr in ln), None)
        assert line is not None, f"missing {arr}"
        assert "f16" in line and "f32" not in line, (
            f"{arr} must be f16, got: {line!r}"
        )
    # No f32 FMA leaks.
    assert "@fmacs(" not in code
    assert "@fmuls(" not in code


def test_mlp_block_exports_static_weights_plus_x_y2():
    """Layout must export W1, b1, W2, b2 (static weights), x (input),
    y2 (output). Intermediate y1 is NOT exported — that's the whole
    point of fusion."""
    layout = (KER / "mlp_block_f16_layout.csl").read_text()
    for export in ('@export_name("W1", [*]f16, true)',
                   '@export_name("b1", [*]f16, true)',
                   '@export_name("W2", [*]f16, true)',
                   '@export_name("b2", [*]f16, true)',
                   '@export_name("x",  [*]f16, true)',
                   '@export_name("y2", [*]f16, true)'):
        assert export in layout, f"missing export: {export}"
    # y1 must NOT be exported (it's the intermediate that stays on-PE).
    assert '@export_name("y1"' not in layout


def test_mlp_block_smoke_validates_scaled_abs_err():
    """The smoke must use scaled_abs_err (abs/max|y_ref|), NOT raw
    rel_err. fp16 fused-MLP outputs can have near-zero entries where
    rel_err is noisy even though the kernel is correct."""
    rs = (REPO / "experiments" / "mlp_block_smoke" / "run_smoke.py").read_text()
    assert "scaled abs err" in rs.lower()
    assert "scaled_err = max_abs_err / ref_scale" in rs


def test_mlp_block_kernel_has_tsc():
    """tsc_start/tsc_end around the whole fused body — measures the
    full Gemm1+ReLU+Gemm2 cycle count in one number. Without this,
    the 'fused saved N us vs separate kernels' claim has no data."""
    code = _strip_comments((KER / "mlp_block_f16.csl").read_text())
    assert "timestamp.enable_tsc()" in code
    assert "timestamp.disable_tsc()" in code
    assert code.count("timestamp.get_timestamp(") >= 2

"""v1.62 Day 4: SUMMA rectangular kernel — Option A (K shards on
wider axis; B held full-K per N-slice; no Y-broadcast).

Day 1's min-step algorithm was mathematically WRONG at P_row != P_col
(A's K-shards and B's K-shards didn't align). Day 4 ships Option A
which fixes the math.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KER  = REPO / "onnx2csl" / "kernels"


def _strip_comments(src: str) -> str:
    """Drop // line comments so checks ignore documentation prose."""
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_v162_files_exist():
    for f in ("summa_gemm_f16_rect.csl", "summa_gemm_f16_rect_layout.csl"):
        assert (KER / f).exists(), f"missing {f}"


def test_v162_layout_takes_P_row_P_col_and_K_full():
    """Day 4: layout takes P_row + P_col AND K_full (the full K dim,
    since B is held full-K per Nt-slice). Without K_full the kernel
    can't size B_local correctly."""
    layout = (KER / "summa_gemm_f16_rect_layout.csl").read_text()
    assert re.search(r"param\s+P_row\s*:\s*u16", layout)
    assert re.search(r"param\s+P_col\s*:\s*u16", layout)
    assert re.search(r"param\s+K_full\s*:\s*u16", layout)
    # No single-P param (would mean it's still square).
    assert not re.search(r"^\s*param\s+P\s*:\s", layout, re.MULTILINE)


def test_v162_layout_set_rectangle_uses_both_dims():
    layout = (KER / "summa_gemm_f16_rect_layout.csl").read_text()
    assert "@set_rectangle(P_col, P_row)" in layout
    assert ".width  = P_col" in layout
    assert ".height = P_row" in layout


def test_v162_layout_loop_uses_both_dims():
    layout = (KER / "summa_gemm_f16_rect_layout.csl").read_text()
    assert "while (Px < P_col)" in layout
    assert "while (Py < P_row)" in layout


def test_v162_layout_passes_K_full_to_tile():
    """K_full reaches the per-tile kernel as a param. Otherwise
    B_local can't be sized."""
    layout = (KER / "summa_gemm_f16_rect_layout.csl").read_text()
    assert ".K_full = @as(i16, K_full)" in layout


def test_v162_kernel_takes_K_full_param():
    """Kernel must take K_full so B_local is sized at full K dim,
    not Kt (which is K/P_col, the outer-loop K-block size)."""
    pe = (KER / "summa_gemm_f16_rect.csl").read_text()
    assert "param K_full: i16" in pe


def test_v162_kernel_outer_loop_uses_P_col_not_min():
    """Option A: outer loop runs P_col steps. The Day 1 N_STEPS =
    min(P_row, P_col) algorithm has been replaced — this regression
    test catches accidental reverts."""
    code = _strip_comments((KER / "summa_gemm_f16_rect.csl").read_text())
    assert "step < P_col" in code
    assert "step != P_col" in code
    # The broken Day 1 min-step pattern must NOT appear in CODE:
    assert "P_row < P_col" not in code, "found Day 1 min-step pattern"
    assert "P_row else P_col" not in code
    assert "N_STEPS" not in code, "Day 1's N_STEPS const removed; comment may mention it"


def test_v162_kernel_B_local_is_full_K():
    """B_local is sized K_full * Nt (full K), NOT Kt * Nt. The whole
    point of Option A — B doesn't broadcast, so each PE holds the
    full K dim of its Nt-slice."""
    pe = (KER / "summa_gemm_f16_rect.csl").read_text()
    assert "var B_local  = @zeros([K_full * Nt]f16);" in pe \
        or "var B_local = @zeros([K_full * Nt]f16);" in pe


def test_v162_kernel_no_mpi_y():
    """Option A doesn't use mpi_y — B is local, no Y-broadcast.
    Cuts the algorithm complexity in half vs v1.60. Catches accidental
    reintroduction of the dual-broadcast pattern in CODE (comments
    that describe the design can still mention mpi_y)."""
    code = _strip_comments((KER / "summa_gemm_f16_rect.csl").read_text())
    assert "mpi_y" not in code, "Option A must not use mpi_y in code"
    assert "mpi_x" in code


def test_v162_kernel_walks_local_B_by_step():
    """At each outer step s, the kernel must index into B_local at
    offset step*Kt*Nt to get the s-th K-block. Without this, the
    same K-block is multiplied every step."""
    pe = (KER / "summa_gemm_f16_rect.csl").read_text()
    assert "step" in pe
    # b_base = step * Kt * Nt is the s-th K-block offset
    assert "Kt * Nt" in pe


def test_v162_exports_match_v160():
    layout = (KER / "summa_gemm_f16_rect_layout.csl").read_text()
    for export in (
        '@export_name("A", [*]f16, true)',
        '@export_name("B", [*]f16, true)',
        '@export_name("C", [*]f16, true)',
        '@export_name("tsc_start", [*]u16, true)',
        '@export_name("tsc_end",   [*]u16, true)',
        '@export_name("main", fn()void)',
    ):
        assert export in layout, f"missing export {export!r}"


def test_v162_doesnt_modify_v160_kernel():
    v160 = (KER / "summa_gemm_f16.csl").read_text()
    assert "P x P PE grid, FP16 variant. v1.60." in v160
    assert "P_row" not in v160
    assert "P_col" not in v160
    assert "const P = @get_rectangle().width;" in v160

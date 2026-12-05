"""v1.65 Day 2: multi-PE fused MLP — Gemm1+ReLU+allgather+Gemm2.

Validates the algorithm extension over Day 1 (single-PE). Width=2 and
width=4 simfab runs both PASSED with scaled_abs_err 1.1e-3.
"""
from __future__ import annotations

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


def test_v165_multi_files_exist():
    for f in ("mlp_block_multi_f16.csl", "mlp_block_multi_f16_layout.csl"):
        assert (KER / f).exists()


def test_v165_layout_takes_width_and_per_pe_dims():
    """Layout exposes width + M_per_pe + M2_per_pe params."""
    layout = (KER / "mlp_block_multi_f16_layout.csl").read_text()
    assert "param width:" in layout
    assert "param M_per_pe:" in layout
    assert "param M2_per_pe:" in layout
    assert "@set_rectangle(width, 1)" in layout


def test_v165_kernel_imports_collectives_2d():
    """The allgather between Gemm1 and Gemm2 requires the c2d module.
    Day 1 single-PE didn't need it."""
    pe = (KER / "mlp_block_multi_f16.csl").read_text()
    assert "<collectives_2d/pe>" in pe
    assert "param c2d_params;" in pe


def test_v165_kernel_has_allgather_loop():
    """The defining feature: an allgather loop that iterates `width`
    times, each step broadcasting one PE's y1 slice."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    assert "allgather_step" in code
    assert "fn run_allgather_step()" in code
    assert "mpi_x.broadcast(allgather_step" in code
    assert "allgather_step < @as(u16, WIDTH)" in code


def test_v165_kernel_routes_x_done_to_gemm2():
    """After all `width` allgather steps complete, control transfers
    to the gemm2 task. Without this, Gemm2 never runs."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    assert "@activate(gemm2_task_id)" in code


def test_v165_kernel_copies_local_to_full_before_allgather():
    """Before starting the allgather loop, each PE must copy its OWN
    y1_local slice into y1_full at its offset. Otherwise the source
    PE's own slice is missing from y1_full after the gather."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    assert "y1_full[@as(i32, px) * @as(i32, M_per_pe) + c] = y1_local[c]" in code


def test_v165_kernel_y1_local_size_is_M_per_pe():
    """y1_local is the per-PE Gemm1 output slice [M_per_pe]; y1_full
    is the post-allgather full [INTER] buffer. Mixing these up means
    Gemm2 reads partial data."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    assert "var y1_local: [M_per_pe]f16" in code
    assert "var y1_full:  [INTER]f16" in code or "var y1_full: [INTER]f16" in code


def test_v165_kernel_gemm1_uses_local_W1_and_b1():
    """Gemm1 must use W1_shard (per-PE M_per_pe rows of W1) and
    b1_shard (per-PE slice of b1), NOT the full W1/b1."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    assert "W1_shard" in code
    assert "b1_shard" in code
    assert "@fmach(y1_local_dsd" in code  # accumulate into y1_local, not y1_full
    # b1 add uses the local DSD into y1_local.
    assert "@faddh(y1_local_dsd, y1_local_dsd, b1_dsd)" in code


def test_v165_kernel_gemm2_uses_y1_full():
    """Gemm2 must read from y1_full (the post-allgather buffer).
    If it reads y1_local, output is wrong (only this PE's slice)."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    # Gemm2's column-loop is over INTER (full inner dim, after allgather).
    assert "for (@range(i16, INTER)) |k|" in code
    assert "y1_full[k]" in code


def test_v165_kernel_doesnt_use_mpi_y():
    """Multi-PE fused MLP uses a 1-D fabric (width × 1). Only mpi_x
    is needed; mpi_y would be a config mistake."""
    code = _strip_comments((KER / "mlp_block_multi_f16.csl").read_text())
    assert "mpi_y" not in code


def test_v165_day1_kernel_untouched():
    """Day 1 single-PE kernel remains as the known-good baseline.
    Day 2 multi-PE is a NEW file, not a rewrite."""
    d1 = (KER / "mlp_block_f16.csl").read_text()
    assert "@set_rectangle(1, 1)" not in d1  # Day 1 kernel doesn't have layout
    assert "param HIDDEN" in d1
    assert "param INTER" in d1
    # Day 1 doesn't import collectives.
    assert "collectives_2d" not in d1
    assert "allgather" not in d1


def test_v165_multi_smoke_validates_scaled_err():
    """Multi-PE smoke uses the same scaled_abs_err criterion as
    Day 1 (rel_err is unreliable for fp16 outputs near zero)."""
    rs = (REPO / "experiments" / "mlp_block_multi_smoke" / "run_smoke.py").read_text()
    assert "scaled abs err" in rs.lower()
    assert "scaled_err = max_abs_err / ref_scale" in rs

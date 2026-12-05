"""SUMMA Day 1 skeleton check. Day 1 ships kernel files + smoke harness;
Day 3 will run them on simfab. These tests verify static structure
without needing the SDK.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_summa_kernel_files_exist():
    """The Day 1 deliverable: kernel + layout + smoke harness all present."""
    paths = [
        REPO / "onnx2csl" / "kernels" / "summa_gemm.csl",
        REPO / "onnx2csl" / "kernels" / "summa_gemm_layout.csl",
        REPO / "experiments" / "summa_smoke" / "layout.csl",
        REPO / "experiments" / "summa_smoke" / "pe_program.csl",
        REPO / "experiments" / "summa_smoke" / "run_smoke.py",
        REPO / "docs" / "summa_design.md",
    ]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"missing Day 1 files: {missing}"


def test_summa_kernel_uses_collectives_2d():
    """The kernel should import collectives_2d/pe and use mpi_x/mpi_y
    broadcast (the whole point of SUMMA on the WSE). Catches accidental
    copy-paste of the row-sharded gemm.csl as the SUMMA kernel."""
    pe = (REPO / "onnx2csl" / "kernels" / "summa_gemm.csl").read_text()
    assert "<collectives_2d/pe>" in pe, "SUMMA kernel must import collectives_2d/pe"
    assert "mpi_x.broadcast" in pe and "mpi_y.broadcast" in pe, (
        "SUMMA kernel must call mpi_x.broadcast + mpi_y.broadcast"
    )
    # Tail-recursion structure: P-step loop via main() recursion.
    assert "if (step != P)" in pe, "expected P-step recursion via main()"
    assert "@activate(EXIT)" in pe, "expected EXIT activation after final step"


def test_summa_layout_is_square_grid():
    """Day 1 ships SQUARE P x P grids only. Non-square is v1.61."""
    layout = (REPO / "onnx2csl" / "kernels" / "summa_gemm_layout.csl").read_text()
    assert "@set_rectangle(P, P)" in layout, "Day 1 SUMMA must be P x P"
    # Both A and B exports must be present (memcpy framework).
    for name in ('"A"', '"B"', '"C"'):
        assert f'@export_name({name}, [*]f32, true)' in layout


def test_summa_kernel_and_smoke_match():
    """The smoke harness's pe_program.csl is a copy of the project's
    summa_gemm.csl. Day 1 keeps them in sync; Day 2 may diverge if we
    add per-step profiling checkpoints to the project kernel only."""
    proj = (REPO / "onnx2csl" / "kernels" / "summa_gemm.csl").read_text()
    smoke = (REPO / "experiments" / "summa_smoke" / "pe_program.csl").read_text()
    # Both should have the broadcast calls + the local gemm DSD pattern.
    for marker in ("mpi_x.broadcast", "mpi_y.broadcast", "@fmacs(C_dsd"):
        assert marker in proj, f"project kernel missing marker {marker!r}"
        assert marker in smoke, f"smoke kernel missing marker {marker!r}"


def test_summa_f16_kernel_files_exist():
    """f16 SUMMA variant — Hasan's fix to the SRAM-overflow blocker
    (fp32 doesn't fit at Mt=Kt=Nt=64; fp16 halves storage to 40 KB)."""
    paths = [
        REPO / "onnx2csl" / "kernels" / "summa_gemm_f16.csl",
        REPO / "onnx2csl" / "kernels" / "summa_gemm_f16_layout.csl",
        REPO / "experiments" / "summa_smoke_f16" / "layout.csl",
        REPO / "experiments" / "summa_smoke_f16" / "pe_program.csl",
        REPO / "experiments" / "summa_smoke_f16" / "run_smoke.py",
    ]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"missing f16 SUMMA files: {missing}"


def test_summa_f16_uses_fmach_and_f16_storage():
    """f16 variant must use @fmach (4/cycle vs 2/cycle for fmacs) and
    f16 storage; otherwise it's a copy-paste bug, not the f16 win."""
    pe = (REPO / "onnx2csl" / "kernels" / "summa_gemm_f16.csl").read_text()
    # Storage decls must be f16.
    for buf in ("A_tile", "B_tile", "C_tile", "A_buffer", "B_buffer"):
        # Looking for "var <buf> = @zeros([... ]f16)"
        pattern_lines = [ln for ln in pe.splitlines() if f"var {buf} =" in ln]
        assert pattern_lines, f"missing var {buf} declaration"
        assert "f16" in pattern_lines[0] and "f32" not in pattern_lines[0], (
            f"{buf} must be f16, got: {pattern_lines[0]!r}"
        )
    # FMA is the f16 builtin.
    assert "@fmach(" in pe, "expected @fmach (f16 FMA)"
    assert "@fmacs(" not in pe, "f16 SUMMA must NOT use @fmacs"
    # Broadcast count is element_count / 2 (two f16 per u32 word).
    assert "(Mt * Kt) / 2" in pe and "(Kt * Nt) / 2" in pe, (
        "f16 broadcast count must be element_count / 2 for u32-paired transfer"
    )


def test_summa_f16_layout_exports_f16():
    """The f16 layout exports A/B/C as [*]f16 — host driver does the
    pack/unpack via _pack_f16_pairs."""
    layout = (REPO / "onnx2csl" / "kernels" / "summa_gemm_f16_layout.csl").read_text()
    for name in ('"A"', '"B"', '"C"'):
        line = next((ln for ln in layout.splitlines() if f"@export_name({name}" in ln), None)
        assert line is not None, f"missing export for {name}"
        assert "[*]f16" in line, f"{name} export should be [*]f16, got: {line!r}"
    # Square grid still required.
    assert "@set_rectangle(P, P)" in layout


def test_summa_f16_smoke_packs_f16_pairs():
    """The f16 smoke harness uses _pack_f16_pairs (the v1.49 helper)
    for the cliff-distribution memcpy_h2d."""
    rs = (REPO / "experiments" / "summa_smoke_f16" / "run_smoke.py").read_text()
    assert "_pack_f16_pairs" in rs, "f16 smoke harness must use _pack_f16_pairs"
    assert "MemcpyDataType.MEMCPY_32BIT" in rs, "f16 transfer is u32-paired (MEMCPY_32BIT)"
    # Reference computed in f32 on f16-cast inputs (apples-to-apples).
    assert "A_f16.astype(np.float32) @ B_f16.astype(np.float32)" in rs


def test_summa_f16_kernel_and_smoke_match():
    """Project kernel and smoke pe_program.csl stay in sync (Day 1
    convention; mirrors test_summa_kernel_and_smoke_match for f32)."""
    proj = (REPO / "onnx2csl" / "kernels" / "summa_gemm_f16.csl").read_text()
    smoke = (REPO / "experiments" / "summa_smoke_f16" / "pe_program.csl").read_text()
    for marker in ("mpi_x.broadcast", "mpi_y.broadcast", "@fmach(C_dsd",
                   "[Mt * Kt]f16", "(Mt * Kt) / 2"):
        assert marker in proj, f"project f16 kernel missing marker {marker!r}"
        assert marker in smoke, f"smoke f16 kernel missing marker {marker!r}"


def test_summa_design_doc_exists_and_covers_basics():
    """The design doc captures algorithm + parameter map + risks. Day 1
    is more about getting the design captured than the kernel running."""
    doc = (REPO / "docs" / "summa_design.md").read_text()
    for required in ("collectives_2d", "Mt", "Kt", "Nt", "cliff distribution",
                     "Day 2", "Day 3", "Day 4", "Day 5", "honest risk"):
        assert required.lower() in doc.lower(), f"design doc missing section: {required!r}"

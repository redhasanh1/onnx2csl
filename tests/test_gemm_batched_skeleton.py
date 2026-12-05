"""v1.61 Fix 2 skeleton check: gemm_batched_fp16 kernel + smoke harness
present and structurally correct.

Day 3 of v1.61 (which collapsed into the same session) verified the
kernel works on simfab at a toy shape (N=8 K=64 M=32 width=4) — see
the commit message + benchmarks/gemm_batched_fp16_v161_first.json.

These tests are static checks that don't need the SDK.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _strip_comments(src: str) -> str:
    """Strip // line comments — same helper as test_layernorm_f16_simfab.py.
    The kernel doc comments mention the f32 sibling for context; the
    structural greps need to ignore that."""
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_gemm_batched_kernel_files_exist():
    paths = [
        REPO / "onnx2csl" / "kernels" / "gemm_batched_fp16.csl",
        REPO / "onnx2csl" / "kernels" / "layout_template_batched_fp16.csl",
        REPO / "experiments" / "gemm_batched_fp16_smoke" / "layout.csl",
        REPO / "experiments" / "gemm_batched_fp16_smoke" / "pe_program.csl",
        REPO / "experiments" / "gemm_batched_fp16_smoke" / "run_smoke.py",
    ]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"missing v1.61 Fix 2 files: {missing}"


def test_gemm_batched_kernel_takes_N_param():
    """The point of v1.61 Fix 2 is N-row in-launch batching. Catches
    accidental copy of v0.9.4 gemm_fp16.csl which only takes (M_per_pe, K)."""
    pe = _strip_comments((REPO / "onnx2csl" / "kernels" / "gemm_batched_fp16.csl").read_text())
    layout = _strip_comments((REPO / "onnx2csl" / "kernels" / "layout_template_batched_fp16.csl").read_text())
    assert "param N: i16" in pe, "kernel must take N param"
    assert "param N:" in layout, "layout must take N param"
    assert ".N = N" in layout, "layout must pass N to tile code"


def test_gemm_batched_kernel_uses_f16_storage_and_fmach():
    """Storage must be f16 ([N*K]f16, [N*M_per_pe]f16, [M_per_pe*K]f16).
    FMA must be @fmach (the f16 4-per-cycle builtin), not @fmacs."""
    pe = _strip_comments((REPO / "onnx2csl" / "kernels" / "gemm_batched_fp16.csl").read_text())
    # f16 storage:
    for arr in ("var W:", "var b:", "var X:", "var Y:"):
        line = next((ln for ln in pe.splitlines() if arr in ln), None)
        assert line is not None, f"missing {arr} declaration"
        assert "f16" in line, f"{arr} should be f16 storage, got: {line!r}"
    # f16 FMA:
    assert "@fmach(" in pe, "must use @fmach (4 fmach/cycle)"
    assert "@fmacs(" not in pe, "must not leak @fmacs (f32 FMA)"


def test_gemm_batched_loops_over_N_rows():
    """The kernel must contain an outer for-loop over N rows. The whole
    point of Fix 2 is the inner kernel doing the row iteration so the
    orchestrator launches once instead of N times."""
    pe = _strip_comments((REPO / "onnx2csl" / "kernels" / "gemm_batched_fp16.csl").read_text())
    # Look for "for (@range(i16, N))" — the canonical CSL N-iter pattern.
    assert "for (@range(i16, N))" in pe, (
        "kernel must have an outer N-row loop (the whole point of Fix 2)"
    )


def test_gemm_batched_layout_exports_X_Y_capitals():
    """The batched kernel exports X and Y (capital, plural) — the
    multi-row buffers — instead of x and y (single-row) from gemm_fp16."""
    layout = _strip_comments((REPO / "onnx2csl" / "kernels" / "layout_template_batched_fp16.csl").read_text())
    assert '@export_name("X", [*]f16, true)' in layout
    assert '@export_name("Y", [*]f16, true)' in layout
    # Must also still export W, b — static weights staged once at load.
    assert '@export_name("W", [*]f16, true)' in layout
    assert '@export_name("b", [*]f16, true)' in layout


def test_gemm_batched_smoke_uses_pack_f16_pairs():
    """Smoke harness must use _pack_f16_pairs (the v1.49 helper) and
    MEMCPY_32BIT for the u32-paired f16 transfer."""
    rs = (REPO / "experiments" / "gemm_batched_fp16_smoke" / "run_smoke.py").read_text()
    assert "_pack_f16_pairs" in rs
    assert "MemcpyDataType.MEMCPY_32BIT" in rs
    # Reference computed in f32 on f16-cast inputs (matches v1.49+ pattern).
    assert "X_f16.astype(np.float32) @ W_f16.astype(np.float32).T" in rs


def test_gemm_batched_kernel_and_smoke_match():
    """Kernel and smoke pe_program.csl stay in sync (Day 1 convention
    from v1.60). Both must contain the N-row outer loop + @fmach + the
    f16 storage decls."""
    proj = _strip_comments((REPO / "onnx2csl" / "kernels" / "gemm_batched_fp16.csl").read_text())
    smoke = _strip_comments((REPO / "experiments" / "gemm_batched_fp16_smoke" / "pe_program.csl").read_text())
    for marker in ("for (@range(i16, N))", "@fmach", "var X:", "var Y:"):
        assert marker in proj, f"project kernel missing marker {marker!r}"
        assert marker in smoke, f"smoke kernel missing marker {marker!r}"

"""v1.70 Day 2 skeleton check: per-slice 1-Gemm+ReLU forward pass.

Day 2 actually ran on simfab and verified B=2 W=2 PASS (different
slices, different outputs, max_abs_err 5.6e-4) — see commit message
+ benchmarks/v170_day2_smoke.json.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_v170_gemm_files_exist():
    paths = [
        REPO / "onnx2csl" / "kernels" / "layout_batched_gemm.csl",
        REPO / "onnx2csl" / "kernels" / "pe_program_batched_gemm.csl",
        REPO / "experiments" / "batched_gemm" / "layout.csl",
        REPO / "experiments" / "batched_gemm" / "pe_program.csl",
        REPO / "experiments" / "batched_gemm" / "run_smoke.py",
    ]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"missing v1.70 Day 2 files: {missing}"


def test_v170_gemm_uses_f16_and_fmach():
    """Per-slice kernel uses f16 storage + @fmach (4 fmach/cycle).
    Catches accidental copy of an f32 reference kernel."""
    pe = _strip_comments((REPO / "onnx2csl" / "kernels" / "pe_program_batched_gemm.csl").read_text())
    for arr in ("var W:", "var b:", "var x:", "var y:"):
        line = next((ln for ln in pe.splitlines() if arr in ln), None)
        assert line is not None, f"missing {arr}"
        assert "f16" in line and "f32" not in line, f"{arr} must be f16, got: {line!r}"
    assert "@fmach(" in pe
    assert "@fmacs(" not in pe, "must not leak f32 FMA"


def test_v170_gemm_layout_skips_collectives_2d():
    """v1.70 architectural decision: no collectives_2d. Slices are
    independent (the whole point of wafer-parallel batching)."""
    layout = _strip_comments((REPO / "onnx2csl" / "kernels" / "layout_batched_gemm.csl").read_text())
    assert "<collectives_2d/" not in layout


def test_v170_gemm_layout_passes_slice_id():
    """Layout passes slice_id and pe_in_slice per-tile (the v1.70
    parameterization)."""
    layout = (REPO / "onnx2csl" / "kernels" / "layout_batched_gemm.csl").read_text()
    assert ".slice_id = Py" in layout
    assert ".pe_in_slice = Px" in layout


def test_v170_gemm_layout_exports_W_b_x_y():
    """Host-visible symbols: W and b (static, staged once), x and y
    (per-call). Whitespace-tolerant so Day 3's alignment-padded
    exports (added tsc_start/tsc_end) don't break this check."""
    import re
    layout = (REPO / "onnx2csl" / "kernels" / "layout_batched_gemm.csl").read_text()
    for name in ("W", "b", "x", "y"):
        pat = re.compile(rf'@export_name\("{name}",\s*\[\*\]f16,\s*true\)')
        assert pat.search(layout), f"layout must export {name!r} as [*]f16"


def test_v170_gemm_smoke_validates_slice_independence():
    """Smoke harness must verify that DIFFERENT inputs produce
    DIFFERENT outputs across slices. Without this check, the test
    would pass even if all slices computed the same thing."""
    rs = (REPO / "experiments" / "batched_gemm" / "run_smoke.py").read_text()
    assert "slices differ" in rs
    assert "y[0] - y[1]" in rs or "y[0]-y[1]" in rs.replace(" ", "")


def test_v170_gemm_kernel_and_smoke_match():
    """Project kernel + smoke pe_program stay in sync."""
    proj = (REPO / "onnx2csl" / "kernels" / "pe_program_batched_gemm.csl").read_text()
    smoke = (REPO / "experiments" / "batched_gemm" / "pe_program.csl").read_text()
    for marker in ("param slice_id", "@fmach(y_dsd",
                   "var W:", "var b:", "var x:", "var y:"):
        assert marker in proj, f"project kernel missing {marker!r}"
        assert marker in smoke, f"smoke kernel missing {marker!r}"

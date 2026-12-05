"""v1.70 Day 3 structural checks: kernel exposes tsc_start/tsc_end,
smoke harness reads them. Matches the matmul_f16 / layernorm_f16
pattern used elsewhere in the repo.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_v170_kernel_has_tsc():
    """pe_program_batched_gemm.csl must declare tsc_start, tsc_end
    arrays and call enable_tsc + get_timestamp around the compute
    body. Mirrors matmul_f16.csl."""
    pe = (REPO / "onnx2csl" / "kernels" / "pe_program_batched_gemm.csl").read_text()
    assert "var tsc_start = @zeros" in pe
    assert "var tsc_end" in pe and "@zeros" in pe
    assert "timestamp.enable_tsc()" in pe
    assert "timestamp.disable_tsc()" in pe
    assert pe.count("timestamp.get_timestamp(") >= 2, (
        "must call get_timestamp at start AND end of compute body"
    )


def test_v170_layout_exports_tsc():
    """Layout must export tsc_start, tsc_end as [*]u16 so the smoke
    harness can read them via memcpy_d2h."""
    layout = (REPO / "onnx2csl" / "kernels" / "layout_batched_gemm.csl").read_text()
    assert '@export_name("tsc_start", [*]u16, true)' in layout
    assert '@export_name("tsc_end",   [*]u16, true)' in layout or \
           '@export_name("tsc_end", [*]u16, true)' in layout


def test_v170_smoke_reads_tsc_and_computes_cycles():
    """Smoke harness must read both tsc_start and tsc_end and compute
    per-PE cycles (elapsed = end - start). Without this Day 3 has no
    measurement at all."""
    rs = (REPO / "experiments" / "batched_gemm" / "run_smoke.py").read_text()
    assert 'get_id("tsc_start")' in rs
    assert 'get_id("tsc_end")' in rs
    assert "elapsed" in rs and "ends - starts" in rs
    assert "cycles_max" in rs and "cycles_mean" in rs


def test_v170_smoke_supports_json_out():
    """--json-out flag enables the sweep harness to capture each B
    run's record without re-parsing stdout."""
    rs = (REPO / "experiments" / "batched_gemm" / "run_smoke.py").read_text()
    assert "--json-out" in rs
    for key in ("cycles_max", "cycles_min", "batch_size", "per_slice_max",
                "max_abs_err", "correct"):
        assert f'"{key}"' in rs


def test_v170_sweep_script_exists_and_covers_B_set():
    """The sweep script must cover at least B in {1, 2, 4, 8} so we
    can answer the parity question. Day 3 acceptance is cycles_max(B)
    flat within 5% of cycles_max(B=1)."""
    sh = REPO / "experiments" / "batched_gemm" / "run_sweep_in_wsl.sh"
    assert sh.exists()
    src = sh.read_text()
    assert "for B in 1 2 4 8" in src
    assert "timeout 300 cslc" in src   # apptainer hygiene per auto-memory
    assert "pkill -f cs_python" in src  # zombie kill per auto-memory


def test_v170_kernel_and_smoke_kernel_in_sync():
    """experiments/batched_gemm/pe_program.csl + layout.csl must
    match the project kernels byte-for-byte (Day 1+2 convention)."""
    pe_proj = (REPO / "onnx2csl" / "kernels" / "pe_program_batched_gemm.csl").read_text()
    pe_smoke = (REPO / "experiments" / "batched_gemm" / "pe_program.csl").read_text()
    layout_proj = (REPO / "onnx2csl" / "kernels" / "layout_batched_gemm.csl").read_text()
    layout_smoke = (REPO / "experiments" / "batched_gemm" / "layout.csl").read_text()
    # Whitespace tolerance for line endings only (CRLF vs LF on Windows).
    assert pe_proj.replace("\r", "") == pe_smoke.replace("\r", "")
    assert layout_proj.replace("\r", "") == layout_smoke.replace("\r", "")

"""v1.50 simfab test for the f16 RMSNorm kernel. See
test_layernorm_f16_simfab.py for the full structure rationale.

Cycle threshold: f32 baseline at D=768 is 5,507 cyc per the v1.50 plan
context. Fail if f16 doesn't beat 4,800 cyc (~87% of baseline). RMSNorm
is the cleaner f16 win (no E[x^2]-mean^2 cancellation), so the precision
threshold here is tighter: max_abs_err < 0.05.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXPDIR = REPO / "experiments" / "rmsnorm_f16_smoke"


def _sdk_available() -> bool:
    if shutil.which("cslc") is None:
        return False
    try:
        import cerebras.sdk.runtime.sdkruntimepybind  # noqa: F401  # type: ignore
        return True
    except Exception:
        return False


SDK_PRESENT = _sdk_available()
SKIP_SDK = pytest.mark.skipif(not SDK_PRESENT,
                              reason="Cerebras SDK (cslc + runtime) not available on this host")


@pytest.fixture(scope="module")
def cleanup_zombies():
    yield
    if sys.platform != "win32":
        subprocess.run(["pkill", "-f", "cs_python"], check=False, capture_output=True)


def _strip_comments(src: str) -> str:
    """Drop // line comments so structural greps don't trip on doc text."""
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_kernel_files_exist():
    assert (EXPDIR / "layout.csl").exists()
    assert (EXPDIR / "pe_program.csl").exists()
    assert (EXPDIR / "run_smoke.py").exists()


def test_kernel_uses_f16_types():
    pe = _strip_comments((EXPDIR / "pe_program.csl").read_text())
    layout = _strip_comments((EXPDIR / "layout.csl").read_text())
    assert "[D]f16" in pe
    assert "[D]f32" not in pe
    assert "@fmulh(" in pe and "@fmuls(" not in pe
    assert "@faddh(" in pe and "@fadds(" not in pe
    assert "[*]f16" in layout
    assert "[*]f32" not in layout
    assert "param eps_bits: u32" in pe
    assert "param eps_bits: u32" in layout


def test_invsqrt_uses_f32_unconditional():
    pe = _strip_comments((EXPDIR / "pe_program.csl").read_text())
    assert "math.invsqrt_f32" in pe
    assert "math.invsqrt_f16" not in pe


def test_no_beta_or_mean_subtraction():
    """RMSNorm has no beta and no mean subtraction. Catches accidental
    copy-paste from the LN kernel."""
    pe = _strip_comments((EXPDIR / "pe_program.csl").read_text())
    layout = _strip_comments((EXPDIR / "layout.csl").read_text())
    assert "beta" not in pe.lower(), "RMSNorm kernel must not reference beta"
    assert '"beta"' not in layout, "RMSNorm layout must not export beta"
    # No sum_x reduction (only sum of squares).
    assert "sum_x:" not in pe and "sum_x =" not in pe


@SKIP_SDK
def test_cslc_compile(tmp_path, cleanup_zombies):
    stage = tmp_path / "stage"
    shutil.copytree(EXPDIR, stage)
    eps_bits = struct.unpack("I", struct.pack("f", 1e-5))[0]
    cmd = [
        "timeout", "180",
        "cslc", "layout.csl",
        f"--params=N:16,D:768,eps_bits:{eps_bits}",
        "--memcpy", "--channels=1", "--arch=wse2",
        "--fabric-dims=23,3", "--fabric-offsets=4,1",
        "-o", "out",
    ]
    res = subprocess.run(cmd, cwd=stage, capture_output=True, text=True)
    assert res.returncode == 0, (
        f"cslc failed (rc={res.returncode})\nSTDOUT:\n{res.stdout[-2000:]}\n"
        f"STDERR:\n{res.stderr[-2000:]}"
    )
    assert (stage / "out").is_dir()


@SKIP_SDK
def test_simfab_run_and_accuracy(tmp_path, cleanup_zombies):
    stage = tmp_path / "stage"
    shutil.copytree(EXPDIR, stage)
    eps_bits = struct.unpack("I", struct.pack("f", 1e-5))[0]
    compile_cmd = [
        "timeout", "180",
        "cslc", "layout.csl",
        f"--params=N:16,D:768,eps_bits:{eps_bits}",
        "--memcpy", "--channels=1", "--arch=wse2",
        "--fabric-dims=23,3", "--fabric-offsets=4,1",
        "-o", "out",
    ]
    res = subprocess.run(compile_cmd, cwd=stage, capture_output=True, text=True)
    assert res.returncode == 0, f"compile: {res.stderr[-2000:]}"

    json_out = stage / "metrics.json"
    run_cmd = [
        "timeout", "300",
        sys.executable, "run_smoke.py",
        "--N", "16", "--D", "768",
        "--eps", "1e-5",
        "--bindir", "out",
        "--out-json", str(json_out),
    ]
    res = subprocess.run(run_cmd, cwd=stage, capture_output=True, text=True)
    assert res.returncode == 0, (
        f"run_smoke failed (rc={res.returncode})\nSTDOUT:\n{res.stdout[-2000:]}\n"
        f"STDERR:\n{res.stderr[-2000:]}"
    )
    metrics = json.loads(json_out.read_text())
    assert metrics["max_abs_err_vs_f16_ref"] < 0.05, (
        f"max_abs_err={metrics['max_abs_err_vs_f16_ref']} > 0.05; RMSNorm "
        f"shouldn't have variance instability — investigate"
    )
    assert metrics["cycles_max"] < 4800, (
        f"cycles_max={metrics['cycles_max']} ≥ 4800 — no win vs f32 baseline 5,507 cyc"
    )
    print(f"\nv1.50 f16 RMSNorm: {metrics['cycles_max']} cyc, "
          f"max_abs_err={metrics['max_abs_err_vs_f16_ref']:.3e}")

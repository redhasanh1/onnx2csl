"""v1.50 simfab test for the f16 LayerNorm kernel.

Compiles experiments/layernorm_f16_smoke/{layout.csl,pe_program.csl} via
cslc and runs the resulting binary on simfab. Verifies:

    1. The .csl files exist and declare the expected exports.
    2. (SDK available) cslc compiles cleanly.
    3. (SDK available) The kernel runs to completion and the output matches
       a numpy reference (computed in f32 on the f16-cast inputs) within
       max_abs_err < 0.1 (argmax-stable threshold from the v1.50 plan).
    4. (SDK available) Cycle count is well below the f32 baseline (9,366
       cyc at D=768 from v1.19) — fail if it regresses past 8,000 cyc,
       which would mean the f16 path is no win at all.

The compile + simfab steps skip cleanly when cslc / SdkRuntime aren't
importable (Windows dev box). On Hasan's Linux SDK environment they
actually run.

Apptainer hygiene: each subprocess is wrapped in `timeout` and a teardown
fixture pkill's stray cs_python processes (per the
feedback_apptainer_zombie_processes auto-memory rule).
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXPDIR = REPO / "experiments" / "layernorm_f16_smoke"


def _sdk_available() -> bool:
    if shutil.which("cslc") is None:
        return False
    try:
        # Importing the runtime module is the real check — cslc on PATH
        # without the python bindings still means we can't drive it.
        import cerebras.sdk.runtime.sdkruntimepybind  # noqa: F401  # type: ignore
        return True
    except Exception:
        return False


SDK_PRESENT = _sdk_available()
SKIP_SDK = pytest.mark.skipif(not SDK_PRESENT,
                              reason="Cerebras SDK (cslc + runtime) not available on this host")


@pytest.fixture(scope="module")
def cleanup_zombies():
    """Always pkill stray cs_python after the module finishes — per
    feedback_apptainer_zombie_processes, backgrounded simfab runs have
    been pegging the CPU at 100% when their bash parent dies."""
    yield
    if sys.platform != "win32":
        subprocess.run(["pkill", "-f", "cs_python"], check=False, capture_output=True)


def _strip_comments(src: str) -> str:
    """Drop // line comments so structural greps don't trip on doc text
    that legitimately mentions the f32 baseline for context."""
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_kernel_files_exist():
    assert (EXPDIR / "layout.csl").exists(), f"missing {EXPDIR / 'layout.csl'}"
    assert (EXPDIR / "pe_program.csl").exists(), f"missing {EXPDIR / 'pe_program.csl'}"
    assert (EXPDIR / "run_smoke.py").exists(), f"missing {EXPDIR / 'run_smoke.py'}"


def test_kernel_uses_f16_types():
    """Sanity check we didn't accidentally ship the f32 baseline — every
    storage decl and arithmetic builtin must be the f16 variant."""
    pe = _strip_comments((EXPDIR / "pe_program.csl").read_text())
    layout = _strip_comments((EXPDIR / "layout.csl").read_text())
    # storage
    assert "[D]f16" in pe, "pe_program must declare arrays as [D]f16"
    assert "[D]f32" not in pe, "pe_program still has f32 array decls"
    # builtins (no f32 equivalents leaked)
    assert "@fmach(" in pe and "@fmacs(" not in pe
    assert "@fmulh(" in pe and "@fmuls(" not in pe
    assert "@faddh(" in pe and "@fadds(" not in pe
    # layout exports
    assert "[*]f16" in layout
    assert "[*]f32" not in layout
    # eps plumbing must stay u32 for compatibility with v1.51 emitter wiring
    assert "param eps_bits: u32" in pe
    assert "param eps_bits: u32" in layout


def test_invsqrt_uses_f32_unconditional():
    """Per the v1.50 plan Q1 decision: the scalar invsqrt is always
    routed through the f32 fallback path — no try-first scheme."""
    pe = _strip_comments((EXPDIR / "pe_program.csl").read_text())
    assert "math.invsqrt_f32" in pe, "kernel must use the unconditional f32 fallback"
    assert "math.invsqrt_f16" not in pe, (
        "kernel must NOT call invsqrt_f16 — see feedback_skip_try_first_for_trivial_fallback"
    )


@SKIP_SDK
def test_cslc_compile(tmp_path, cleanup_zombies):
    """cslc compiles the f16 kernel cleanly at N=16, D=768."""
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
    assert (stage / "out").is_dir(), "cslc must produce out/ artifact dir"


@SKIP_SDK
def test_simfab_run_and_accuracy(tmp_path, cleanup_zombies):
    """End-to-end: compile + run on simfab, assert cycle count < 8000 and
    max_abs_err < 0.1 (argmax-stability threshold)."""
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
    assert metrics["argmax_stable"] is True, (
        f"max_abs_err={metrics['max_abs_err_vs_f16_ref']} > 0.1; pure-f16 "
        f"variance unstable, need mixed-precision variant"
    )
    # v1.19 f32 baseline at D=768 was 9,366 cyc. Fail if f16 doesn't beat
    # ~85% of that — anything close to baseline means the f16 throughput
    # win was eaten by something (cast overhead, alignment, etc.).
    assert metrics["cycles_max"] < 8000, (
        f"cycles_max={metrics['cycles_max']} ≥ 8000 — no win vs f32 baseline 9,366 cyc"
    )
    print(f"\nv1.50 f16 LayerNorm: {metrics['cycles_max']} cyc, "
          f"max_abs_err={metrics['max_abs_err_vs_f16_ref']:.3e}")

"""v1.70 Day 4 structural checks: 2-Gemm chain harness exists, exercises
two launches, validates correctness at each layer.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_v170_chain2_runner_exists():
    p = REPO / "experiments" / "batched_gemm" / "run_chain2.py"
    assert p.exists(), f"missing {p}"


def test_v170_chain2_runs_two_launches():
    """Chain harness must issue TWO runner.launch('main') calls — that's
    the whole point. If someone refactors it to one launch it stops
    being a chain test."""
    src = (REPO / "experiments" / "batched_gemm" / "run_chain2.py").read_text()
    assert src.count('runner.launch("main"') == 2


def test_v170_chain2_uses_two_distinct_W_b():
    """Layer 1 and layer 2 must have DIFFERENT W and b. Otherwise we're
    measuring W*W*x not W2*ReLU(W1*x+b1)+b2 — bug class similar to the
    Day 2 'same x for every slice' anti-pattern."""
    src = (REPO / "experiments" / "batched_gemm" / "run_chain2.py").read_text()
    for sym in ("W1_f16", "W2_f16", "b1_f16", "b2_f16"):
        assert sym in src
    # Confirm the reference computes the COMPOSED function, not just one layer.
    assert "Y2_expected" in src
    assert "Y1_expected" in src


def test_v170_chain2_requires_square_shape():
    """Chain composition needs K == M (= M_per_pe*width). The runner must
    enforce this at startup, or the second launch silently uses the wrong
    shape and the assertion later catches it as a correctness failure
    with a confusing message."""
    src = (REPO / "experiments" / "batched_gemm" / "run_chain2.py").read_text()
    assert "K == M" in src or "K != M" in src


def test_v170_chain2_records_per_launch_cycles():
    """JSON output must capture per-launch cycles_max so the sweep can
    answer 'does per-launch parity still hold under composition'."""
    src = (REPO / "experiments" / "batched_gemm" / "run_chain2.py").read_text()
    assert '"launch1"' in src
    assert '"launch2"' in src
    assert "cycles_max" in src


def test_v170_chain2_sweep_script_exists():
    sh = REPO / "experiments" / "batched_gemm" / "run_chain2_sweep_in_wsl.sh"
    assert sh.exists()
    src = sh.read_text()
    assert "for B in 1 2 4 8" in src
    assert "pkill -f cs_python" in src
    assert "timeout 300 cslc" in src

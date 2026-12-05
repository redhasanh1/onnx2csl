"""v1.65 Day 5: orchestrator dispatch for FusedMlp step.

End-to-end fused MLP needs:
  parser fold (Day 3)
  emit per-block dir (Day 4)
  pool _load/_run (Day 4)
  ORCHESTRATOR step dispatch (Day 5 — this commit)

Without orchestrator dispatch, manifest entry op="FusedMlp" hits an
unknown-op branch and crashes (or silently skips). Tests below check
the dispatch is wired into the run.py template that emit_cnn ships.
"""
from __future__ import annotations

from pathlib import Path

import onnx2csl.cnn_emitter as ce


def _runpy_template() -> str:
    """The run.py orchestrator is built INSIDE cnn_emitter.py — its
    body lives in the same string the emitter writes to the build
    dir. We grep the source file for the dispatch chain."""
    return (Path(ce.__file__)).read_text(encoding="utf-8")


def test_orchestrator_dispatches_fused_mlp():
    """The op-dispatch chain in run.py must include FusedMlp."""
    src = _runpy_template()
    assert 'elif op == "FusedMlp":' in src


def test_orchestrator_routes_to_pool_in_non_host_mode():
    """Non-host-only mode goes through call_kernel_session (the pool
    path) — same as Gemm/Conv. Without this, --fused-mlp-on-pe builds
    crash at runtime trying to use the cs_python placeholder."""
    src = _runpy_template()
    chunk_start = src.index('elif op == "FusedMlp":')
    chunk = src[chunk_start: chunk_start + 8000]
    assert "call_kernel_session" in chunk


def test_orchestrator_host_only_fallback():
    """host-only mode reads weights.npz directly and computes
    ReLU(W1@x + b1) @ W2.T + b2 in numpy. Without this, --host-only
    (used for parser/emitter fidelity checks) crashes on FusedMlp."""
    src = _runpy_template()
    chunk_start = src.index('elif op == "FusedMlp":')
    chunk = src[chunk_start: chunk_start + 8000]
    assert "host_only:" in chunk
    assert 'weights["W1"]' in chunk
    assert 'weights["W2"]' in chunk
    # ReLU between Gemms (np.maximum, host-side).
    assert "np.maximum(" in chunk
    # Bias adds.
    assert "+ b1" in chunk
    assert "+ b2" in chunk


def test_orchestrator_host_only_casts_to_fp16_when_dtype_fp16():
    """For fair comparison with the kernel, host-only path must cast
    inputs/weights to fp16 before computing. Otherwise --host-only
    numbers diverge from the kernel by fp16 rounding."""
    src = _runpy_template()
    chunk_start = src.index('elif op == "FusedMlp":')
    chunk = src[chunk_start: chunk_start + 8000]
    assert 'step.get("dtype") == "fp16"' in chunk
    assert ".astype(np.float16).astype(np.float32)" in chunk


def test_orchestrator_trims_to_out_dim():
    """After kernel write, y is sliced to [:out_dim] to handle the
    case where the kernel pads dimensions (mirrors how Gemm dispatch
    handles M_real trim)."""
    src = _runpy_template()
    chunk_start = src.index('elif op == "FusedMlp":')
    chunk = src[chunk_start: chunk_start + 8000]
    assert ":out_dim" in chunk


def test_orchestrator_handles_2d_and_1d_inputs():
    """A FusedMlp may be fed a [in_dim] vector (single inference) or
    a [batch, in_dim] matrix (transformer with seq_len). Both paths
    are present."""
    src = _runpy_template()
    chunk_start = src.index('elif op == "FusedMlp":')
    chunk = src[chunk_start: chunk_start + 8000]
    assert "x.ndim == 1" in chunk
    assert "x.ndim >= 2" in chunk

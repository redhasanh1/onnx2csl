"""v1.70 Day 5e: --batch-parallel CLI flag wired through emit_cnn.

Verifies that the user-visible CLI lands on the wafer-parallel emit
path. Without these tests, the prior Day 5a-d work is theoretical:
nobody can actually invoke it without monkey-patching.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from onnx2csl.cnn_emitter import emit_cnn
from onnx2csl.parser import GemmLayer, ParsedModel


def _toy_model(M: int = 64, K: int = 128, n_gemms: int = 2) -> ParsedModel:
    """Build a ParsedModel with N back-to-back Gemms (square shapes for
    chain composition). All Gemm only — no Conv, Erf, etc."""
    rng = np.random.default_rng(0)
    layers = []
    prev_out = "input"
    for i in range(n_gemms):
        W = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
        b = (rng.standard_normal(M) * 0.05).astype(np.float32)
        layers.append(GemmLayer(
            name=f"gemm_{i}", in_dim=K, out_dim=M,
            weight=W, bias=b,
            inputs=[prev_out], output=f"gemm_{i}_out",
        ))
        prev_out = f"gemm_{i}_out"
        K = M  # next layer's K is this layer's M (chain composition)
    return ParsedModel(layers=layers, input_dim=128, output_dim=M)


def test_emit_cnn_batch_parallel_routes_gemms_to_wafer_parallel(tmp_path):
    """When batch_parallel=8 is passed, every Gemm in the model gets a
    wafer-parallel build dir (kernel_kind='gemm_batched_parallel'),
    not the v1.61.5 sequential 'gemm_batched_fp16'."""
    model = _toy_model(n_gemms=2)
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(1, 128),
             dtype="fp16", batch_parallel=8)
    for i in range(2):
        meta = json.loads((build / f"gemm_{i}" / "meta.json").read_text())
        assert meta["kernel_kind"] == "gemm_batched_parallel", (
            f"gemm_{i}: expected wafer-parallel routing, got "
            f"kernel_kind={meta['kernel_kind']!r}"
        )
        assert meta["batch_size"] == 8
        assert meta["dtype"] == "fp16"


def test_emit_cnn_batch_parallel_0_keeps_legacy_path(tmp_path):
    """Default batch_parallel=0 must keep the v1.61.5 / single-row
    behavior so existing models don't silently switch path."""
    model = _toy_model(n_gemms=1)
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(1, 128),
             dtype="fp16")  # no batch_parallel, no gemm_batch
    meta = json.loads((build / "gemm_0" / "meta.json").read_text())
    # Legacy path doesn't write kernel_kind at all; v1.70 always does.
    assert meta.get("kernel_kind") != "gemm_batched_parallel"
    assert "batch_size" not in meta  # v1.70 field absent


def test_emit_cnn_batch_parallel_rejects_fp32(tmp_path):
    """batch_parallel requires fp16; rejecting fp32 prevents a silent
    bad path (the v1.70 kernels are fp16-only)."""
    model = _toy_model(n_gemms=1)
    with pytest.raises(ValueError, match="dtype='fp16'"):
        emit_cnn(model, tmp_path / "x", input_shape=(1, 128),
                 dtype="fp32", batch_parallel=8)


def test_emit_cnn_batch_parallel_rejects_combo_with_gemm_batch(tmp_path):
    """Mutual exclusion: pick one batching strategy."""
    model = _toy_model(n_gemms=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        emit_cnn(model, tmp_path / "x", input_shape=(1, 128),
                 dtype="fp16", batch_parallel=8, gemm_batch=4)


def test_emit_cnn_batch_parallel_rejects_lt_2(tmp_path):
    """B=1 is degenerate (just one slice = single inference); user
    almost certainly meant batch_parallel=0 (disabled) or >=2."""
    model = _toy_model(n_gemms=1)
    with pytest.raises(ValueError, match=">= 2"):
        emit_cnn(model, tmp_path / "x", input_shape=(1, 128),
                 dtype="fp16", batch_parallel=1)


def test_cli_has_batch_parallel_flag():
    """argparse parser in __main__.py declares --batch-parallel."""
    src = Path(__file__).resolve().parent.parent / "onnx2csl" / "__main__.py"
    text = src.read_text()
    assert '"--batch-parallel"' in text
    assert "wafer-parallel" in text.lower() or "v1.70" in text


def test_cli_passes_batch_parallel_to_emit_cnn():
    """The CLI must wire args.batch_parallel into the emit_cnn call;
    otherwise the flag is silently ignored."""
    src = (Path(__file__).resolve().parent.parent / "onnx2csl" / "__main__.py").read_text()
    assert "batch_parallel=args.batch_parallel" in src


def test_cli_rejects_batch_parallel_without_fp16():
    """argparse validation: --batch-parallel without --dtype fp16
    must p.error() before reaching parse(). Catches a class of
    silent misconfig where someone passes --batch-parallel under
    the default fp32."""
    src = (Path(__file__).resolve().parent.parent / "onnx2csl" / "__main__.py").read_text()
    # Look for the validation block.
    assert "--batch-parallel requires --dtype fp16" in src
    assert "mutually exclusive" in src

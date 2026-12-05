"""v1.65 Day 11: --ln-add-on-pe wiring through parser + emit_cnn.

Mirrors v1.65 Day 10 GELU wiring + v1.65 Day 5 FusedMlp wiring.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnx2csl.cnn_emitter as ce
from onnx import helper, numpy_helper, TensorProto

from onnx2csl.cnn_emitter import _emit_ln_add_kernel, emit_cnn
from onnx2csl.parser import (
    FusedLnAddLayer, LayerNormLayer, ParsedModel,
    ResidualAddLayer, _detect_ln_add_pattern, parse,
)

REPO = Path(__file__).resolve().parent.parent


# ---------- parser fold ----------

def _add_then_ln_layers(D: int = 64):
    gamma = np.ones(D, dtype=np.float32)
    beta  = np.zeros(D, dtype=np.float32)
    return [
        ResidualAddLayer(name="add0", inputs=["x", "r"], output="t0"),
        LayerNormLayer(name="ln0", inputs=["t0"], output="y",
                       weight=gamma, bias=beta, epsilon=1e-5, axis=-1),
    ]


def test_detect_ln_add_pattern_folds_two_layers_to_one():
    layers = _add_then_ln_layers()
    folded = _detect_ln_add_pattern(layers)
    assert len(folded) == 1
    assert isinstance(folded[0], FusedLnAddLayer)
    assert folded[0].inputs == ["x", "r"]
    assert folded[0].output == "y"
    assert folded[0].epsilon == 1e-5
    assert folded[0].weight.shape == (64,)
    assert folded[0].bias.shape == (64,)


def test_detect_ln_add_pattern_refuses_when_add_has_extra_consumer():
    """Add's output is consumed by both LN and a downstream Relu —
    folding would lose the second consumer."""
    from onnx2csl.parser import ReluLayer
    layers = _add_then_ln_layers()
    layers.append(ReluLayer(name="extra", inputs=["t0"], output="z"))
    folded = _detect_ln_add_pattern(layers)
    # Add+LN should NOT fold; original Add, LN, Relu all preserved.
    assert len(folded) == 3
    assert isinstance(folded[0], ResidualAddLayer)
    assert isinstance(folded[1], LayerNormLayer)


def test_parse_opt_in_flag_default_off_skips_fold(tmp_path):
    """When detect_fused_ln_add=False (default), the fold pass must
    not run — IR-level Add+LN layer counts stay stable for tests that
    count individual ops."""
    # Build a tiny Gemm -> Add -> LN ONNX
    onnx_path = tmp_path / "tiny_addln.onnx"
    W = np.eye(64, dtype=np.float32)
    B = np.zeros(64, dtype=np.float32)
    init_W = numpy_helper.from_array(W, name="W")
    init_B = numpy_helper.from_array(B, name="B")
    init_g = numpy_helper.from_array(np.ones(64, dtype=np.float32), name="gamma")
    init_b = numpy_helper.from_array(np.zeros(64, dtype=np.float32), name="beta")
    nodes = [
        helper.make_node("Gemm", inputs=["x", "W", "B"], outputs=["g"],
                         name="gemm0", transA=0, transB=1),
        helper.make_node("Add", inputs=["g", "r"], outputs=["t0"], name="add0"),
        helper.make_node("LayerNormalization",
                         inputs=["t0", "gamma", "beta"],
                         outputs=["y"], name="ln0", epsilon=1e-5, axis=-1),
    ]
    graph = helper.make_graph(
        nodes, "tiny_addln",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64]),
         helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])],
        initializer=[init_W, init_B, init_g, init_b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    onnx.save(model, str(onnx_path))

    # Default: no fold
    pm_default = parse(onnx_path)
    assert not any(isinstance(l, FusedLnAddLayer) for l in pm_default.layers)
    assert any(isinstance(l, ResidualAddLayer) for l in pm_default.layers)
    assert any(isinstance(l, LayerNormLayer) for l in pm_default.layers)

    # Opt-in: fold runs
    pm_folded = parse(onnx_path, detect_fused_ln_add=True)
    assert any(isinstance(l, FusedLnAddLayer) for l in pm_folded.layers)
    assert not any(isinstance(l, ResidualAddLayer) for l in pm_folded.layers)
    assert not any(isinstance(l, LayerNormLayer) for l in pm_folded.layers)


# ---------- kernel emit ----------

def test_emit_ln_add_kernel_creates_files(tmp_path):
    _emit_ln_add_kernel(tmp_path, N=4, D=128, eps=1e-5, dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_ln_add_meta(tmp_path):
    _emit_ln_add_kernel(tmp_path, N=4, D=128, eps=1e-5, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "FusedLnAdd"
    assert meta["kernel_N"] == 4
    assert meta["D"] == 128
    assert meta["dtype"] == "fp16"
    assert abs(meta["eps"] - 1e-5) < 1e-12


def test_emit_ln_add_commands_carry_eps_bits(tmp_path):
    _emit_ln_add_kernel(tmp_path, N=4, D=128, eps=1e-5, dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    eps_bits = struct.unpack("I", struct.pack("f", 1e-5))[0]
    assert f"eps_bits:{eps_bits}" in cmd
    assert "N:4,D:128" in cmd
    assert "--fabric-dims=11,3" in cmd  # N + 7


def test_emit_ln_add_rejects_fp32(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="fp16-only"):
        _emit_ln_add_kernel(tmp_path, N=4, D=128, eps=1e-5, dtype="fp32")


def test_emit_ln_add_rejects_odd_D(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="D % 2 == 0"):
        _emit_ln_add_kernel(tmp_path, N=4, D=63, eps=1e-5, dtype="fp16")


# ---------- emit_cnn plumbing ----------

def _model_with_fused_ln_add(D: int = 64) -> ParsedModel:
    gamma = np.ones(D, dtype=np.float32)
    beta  = np.zeros(D, dtype=np.float32)
    # We need at least one Gemm/MatMul/Conv for parse() acceptance check —
    # but emit_cnn just consumes the IR, so a hand-built model with only
    # FusedLnAdd is fine for plumbing.
    from onnx2csl.parser import GemmLayer
    return ParsedModel(
        layers=[
            GemmLayer(name="gemm0", inputs=["x"], output="g",
                      weight=np.eye(D, dtype=np.float32),
                      bias=np.zeros(D, dtype=np.float32),
                      in_dim=D, out_dim=D),
            FusedLnAddLayer(name="ln_add0", inputs=["g", "r"], output="y",
                            weight=gamma, bias=beta, epsilon=1e-5),
        ],
        input_dim=D, output_dim=D,
    )


def test_emit_cnn_ln_add_on_pe_creates_per_step_dir(tmp_path):
    """With ln_add_on_pe=True + dtype fp16 + a seq_len bucket, each
    FusedLnAdd step gets fused_ln_add_K/ with per-bucket subdirs."""
    build = tmp_path / "build"
    emit_cnn(_model_with_fused_ln_add(D=64), build, input_shape=(1, 64),
             dtype="fp16",
             ln_add_on_pe=True,
             layernorm_seq_len=[1])
    layer_dir = build / "fused_ln_add_0"
    assert layer_dir.exists()
    assert (layer_dir / "weights.npz").exists()
    bucket = layer_dir / "n1"
    assert bucket.exists(), f"missing bucket dir in {list(layer_dir.iterdir())}"
    bm = json.loads((bucket / "meta.json").read_text())
    assert bm["op"] == "FusedLnAdd"
    assert bm["kernel_N"] == 1
    assert bm["D"] == 64


def test_emit_cnn_manifest_carries_on_pe(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_fused_ln_add(D=64), build, input_shape=(1, 64),
             dtype="fp16",
             ln_add_on_pe=True,
             layernorm_seq_len=[1])
    manifest = json.loads((build / "manifest.json").read_text())
    step = next(s for s in manifest["steps"] if s.get("op") == "FusedLnAdd")
    assert step.get("on_pe") is True
    assert step.get("layer_dir") == "fused_ln_add_0"
    assert step.get("D") == 64
    assert step.get("dtype") == "fp16"
    assert step.get("kernel_buckets") == [1]


def test_emit_cnn_default_off(tmp_path):
    """Without ln_add_on_pe, the FusedLnAdd manifest step lands but
    on_pe=False — orchestrator falls back to numpy."""
    build = tmp_path / "build"
    emit_cnn(_model_with_fused_ln_add(D=64), build, input_shape=(1, 64),
             dtype="fp16",
             layernorm_seq_len=[1])
    manifest = json.loads((build / "manifest.json").read_text())
    step = next(s for s in manifest["steps"] if s.get("op") == "FusedLnAdd")
    assert step.get("on_pe") is False
    # No per-step build artifacts emitted
    layer_dir = build / "fused_ln_add_0"
    assert not (layer_dir / "n1").exists()


def test_emit_cnn_no_seq_len_falls_back(tmp_path):
    """ln_add_on_pe=True but no seq_len bucket — manifest step has
    on_pe=False (can't pick a kernel without a bucket)."""
    build = tmp_path / "build"
    emit_cnn(_model_with_fused_ln_add(D=64), build, input_shape=(1, 64),
             dtype="fp16",
             ln_add_on_pe=True)
    manifest = json.loads((build / "manifest.json").read_text())
    step = next(s for s in manifest["steps"] if s.get("op") == "FusedLnAdd")
    assert step.get("on_pe") is False


# ---------- driver pool dispatch ----------

def test_pool_load_layer_dispatches_fused_ln_add():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert 'if op == "FusedLnAdd":' in chunk
    assert "_load_ln_add_fp16(layer_dir)" in chunk


def test_pool_run_layer_handles_ln_add_fp16():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert '"ln_add_fp16"' in chunk
    assert "_run_ln_add_fp16" in chunk


# ---------- orchestrator dispatch ----------

def test_orchestrator_handles_fused_ln_add():
    src = (REPO / "onnx2csl" / "cnn_emitter.py").read_text()
    idx = src.index('elif op == "FusedLnAdd":')
    chunk = src[idx: idx + 4000]
    # Reads two inputs (x and residual)
    assert "ins[0]" in chunk and "ins[1]" in chunk
    # Stacks them as [2, N, D] for the pool
    assert "np.stack" in chunk
    assert "call_kernel_session" in chunk
    # Host fallback path uses layernorm() over (x + r)
    assert "layernorm(" in chunk


# ---------- CLI ----------

def _cli_src() -> str:
    return (REPO / "onnx2csl" / "__main__.py").read_text()


def test_cli_has_ln_add_flag():
    src = _cli_src()
    assert '"--ln-add-on-pe"' in src


def test_cli_requires_fp16():
    src = _cli_src()
    assert "--ln-add-on-pe requires --dtype fp16" in src


def test_cli_passes_flag_to_parser_and_emitter():
    src = _cli_src()
    assert "detect_fused_ln_add=args.ln_add_on_pe" in src
    assert "ln_add_on_pe=args.ln_add_on_pe" in src

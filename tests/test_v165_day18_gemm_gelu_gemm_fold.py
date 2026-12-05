"""v1.65 Day 18 #1c Phase 1: parser fold extension to Gemm-GELU-Gemm.

Validates the activation-type field on FusedMlpLayer + the new
`fused_mlp_allow_gelu` parse parameter. The on-PE GELU kernel
variant is Phase 2 — for now, GELU-activation FusedMlpLayer routes
through the orchestrator's host fallback (host_only is forced
when activation != "relu").
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from onnx2csl.parser import (
    FusedMlpLayer, GeluLayer, GemmLayer, ReluLayer,
    _detect_mlp_pattern, parse,
)

REPO = Path(__file__).resolve().parent.parent


def _gemm(in_dim, out_dim, name, in_tensor, out_tensor):
    rng = np.random.default_rng(0)
    return GemmLayer(
        name=name, inputs=[in_tensor], output=out_tensor,
        weight=rng.standard_normal((out_dim, in_dim)).astype(np.float32),
        bias=np.zeros(out_dim, dtype=np.float32),
        in_dim=in_dim, out_dim=out_dim,
    )


def _ffn_layers(act_layer):
    """Build a Gemm-act-Gemm chain with single-consumer topology."""
    return [
        _gemm(64, 256, "ffn_up", "x", "h"),
        act_layer,
        _gemm(256, 64, "ffn_down", "hact", "y"),
    ]


# ---------- fold extension ----------

def test_fold_relu_default_path_unchanged():
    """Without allow_gelu=True the fold behaves exactly as before:
    Gemm-ReLU-Gemm folds, Gemm-GELU-Gemm doesn't."""
    layers = _ffn_layers(ReluLayer(name="r", inputs=["h"], output="hact"))
    out = _detect_mlp_pattern(layers, allow_gelu=False)
    fmlp = [l for l in out if isinstance(l, FusedMlpLayer)]
    assert len(fmlp) == 1
    assert fmlp[0].activation == "relu"


def test_fold_gelu_only_when_allow_gelu_set():
    """With allow_gelu=False (default): Gemm-GELU-Gemm does NOT fold.
    With allow_gelu=True: it folds, activation='gelu'."""
    def make():
        return _ffn_layers(GeluLayer(name="g", inputs=["h"], output="hact"))

    out_off = _detect_mlp_pattern(make(), allow_gelu=False)
    assert not any(isinstance(l, FusedMlpLayer) for l in out_off)

    out_on = _detect_mlp_pattern(make(), allow_gelu=True)
    fmlp = [l for l in out_on if isinstance(l, FusedMlpLayer)]
    assert len(fmlp) == 1
    assert fmlp[0].activation == "gelu"
    assert fmlp[0].in_dim == 64
    assert fmlp[0].inter_dim == 256
    assert fmlp[0].out_dim == 64


def test_fold_mixed_activations_in_same_model():
    """Two FFN blocks, one ReLU one GELU. With allow_gelu=True both fold;
    activation records the right type per block."""
    layers = [
        _gemm(64, 256, "block1_up", "x",   "h1"),
        ReluLayer(name="r1", inputs=["h1"], output="hr1"),
        _gemm(256, 64, "block1_down", "hr1", "out1"),
        _gemm(64, 256, "block2_up",   "out1", "h2"),
        GeluLayer(name="g2", inputs=["h2"], output="hg2"),
        _gemm(256, 64, "block2_down", "hg2", "out2"),
    ]
    out = _detect_mlp_pattern(layers, allow_gelu=True)
    fmlp = [l for l in out if isinstance(l, FusedMlpLayer)]
    assert len(fmlp) == 2
    assert fmlp[0].activation == "relu"
    assert fmlp[1].activation == "gelu"


# ---------- CLI plumbing ----------

def _cli_src() -> str:
    return (REPO / "onnx2csl" / "__main__.py").read_text()


def test_cli_has_allow_gelu_flag():
    src = _cli_src()
    assert '"--fused-mlp-allow-gelu"' in src
    assert "fused_mlp_allow_gelu=args.fused_mlp_allow_gelu" in src


# ---------- emit + orchestrator wiring ----------

def test_emit_cnn_emits_activation_in_manifest(tmp_path):
    """The FusedMlp manifest step must carry the activation field so
    the orchestrator can route ReLU vs GELU correctly."""
    from onnx2csl.cnn_emitter import emit_cnn
    from onnx2csl.parser import ParsedModel
    import json
    layer = FusedMlpLayer(
        name="ffn",
        in_dim=64, inter_dim=256, out_dim=64,
        activation="gelu",
        W1=np.eye(64, 256, dtype=np.float32).T,  # [256, 64]
        b1=np.zeros(256, dtype=np.float32),
        W2=np.eye(256, 64, dtype=np.float32).T,  # [64, 256]
        b2=np.zeros(64, dtype=np.float32),
        inputs=["x"], output="y",
    )
    pm = ParsedModel(layers=[layer], input_dim=64, output_dim=64)
    build = tmp_path / "build"
    emit_cnn(pm, build, input_shape=(1, 64), dtype="fp16")
    manifest = json.loads((build / "manifest.json").read_text())
    step = next(s for s in manifest["steps"] if s.get("op") == "FusedMlp")
    assert step.get("activation") == "gelu"


def test_orchestrator_forces_host_when_activation_is_gelu():
    """The orchestrator's FusedMlp branch must promote to host_only
    when activation != 'relu' — the on-PE kernels are ReLU-only."""
    src = (REPO / "onnx2csl" / "cnn_emitter.py").read_text()
    idx = src.index('elif op == "FusedMlp":')
    chunk = src[idx: idx + 4000]
    # Activation check + host_only promotion
    assert 'step.get("activation"' in chunk
    assert '!= "relu"' in chunk
    assert "host_only = True" in chunk
    # GELU math present in the host path
    assert "erf(" in chunk
    # ReLU math still present (else branch)
    assert "np.maximum(" in chunk

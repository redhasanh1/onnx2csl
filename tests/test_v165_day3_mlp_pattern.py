"""v1.65 Day 3: parser detection of Gemm -> ReLU -> Gemm subgraphs
into FusedMlpLayer. Pure unit tests against the parser's
_detect_mlp_pattern pass.
"""
from __future__ import annotations

import numpy as np

from onnx2csl.parser import (
    FusedMlpLayer, GemmLayer, ReluLayer, ResidualAddLayer,
    _detect_mlp_pattern,
)


def _gemm(name: str, in_dim: int, out_dim: int,
          inp: str, out: str, seed: int = 0) -> GemmLayer:
    rng = np.random.default_rng(seed)
    return GemmLayer(
        name=name, in_dim=in_dim, out_dim=out_dim,
        weight=(rng.standard_normal((out_dim, in_dim)) * 0.1).astype(np.float32),
        bias=(rng.standard_normal(out_dim) * 0.05).astype(np.float32),
        inputs=[inp], output=out,
    )


def _relu(name: str, inp: str, out: str) -> ReluLayer:
    return ReluLayer(name=name, inputs=[inp], output=out)


def test_detects_canonical_ffn_pattern():
    """Standard DistilBERT-like FFN: Gemm(H->4H) -> ReLU -> Gemm(4H->H).
    Three layers in, one FusedMlpLayer out."""
    layers = [
        _gemm("ffn_up",   in_dim=16, out_dim=64, inp="x",   out="y1"),
        _relu("ffn_relu", inp="y1", out="y1_r"),
        _gemm("ffn_dn",   in_dim=64, out_dim=16, inp="y1_r", out="y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert len(folded) == 1
    fused = folded[0]
    assert isinstance(fused, FusedMlpLayer)
    assert fused.in_dim    == 16
    assert fused.inter_dim == 64
    assert fused.out_dim   == 16
    assert fused.inputs == ["x"]
    assert fused.output == "y"
    # Weights preserved
    assert fused.W1.shape == (64, 16)
    assert fused.b1.shape == (64,)
    assert fused.W2.shape == (16, 64)
    assert fused.b2.shape == (16,)


def test_detects_asymmetric_mlp():
    """in_dim != out_dim is allowed — the detector folds whatever
    matches the topology, the emit-side decides whether the kernel
    fits."""
    layers = [
        _gemm("g1", in_dim=8,  out_dim=32, inp="x", out="h"),
        _relu("r",  inp="h", out="h_r"),
        _gemm("g2", in_dim=32, out_dim=4,  inp="h_r", out="y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert len(folded) == 1
    assert isinstance(folded[0], FusedMlpLayer)
    assert folded[0].in_dim    == 8
    assert folded[0].inter_dim == 32
    assert folded[0].out_dim   == 4


def test_rejects_intermediate_dim_mismatch():
    """If Gemm1.out_dim != Gemm2.in_dim, the topology is broken and
    we must NOT fold (would produce wrong results)."""
    layers = [
        _gemm("g1", in_dim=16, out_dim=64, inp="x",  out="h"),
        _relu("r",  inp="h", out="h_r"),
        _gemm("g2", in_dim=32, out_dim=16, inp="h_r", out="y"),  # wrong in_dim
    ]
    folded = _detect_mlp_pattern(layers)
    assert len(folded) == 3
    assert isinstance(folded[1], ReluLayer)


def test_rejects_when_intermediate_has_extra_consumer():
    """If the intermediate ReLU output is consumed by a third layer
    (e.g. a skip connection that needs the unprocessed activation),
    fusing would lose data. Must not fold."""
    layers = [
        _gemm("g1", in_dim=16, out_dim=64, inp="x",  out="h"),
        _relu("r",  inp="h", out="h_r"),
        _gemm("g2", in_dim=64, out_dim=16, inp="h_r", out="y"),
        # Extra consumer of h_r — this would be lost if we folded.
        ResidualAddLayer(name="skip", inputs=["h_r", "y"], output="y_final"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert any(isinstance(l, ReluLayer) for l in folded), \
        "must NOT fold when ReLU output has multiple consumers"
    assert not any(isinstance(l, FusedMlpLayer) for l in folded)


def test_rejects_when_gemm1_output_has_extra_consumer():
    """If y1 is consumed by something OTHER than the ReLU, fusing
    loses that consumer's data."""
    layers = [
        _gemm("g1", in_dim=16, out_dim=64, inp="x",  out="h"),
        _relu("r",  inp="h", out="h_r"),
        _gemm("g2", in_dim=64, out_dim=16, inp="h_r", out="y"),
        # Reads h directly (pre-ReLU) — fusing would erase this access.
        ResidualAddLayer(name="skip", inputs=["h", "y"], output="y_final"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert not any(isinstance(l, FusedMlpLayer) for l in folded)


def test_rejects_non_consecutive_pattern():
    """If layers are interleaved (Gemm -> something -> ReLU -> Gemm),
    the simple consecutive-3-layers detector skips. (A more
    sophisticated detector could walk dependencies; not Day 3 scope.)"""
    layers = [
        _gemm("g1", in_dim=16, out_dim=64, inp="x", out="h"),
        # Some unrelated layer here.
        ResidualAddLayer(name="other", inputs=["unused1", "unused2"], output="other_out"),
        _relu("r",  inp="h", out="h_r"),
        _gemm("g2", in_dim=64, out_dim=16, inp="h_r", out="y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert not any(isinstance(l, FusedMlpLayer) for l in folded)


def test_preserves_non_matching_layers():
    """Layers that don't match the pattern flow through unchanged.
    Sandwich a FusedMlp between an unrelated Gemm and a Relu."""
    pre = _gemm("pre", in_dim=8, out_dim=16, inp="input", out="x")
    layers = [
        pre,
        _gemm("g1", in_dim=16, out_dim=64, inp="x", out="h"),
        _relu("r",  inp="h", out="h_r"),
        _gemm("g2", in_dim=64, out_dim=16, inp="h_r", out="y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert len(folded) == 2
    assert folded[0] is pre  # untouched
    assert isinstance(folded[1], FusedMlpLayer)


def test_handles_two_back_to_back_mlp_blocks():
    """Two FFN blocks in a row (e.g. transformer with no LN between)
    should each fold into their own FusedMlpLayer."""
    layers = [
        _gemm("a1", in_dim=16, out_dim=64, inp="x",  out="h1"),
        _relu("ar", inp="h1", out="h1_r"),
        _gemm("a2", in_dim=64, out_dim=16, inp="h1_r", out="y1"),
        _gemm("b1", in_dim=16, out_dim=64, inp="y1", out="h2"),
        _relu("br", inp="h2", out="h2_r"),
        _gemm("b2", in_dim=64, out_dim=16, inp="h2_r", out="y2"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert len(folded) == 2
    assert all(isinstance(l, FusedMlpLayer) for l in folded)
    assert folded[0].inputs == ["x"]
    assert folded[1].inputs == ["y1"]


def test_empty_layers_returns_empty():
    assert _detect_mlp_pattern([]) == []


def test_returns_original_list_when_no_pattern():
    """No false positives on a flat Gemm chain (no ReLU between)."""
    layers = [
        _gemm("g1", in_dim=8, out_dim=16, inp="x",  out="h"),
        _gemm("g2", in_dim=16, out_dim=4, inp="h", out="y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert folded == layers

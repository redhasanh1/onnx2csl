"""v1.65 Day 6: parser budget guard.

Before Day 6: _detect_mlp_pattern folded ANY Gemm-ReLU-Gemm matching
the topology. DistilBERT FFN (in=768 inter=3072 out=768) folded, then
crashed at emit time in _pick_width_fused_mlp with OverflowError.

After Day 6: parser consults the same budget formula and refuses to
fold shapes the kernel can't handle. The Gemms stay un-fused and
route through SUMMA / batched / row-shard paths normally.
"""
from __future__ import annotations

import numpy as np

from onnx2csl.parser import (
    FusedMlpLayer, GemmLayer, ReluLayer,
    _detect_mlp_pattern,
    _fused_mlp_shape_fits,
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


# ---- budget-fits function ----

def test_budget_accepts_moderate_shapes():
    """Moderate transformer FFN sizes that the Day 1/2 smoke validated."""
    assert _fused_mlp_shape_fits(16, 64, 16)
    assert _fused_mlp_shape_fits(64, 256, 64)
    assert _fused_mlp_shape_fits(128, 512, 128)


def test_budget_rejects_distilbert_ffn():
    """DistilBERT FFN: in=768 inter=3072 out=768. Does NOT fit any
    feasible width — would crash emit_cnn before this guard existed."""
    assert not _fused_mlp_shape_fits(768, 3072, 768)


def test_budget_rejects_when_no_even_divisible_width():
    """in=7 inter=21 (odd) -> no width divides cleanly."""
    assert not _fused_mlp_shape_fits(7, 21, 7)


def test_budget_rejects_asymmetric_too_big():
    """in=512 inter=4096 (e.g. GPT-2 small FFN) — still too big."""
    assert not _fused_mlp_shape_fits(512, 4096, 512)


# ---- _detect_mlp_pattern integration ----

def test_detector_folds_moderate_shape():
    """Sanity: the Day 3 detector still works at shapes the budget
    accepts."""
    layers = [
        _gemm("g1", 16, 64, "x", "h"),
        ReluLayer(name="r", inputs=["h"], output="h_r"),
        _gemm("g2", 64, 16, "h_r", "y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert len(folded) == 1
    assert isinstance(folded[0], FusedMlpLayer)


def test_detector_skips_distilbert_shape():
    """The new budget guard: DistilBERT-scale Gemm-ReLU-Gemm stays
    as three separate layers because the fused kernel can't fit."""
    layers = [
        _gemm("g1", 768, 3072, "x", "h"),
        ReluLayer(name="r", inputs=["h"], output="h_r"),
        _gemm("g2", 3072, 768, "h_r", "y"),
    ]
    folded = _detect_mlp_pattern(layers)
    # Must NOT fold — should remain 3 layers (Gemm, ReLU, Gemm)
    assert len(folded) == 3
    assert isinstance(folded[0], GemmLayer)
    assert isinstance(folded[1], ReluLayer)
    assert isinstance(folded[2], GemmLayer)
    assert not any(isinstance(l, FusedMlpLayer) for l in folded)


def test_detector_skips_gpt2_shape():
    """GPT-2 small FFN: in=768 inter=3072 (same as DistilBERT). Same
    skip."""
    layers = [
        _gemm("g1", 768, 3072, "x", "h"),
        ReluLayer(name="r", inputs=["h"], output="h_r"),
        _gemm("g2", 3072, 768, "h_r", "y"),
    ]
    folded = _detect_mlp_pattern(layers)
    assert not any(isinstance(l, FusedMlpLayer) for l in folded)


def test_detector_mixed_shapes():
    """A model with BOTH a moderate FFN (folds) and a DistilBERT FFN
    (doesn't fold) — the guard works per-occurrence."""
    layers = [
        # Moderate FFN: folds
        _gemm("a1", 16, 64, "x",   "h1"),
        ReluLayer(name="ar", inputs=["h1"], output="h1_r"),
        _gemm("a2", 64, 16, "h1_r", "y1"),
        # DistilBERT FFN: doesn't fold
        _gemm("b1", 768, 3072, "y1", "h2"),
        ReluLayer(name="br", inputs=["h2"], output="h2_r"),
        _gemm("b2", 3072, 768, "h2_r", "y2"),
    ]
    folded = _detect_mlp_pattern(layers)
    # 1 fused + 3 unfolded = 4 layers
    assert len(folded) == 4
    assert isinstance(folded[0], FusedMlpLayer)
    assert isinstance(folded[1], GemmLayer)
    assert isinstance(folded[2], ReluLayer)
    assert isinstance(folded[3], GemmLayer)


def test_emit_side_picker_agrees_with_parser_guard():
    """Cross-check: the parser's budget formula must accept exactly
    the shapes that cnn_emitter._pick_width_fused_mlp accepts.
    Mismatched behavior would cause the parser to reject a shape that
    emit could handle (lost optimization opportunity) OR accept a
    shape that emit can't (the original crash bug)."""
    from onnx2csl.cnn_emitter import _pick_width_fused_mlp
    for (in_dim, inter_dim, out_dim) in [
        (16, 64, 16),
        (32, 128, 32),
        (64, 256, 64),
        (128, 512, 128),
        (256, 1024, 256),
    ]:
        if _fused_mlp_shape_fits(in_dim, inter_dim, out_dim):
            # emit picker MUST succeed (no OverflowError)
            _pick_width_fused_mlp(in_dim, inter_dim, out_dim)

    # And vice-versa: shapes the parser rejects must overflow the picker.
    import pytest
    for (in_dim, inter_dim, out_dim) in [
        (768, 3072, 768),
        (512, 4096, 512),
    ]:
        assert not _fused_mlp_shape_fits(in_dim, inter_dim, out_dim)
        with pytest.raises(OverflowError):
            _pick_width_fused_mlp(in_dim, inter_dim, out_dim)

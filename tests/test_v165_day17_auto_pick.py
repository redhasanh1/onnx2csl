"""v1.65 Day 17 #2: --auto flag for per-layer shape derivation.

Validates the _auto_pick helper produces correct shape kwargs from a
ParsedModel + seq_len, and that the CLI plumbing applies them when
--auto is set.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np

from onnx2csl.cnn_emitter import _auto_pick
from onnx2csl.parser import (
    FusedLnAddLayer, FusedMlpLayer, GatherLayer, GeluLayer, GemmLayer,
    LayerNormLayer, ParsedModel, ReluLayer, RmsNormLayer,
)

REPO = Path(__file__).resolve().parent.parent


def _gemm(in_dim, out_dim, name="g"):
    rng = np.random.default_rng(0)
    return GemmLayer(
        name=name, inputs=["x"], output="y",
        weight=rng.standard_normal((out_dim, in_dim)).astype(np.float32),
        bias=np.zeros(out_dim, dtype=np.float32),
        in_dim=in_dim, out_dim=out_dim,
    )


def _ln(D, name="ln"):
    return LayerNormLayer(
        name=name, inputs=["x"], output="y",
        weight=np.ones(D, dtype=np.float32),
        bias=np.zeros(D, dtype=np.float32),
    )


def _gelu(name="g"):
    return GeluLayer(name=name, inputs=["x"], output="y")


def _gather(V, D, name="emb"):
    rng = np.random.default_rng(0)
    return GatherLayer(
        name=name, inputs=["idx"], output="y",
        weight=rng.standard_normal((V, D)).astype(np.float32),
        indices=None, axis=0,
    )


# ---------- empty model: picker returns no picks ----------

def test_auto_pick_empty_model():
    pm = ParsedModel(layers=[], input_dim=0, output_dim=0)
    picks = _auto_pick(pm, seq_len=16)
    assert picks == {"_auto_picked": []}


# ---------- LayerNorm + GELU + FFN at small shape ----------

def test_auto_pick_small_transformer():
    """A tiny transformer block: Gemm -> ReLU -> Gemm + LN + GELU.
    seq_len=16, D=64. Picks should turn on all four ops."""
    pm = ParsedModel(
        layers=[
            _gemm(64, 64, "in_proj"),
            _ln(64, "ln0"),
            _gelu("gelu0"),
            _gemm(64, 256, "ffn_up"),
            ReluLayer(name="r", inputs=["h"], output="hr"),
            _gemm(256, 64, "ffn_down"),
        ],
        input_dim=64, output_dim=64,
    )
    picks = _auto_pick(pm, seq_len=16)
    assert picks.get("layernorm_on_pe") is True
    assert picks.get("layernorm_seq_len") == 16
    assert picks.get("gelu_on_pe") is True
    assert picks.get("gelu_shape") == (16, 64)
    assert picks.get("fused_mlp_on_pe") is True
    # H=64 I=256 fits 1D, NOT 2D
    assert picks.get("fused_mlp_2d_on_pe", False) is False


# ---------- DistilBERT-shape FFN forces 2D ----------

def test_auto_pick_distilbert_ffn_needs_2d():
    """Gemm-ReLU-Gemm at DistilBERT FFN dims: 768 -> 3072 -> 768.
    1D doesn't fit; auto-pick should enable 2D + set batch."""
    pm = ParsedModel(
        layers=[
            _gemm(768, 3072, "ffn_up"),
            ReluLayer(name="r", inputs=["h"], output="hr"),
            _gemm(3072, 768, "ffn_down"),
        ],
        input_dim=768, output_dim=768,
    )
    picks = _auto_pick(pm, seq_len=16)
    assert picks.get("fused_mlp_on_pe") is True
    assert picks.get("fused_mlp_2d_on_pe") is True
    assert picks.get("fused_mlp_2d_batch") == 16


# ---------- Gather embedding lookup, fits + doesn't fit ----------

def test_auto_pick_small_vocab_gather_on():
    """Tiny vocab (V=128 D=64) fits single-PE budget."""
    pm = ParsedModel(
        layers=[
            _gather(V=128, D=64, name="emb"),
            _gemm(64, 64),
        ],
        input_dim=64, output_dim=64,
    )
    picks = _auto_pick(pm, seq_len=16)
    assert picks.get("gather_on_pe") is True
    assert picks.get("gather_shape") == (128, 64, 16)


def test_auto_pick_distilbert_vocab_routes_phase5_host_tiled():
    """DistilBERT vocab (30522 x 768 = 47 MB) doesn't fit single PE or
    any on-PE-full-y variant. Pre-Phase-5 the picker disabled gather
    entirely; Day 18 #3 Phase 5 (host-tiled) unlocks it by collapsing
    the on-PE y allocation to N_HOST_TILE*D and streaming tiles back to
    the host. Picker must now route to Phase 5 + record the host-tile
    annotation."""
    pm = ParsedModel(
        layers=[
            _gather(V=30522, D=768, name="emb"),
            _gemm(768, 768),
        ],
        input_dim=768, output_dim=768,
    )
    picks = _auto_pick(pm, seq_len=16)
    assert picks.get("gather_on_pe") is True
    assert picks.get("gather_shape") == (30522, 768, 16)
    notes = " ".join(picks["_auto_picked"])
    assert "host-tiled" in notes
    assert "N_HOST_TILE=" in notes


# ---------- FusedLnAdd presence ----------

def test_auto_pick_fused_ln_add_present():
    pm = ParsedModel(
        layers=[
            _gemm(64, 64),
            FusedLnAddLayer(
                name="lna", inputs=["x", "r"], output="y",
                weight=np.ones(64, dtype=np.float32),
                bias=np.zeros(64, dtype=np.float32),
                epsilon=1e-5,
            ),
        ],
        input_dim=64, output_dim=64,
    )
    picks = _auto_pick(pm, seq_len=8)
    assert picks.get("ln_add_on_pe") is True
    assert picks.get("layernorm_on_pe") is True   # FusedLnAdd implies LN


# ---------- CLI flag plumbing ----------

def _cli_src() -> str:
    return (REPO / "onnx2csl" / "__main__.py").read_text()


def test_cli_has_auto_flags():
    src = _cli_src()
    assert '"--auto"' in src
    assert '"--auto-seq-len"' in src


def test_cli_auto_requires_fp16():
    src = _cli_src()
    assert "--auto requires --dtype fp16" in src


def test_cli_auto_calls_picker_and_applies():
    src = _cli_src()
    assert "_auto_pick(dry_model, seq_len=args.auto_seq_len)" in src
    # User-supplied values should NOT be overridden by auto.
    assert "if auto.get(\"fused_mlp_on_pe\") and not args.fused_mlp_on_pe:" in src
    assert "if auto.get(\"gelu_on_pe\") and not args.gelu_on_pe:" in src
    assert "if auto.get(\"gather_on_pe\") and not args.gather_on_pe:" in src

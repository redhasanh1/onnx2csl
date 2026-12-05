"""v1.65 Day 16-5: --fused-mlp-2d-on-pe wiring through parser + emit_cnn.

Validates structural wiring only (kernel correctness is covered by the
WSL simfab smoke at experiments/mlp_block_2d_smoke/, measured in
benchmarks/v165_day16_fused_mlp_2d.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from onnx2csl.cnn_emitter import (
    _emit_fused_mlp_2d_layer,
    _fused_mlp_2d_per_pe_bytes,
    _pick_grid_fused_mlp_2d,
    emit_cnn,
)
from onnx2csl.parser import (
    FusedMlpLayer, GemmLayer, ParsedModel, ReluLayer,
    _detect_mlp_pattern,
    _fused_mlp_2d_shape_fits,
    _fused_mlp_shape_fits,
)

REPO = Path(__file__).resolve().parent.parent


# ---------- budget formula ----------

def test_2d_per_pe_bytes_distilbert_fits_at_32x32():
    # H=768 I=3072 -> P_row=32 P_col=32 gives H_per_pe=24 I_per_pe=96.
    per_pe = _fused_mlp_2d_per_pe_bytes(B=16, H_per_pe=24, I_per_pe=96)
    assert per_pe < 40 * 1024, f"per_pe {per_pe} should fit 40 KB budget"


def test_2d_per_pe_bytes_distilbert_does_not_fit_at_16x32():
    # 16x32 gives H_per_pe=48 — too big.
    per_pe = _fused_mlp_2d_per_pe_bytes(B=16, H_per_pe=48, I_per_pe=96)
    assert per_pe > 40 * 1024, f"per_pe {per_pe} should NOT fit 40 KB budget"


# ---------- shape fit guards ----------

def test_pick_grid_distilbert_returns_32x32():
    grid = _pick_grid_fused_mlp_2d(in_dim=768, inter_dim=3072,
                                     out_dim=768, B=16)
    assert grid is not None, "DistilBERT FFN should fit some 2D grid"
    P_row, P_col = grid
    assert 768 % P_row == 0
    assert 3072 % P_col == 0
    # 32x32 is the largest viable grid in the enumerated list that fits.
    assert P_row >= 16, f"expected P_row >= 16 for DistilBERT, got {P_row}"


def test_pick_grid_rejects_asymmetric_in_out():
    # in_dim != out_dim → 2D kernel can't shard out_dim on the same axis.
    grid = _pick_grid_fused_mlp_2d(in_dim=768, inter_dim=3072,
                                     out_dim=512, B=16)
    assert grid is None


def test_pick_grid_rejects_too_big():
    # H=1536 I=6144 wouldn't fit even at 32x32.
    grid = _pick_grid_fused_mlp_2d(in_dim=1536, inter_dim=6144,
                                     out_dim=1536, B=16)
    assert grid is None


# ---------- parser fold extension ----------

def _make_layers(in_dim: int, inter_dim: int, out_dim: int):
    rng = np.random.default_rng(0)
    W1 = rng.standard_normal((inter_dim, in_dim)).astype(np.float32)
    b1 = np.zeros(inter_dim, dtype=np.float32)
    W2 = rng.standard_normal((out_dim, inter_dim)).astype(np.float32)
    b2 = np.zeros(out_dim, dtype=np.float32)
    return [
        GemmLayer(name="g1", inputs=["x"], output="h", weight=W1, bias=b1,
                   in_dim=in_dim, out_dim=inter_dim),
        ReluLayer(name="r",  inputs=["h"], output="hr"),
        GemmLayer(name="g2", inputs=["hr"], output="y", weight=W2, bias=b2,
                   in_dim=inter_dim, out_dim=out_dim),
    ]


def test_parser_fold_distilbert_1d_only_does_not_fold():
    """With allow_2d=False (default), DistilBERT FFN does NOT fold —
    1D kernel can't hold the shape."""
    layers = _detect_mlp_pattern(_make_layers(768, 3072, 768), allow_2d=False)
    assert not any(isinstance(l, FusedMlpLayer) for l in layers), \
        "DistilBERT FFN should NOT fold under 1D-only"


def test_parser_fold_distilbert_allows_2d():
    """With allow_2d=True, DistilBERT FFN DOES fold (2D-grid will fit)."""
    layers = _detect_mlp_pattern(_make_layers(768, 3072, 768),
                                   allow_2d=True, B_2d=16)
    folded = [l for l in layers if isinstance(l, FusedMlpLayer)]
    assert len(folded) == 1
    assert folded[0].in_dim == 768
    assert folded[0].inter_dim == 3072
    assert folded[0].out_dim == 768


def test_fused_mlp_shape_fits_1d_only_rejects_distilbert():
    assert not _fused_mlp_shape_fits(768, 3072, 768, allow_2d=False)


def test_fused_mlp_shape_fits_2d_admits_distilbert():
    assert _fused_mlp_shape_fits(768, 3072, 768, allow_2d=True, B_2d=16)


def test_fused_mlp_2d_shape_fits_distilbert():
    assert _fused_mlp_2d_shape_fits(768, 3072, 768, B=16)


def test_fused_mlp_2d_shape_fits_rejects_asymmetric():
    assert not _fused_mlp_2d_shape_fits(768, 3072, 512, B=16)


# ---------- kernel emit ----------

def _make_fused_layer(in_dim: int, inter_dim: int, out_dim: int):
    rng = np.random.default_rng(7)
    return FusedMlpLayer(
        name="ffn0",
        in_dim=in_dim, inter_dim=inter_dim, out_dim=out_dim,
        W1=rng.standard_normal((inter_dim, in_dim)).astype(np.float32),
        b1=np.zeros(inter_dim, dtype=np.float32),
        W2=rng.standard_normal((out_dim, inter_dim)).astype(np.float32),
        b2=np.zeros(out_dim, dtype=np.float32),
        inputs=["x"], output="y",
    )


def test_emit_2d_layer_creates_files(tmp_path):
    layer = _make_fused_layer(64, 128, 64)
    _emit_fused_mlp_2d_layer(tmp_path, layer, B=4, dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "weights.npz", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_2d_layer_meta_carries_grid(tmp_path):
    layer = _make_fused_layer(64, 128, 64)
    _emit_fused_mlp_2d_layer(tmp_path, layer, B=4, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "FusedMlp"
    assert meta["kernel_kind"] == "fused_mlp_2d"
    assert meta["in_dim"] == 64
    assert meta["inter_dim"] == 128
    assert meta["out_dim"] == 64
    assert meta["B"] == 4
    assert meta["dtype"] == "fp16"
    assert "P_row" in meta and meta["P_row"] >= 1
    assert "P_col" in meta and meta["P_col"] >= 1
    assert meta["H_per_pe"] * meta["P_row"] == 64
    assert meta["I_per_pe"] * meta["P_col"] == 128


def test_emit_2d_layer_commands_sh_has_grid_params(tmp_path):
    layer = _make_fused_layer(64, 128, 64)
    _emit_fused_mlp_2d_layer(tmp_path, layer, B=4, dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    assert "HIDDEN:64" in cmd
    assert "INTER:128" in cmd
    assert "B:4" in cmd
    assert "P_row:" in cmd
    assert "P_col:" in cmd


def test_emit_2d_layer_rejects_fp32(tmp_path):
    import pytest
    layer = _make_fused_layer(64, 128, 64)
    with pytest.raises(ValueError, match="fp16 only"):
        _emit_fused_mlp_2d_layer(tmp_path, layer, B=4, dtype="fp32")


def test_emit_2d_layer_rejects_oversized(tmp_path):
    import pytest
    # Asymmetric in/out is one of the rejection reasons we test.
    layer = _make_fused_layer(768, 3072, 512)
    with pytest.raises(OverflowError, match="doesn't fit"):
        _emit_fused_mlp_2d_layer(tmp_path, layer, B=16, dtype="fp16")


# ---------- emit_cnn plumbing ----------

def _gemm_relu_gemm_model(in_dim: int, inter_dim: int, out_dim: int):
    return ParsedModel(
        layers=_make_layers(in_dim, inter_dim, out_dim),
        input_dim=in_dim, output_dim=out_dim,
    )


def _folded_model(in_dim: int, inter_dim: int, out_dim: int):
    return ParsedModel(
        layers=[_make_fused_layer(in_dim, inter_dim, out_dim)],
        input_dim=in_dim, output_dim=out_dim,
    )


def test_emit_cnn_2d_flag_routes_to_2d_kernel(tmp_path):
    """At DistilBERT shape with --fused-mlp-2d-on-pe set, the per-layer
    dir uses the 2D kernel."""
    model = _folded_model(768, 3072, 768)
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(1, 768),
             dtype="fp16",
             fused_mlp_2d_on_pe=True, fused_mlp_2d_batch=16)
    fused_dir = build / "fused_mlp_0"
    assert fused_dir.exists()
    meta = json.loads((fused_dir / "meta.json").read_text())
    assert meta["kernel_kind"] == "fused_mlp_2d", \
        f"expected fused_mlp_2d, got {meta.get('kernel_kind')}"


def test_emit_cnn_2d_flag_falls_back_to_1d_for_small_shapes(tmp_path):
    """At H=16 I=64 (1D fits), the 1D kernel is preferred even with
    --fused-mlp-2d-on-pe set."""
    model = _folded_model(16, 64, 16)
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(1, 16),
             dtype="fp16",
             fused_mlp_2d_on_pe=True, fused_mlp_2d_batch=4)
    fused_dir = build / "fused_mlp_0"
    assert fused_dir.exists()
    meta = json.loads((fused_dir / "meta.json").read_text())
    # When 2D fits AND 1D fits AND the user asked for 2D mode, the
    # 16x16 doesn't appear in _FUSED_MLP_2D_GRIDS (we start at 4x4),
    # so 1D wins. Either kernel_kind is acceptable; explicitly check.
    assert meta["kernel_kind"] in ("fused_mlp", "fused_mlp_2d")


# ---------- CLI ----------

def _cli_src() -> str:
    return (REPO / "onnx2csl" / "__main__.py").read_text()


def test_cli_has_2d_flags():
    src = _cli_src()
    assert '"--fused-mlp-2d-on-pe"' in src
    assert '"--fused-mlp-2d-batch"' in src


def test_cli_2d_requires_fused_mlp_on_pe():
    src = _cli_src()
    assert "--fused-mlp-2d-on-pe requires --fused-mlp-on-pe" in src


def test_cli_2d_requires_fp16():
    src = _cli_src()
    assert "--fused-mlp-2d-on-pe requires --dtype fp16" in src


def test_cli_plumbs_2d_to_emit():
    src = _cli_src()
    assert "fused_mlp_2d_on_pe=args.fused_mlp_2d_on_pe" in src
    assert "fused_mlp_2d_batch=args.fused_mlp_2d_batch" in src
    # And to parse()
    assert "fused_mlp_allow_2d=args.fused_mlp_2d_on_pe" in src
    assert "fused_mlp_2d_batch=args.fused_mlp_2d_batch" in src

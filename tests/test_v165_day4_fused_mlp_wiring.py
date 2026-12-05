"""v1.65 Day 4: fused MLP — width auto-picker + emit + driver pool wiring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import onnx2csl.cnn_emitter as ce
from onnx2csl.cnn_emitter import (
    _emit_fused_mlp_layer,
    _pick_width_fused_mlp,
)
from onnx2csl.parser import FusedMlpLayer


def _driver_src() -> str:
    return ce._KERNEL_SESSION_DRIVER


def _toy_layer(in_dim: int, inter_dim: int, out_dim: int, seed: int = 0) -> FusedMlpLayer:
    rng = np.random.default_rng(seed)
    return FusedMlpLayer(
        name=f"fmlp_{in_dim}_{inter_dim}_{out_dim}",
        in_dim=in_dim, inter_dim=inter_dim, out_dim=out_dim,
        W1=(rng.standard_normal((inter_dim, in_dim)) * 0.1).astype(np.float32),
        b1=(rng.standard_normal(inter_dim) * 0.05).astype(np.float32),
        W2=(rng.standard_normal((out_dim, inter_dim)) * 0.1).astype(np.float32),
        b2=(rng.standard_normal(out_dim) * 0.05).astype(np.float32),
        inputs=["x"], output="y",
    )


# ---------- width picker ----------

def test_pick_width_moderate_shape():
    """H=64 I=256 is the canonical 'moderate transformer' size; width=2
    should comfortably fit (W1 shard = 128*64*2 = 16KB, plenty of room)."""
    w = _pick_width_fused_mlp(in_dim=64, inter_dim=256, out_dim=64)
    assert w in (2, 4, 8)


def test_pick_width_h16_i64():
    """Same shape as v1.65 Day 1 / Day 2 smoke; should pick smallest
    feasible width."""
    w = _pick_width_fused_mlp(in_dim=16, inter_dim=64, out_dim=16)
    assert w >= 2
    assert 64 % w == 0 and 16 % w == 0


def test_pick_width_rejects_distilbert_scale():
    """DistilBERT FFN (in=768, inter=3072) doesn't fit single-row
    fabric at any feasible width. Confirms the limitation Day 4 will
    document."""
    with pytest.raises(OverflowError, match="2D-grid"):
        _pick_width_fused_mlp(in_dim=768, inter_dim=3072, out_dim=768)


def test_pick_width_respects_even_divisibility():
    """M_per_pe and M2_per_pe must both be even (u32-paired f16)."""
    w = _pick_width_fused_mlp(in_dim=8, inter_dim=32, out_dim=16)
    Mp = 32 // w
    M2p = 16 // w
    assert Mp % 2 == 0 and M2p % 2 == 0


# ---------- emit function ----------

def test_emit_creates_all_files(tmp_path):
    _emit_fused_mlp_layer(tmp_path, _toy_layer(16, 64, 16))
    for f in ("layout.csl", "pe_program.csl", "weights.npz",
              "meta.json", "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_meta_carries_kernel_kind(tmp_path):
    _emit_fused_mlp_layer(tmp_path, _toy_layer(16, 64, 16))
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["kernel_kind"] == "fused_mlp"
    assert meta["op"] == "FusedMlp"
    assert meta["dtype"] == "fp16"
    assert meta["in_dim"] == 16
    assert meta["inter_dim"] == 64
    assert meta["out_dim"] == 16


def test_emit_weights_npz_has_all_four(tmp_path):
    _emit_fused_mlp_layer(tmp_path, _toy_layer(16, 64, 16))
    weights = np.load(tmp_path / "weights.npz")
    for key, shape in (("W1", (64, 16)), ("b1", (64,)),
                       ("W2", (16, 64)), ("b2", (16,))):
        assert key in weights.files
        assert weights[key].shape == shape


def test_emit_commands_sh_passes_params(tmp_path):
    _emit_fused_mlp_layer(tmp_path, _toy_layer(16, 64, 16))
    cmd = (tmp_path / "commands.sh").read_text()
    meta = json.loads((tmp_path / "meta.json").read_text())
    expected_params = (
        f"--params=HIDDEN:{meta['in_dim']},INTER:{meta['inter_dim']},"
        f"M_per_pe:{meta['M_per_pe']},M2_per_pe:{meta['M2_per_pe']},"
        f"width:{meta['width']}"
    )
    assert expected_params in cmd


def test_emit_rejects_fp32(tmp_path):
    with pytest.raises(ValueError, match="fp16 only"):
        _emit_fused_mlp_layer(tmp_path, _toy_layer(16, 64, 16), dtype="fp32")


# ---------- driver pool wiring ----------

def test_pool_has_load_fused_mlp_fp16():
    src = _driver_src()
    assert "def _load_fused_mlp_fp16(layer_dir: Path) -> dict:" in src


def test_pool_has_run_fused_mlp_fp16():
    src = _driver_src()
    assert "def _run_fused_mlp_fp16(state: dict" in src


def test_pool_load_stages_W1_b1_W2_b2():
    """All four weights staged at session warmup, not per-call."""
    src = _driver_src()
    chunk = src[src.index("_load_fused_mlp_fp16"):]
    chunk = chunk[: chunk.index("def _run_fused_mlp_fp16")]
    for sym in ("W1", "b1", "W2", "b2"):
        assert f'runner.get_id("{sym}")' in chunk
        assert f"memcpy_h2d(s{sym}" in chunk


def test_pool_run_uses_rowbcast_for_x():
    """x is replicated across the fabric row via memcpy_h2d_rowbcast.
    Same convention as Day 2 multi-PE smoke."""
    src = _driver_src()
    chunk = src[src.index("_run_fused_mlp_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert "memcpy_h2d_rowbcast(syms[\"x\"]" in chunk


def test_pool_run_concatenates_per_pe_y2():
    """Each PE contributes M2_per_pe of y2; host concatenates to out_dim."""
    src = _driver_src()
    chunk = src[src.index("_run_fused_mlp_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert ".reshape(width, M2_per_pe).ravel()" in chunk
    assert "y2[:out_dim]" in chunk


def test_dispatch_load_handles_fused_mlp_op():
    """_load_layer must dispatch op='FusedMlp' to _load_fused_mlp_fp16
    BEFORE the Gemm/Conv branch."""
    src = _driver_src()
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert 'if op == "FusedMlp":' in chunk
    assert "_load_fused_mlp_fp16(layer_dir)" in chunk


def test_dispatch_run_handles_fused_mlp_kind():
    src = _driver_src()
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert 'if kk == "fused_mlp":' in chunk
    assert "_run_fused_mlp_fp16(state, x_path, y_path)" in chunk


# ---------- CLI flag ----------

def test_cli_has_fused_mlp_flag():
    src = (Path(__file__).resolve().parent.parent /
           "onnx2csl" / "__main__.py").read_text()
    assert '"--fused-mlp-on-pe"' in src
    assert "fp16" in src.lower()


def test_cli_passes_detect_fused_mlp_to_parser():
    src = (Path(__file__).resolve().parent.parent /
           "onnx2csl" / "__main__.py").read_text()
    assert "detect_fused_mlp=args.fused_mlp_on_pe" in src


def test_cli_rejects_fused_mlp_with_fp32():
    src = (Path(__file__).resolve().parent.parent /
           "onnx2csl" / "__main__.py").read_text()
    assert "--fused-mlp-on-pe requires --dtype fp16" in src

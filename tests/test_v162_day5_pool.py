"""v1.62 Day 5: rect-SUMMA persistent driver pool wiring + per-Gemm
emit_cnn dispatch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import onnx2csl.cnn_emitter as ce
from onnx2csl.cnn_emitter import _emit_summa_rect_kernel, emit_cnn
from onnx2csl.parser import GemmLayer, ParsedModel


def _driver_src() -> str:
    return ce._KERNEL_SESSION_DRIVER


# ---------- Pool template functions ----------

def test_pool_has_summa_rect_load():
    src = _driver_src()
    assert "def _load_summa_rect_fp16(layer_dir: Path) -> dict:" in src


def test_pool_has_summa_rect_run():
    src = _driver_src()
    assert "def _run_summa_rect_fp16(state: dict" in src


def test_pool_load_stages_W_via_cliff_distribution():
    """_load reads weights.npz, cliff-distributes W into A_tile."""
    src = _driver_src()
    chunk = src[src.index("_load_summa_rect_fp16"):]
    chunk = chunk[: chunk.index("def _run_summa_rect_fp16")]
    assert "weights.npz" in chunk
    assert "W_f32" in chunk and 'weights["W"]' in chunk
    # Cliff distribution shape: (P_row, Mt, P_col, Kt) -> transpose -> reshape
    assert "P_row, Mt, P_col, Kt" in chunk
    assert "transpose(0, 2, 3, 1)" in chunk
    # memcpy_h2d into sym "A" (capital — matches v1.60 SUMMA / Option-A symbol)
    assert "memcpy_h2d(sA" in chunk


def test_pool_load_keeps_bias_on_host():
    """b is loaded but stored in state for host-side add (kernel
    doesn't accept a bias)."""
    src = _driver_src()
    chunk = src[src.index("_load_summa_rect_fp16"):]
    chunk = chunk[: chunk.index("def _run_summa_rect_fp16")]
    assert 'b_f32' in chunk
    assert '"b": b_f32' in chunk


def test_pool_run_stages_X_transpose_as_B():
    """_run takes activation X [batch, K_real], transposes to [K, N],
    cliff-distributes as B, stages."""
    src = _driver_src()
    chunk = src[src.index("_run_summa_rect_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert "X.T" in chunk
    assert "B_mat" in chunk
    # B replication across P_row (Option A: K replicated on Y).
    assert "broadcast_to" in chunk
    # Bias add post-matmul.
    assert "b[:, None]" in chunk


def test_pool_run_returns_y_transposed_and_trimmed():
    """Output y is [N, M_real]: matmul C [M, N] transposed to [N, M]
    then trimmed to M_real columns (padding-aware)."""
    src = _driver_src()
    chunk = src[src.index("_run_summa_rect_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert "C.T[:, :M_real]" in chunk


# ---------- Dispatch wiring ----------

def test_load_layer_dispatches_summa_rect_first():
    """summa_rect kernel_kind has highest precedence in _load_layer
    (before gemm_batched_parallel and gemm_batched_fp16)."""
    src = _driver_src()
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    sr_idx = chunk.index('"summa_rect_gemm"')
    bp_idx = chunk.index('"gemm_batched_parallel"')
    assert sr_idx < bp_idx, "summa_rect must dispatch BEFORE gemm_batched_parallel"


def test_run_layer_dispatches_summa_rect_kind():
    src = _driver_src()
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert 'if kk == "summa_rect":' in chunk
    assert "_run_summa_rect_fp16(state, x_path, y_path)" in chunk


# ---------- Per-Gemm emit + weights.npz ----------

def _toy_model(M: int, K: int, seed: int = 0) -> ParsedModel:
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
    b = (rng.standard_normal(M) * 0.05).astype(np.float32)
    return ParsedModel(
        layers=[GemmLayer(name="g0", in_dim=K, out_dim=M, weight=W, bias=b,
                          inputs=["input"], output="out")],
        input_dim=K, output_dim=M,
    )


def test_emit_per_gemm_summa_rect_dir_has_weights(tmp_path):
    """When a Gemm's shape fits the summa_rect grid, emit_cnn must
    place a per-Gemm dir (gemm_0/) with weights.npz containing W and b.
    Without weights.npz, the pool's _load can't stage W."""
    model = _toy_model(16, 16)  # Mt*P_row=16=4*4, Kt*P_col=16=4*4
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(4, 16), dtype="fp16",
             summa_rect_on_pe=True,
             summa_rect_shape=(4, 4, 4, 4, 4))
    gemm_dir = build / "gemm_0"
    assert gemm_dir.exists()
    assert (gemm_dir / "weights.npz").exists()
    weights = np.load(gemm_dir / "weights.npz")
    assert "W" in weights.files
    assert "b" in weights.files
    # Padded to (M_summa, K_summa) = (16, 16)
    assert weights["W"].shape == (16, 16)
    assert weights["b"].shape == (16,)


def test_emit_per_gemm_summa_rect_meta_carries_M_real(tmp_path):
    """Per-Gemm meta.json must carry M_real + K_real so the pool's
    _run can trim padding on read-back."""
    model = _toy_model(16, 12)  # K_real=12, gets padded to K_summa=16
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(4, 12), dtype="fp16",
             summa_rect_on_pe=True,
             summa_rect_shape=(4, 4, 4, 4, 4))
    meta = json.loads((build / "gemm_0" / "meta.json").read_text())
    assert meta["kernel_kind"] == "summa_rect_gemm"
    assert meta["M_real"] == 16
    assert meta["K_real"] == 12
    assert meta["M"] == 16     # padded
    assert meta["K"] == 16


def test_emit_per_gemm_summa_rect_skips_shape_mismatch(tmp_path):
    """A Gemm WAY bigger than the configured grid must NOT route to
    rect-SUMMA — it falls through to the existing dispatch instead.
    Otherwise _emit_summa_rect_kernel raises 'too big' inside emit_cnn
    and crashes the whole emit."""
    model = _toy_model(64, 64)  # vs grid Mt*P_row=16
    build = tmp_path / "build"
    emit_cnn(model, build, input_shape=(4, 64), dtype="fp16",
             summa_rect_on_pe=True,
             summa_rect_shape=(4, 4, 4, 4, 4))
    meta = json.loads((build / "gemm_0" / "meta.json").read_text())
    # Should be the legacy fp16 path, NOT summa_rect.
    assert meta.get("kernel_kind") != "summa_rect_gemm"


def test_emit_summa_rect_kernel_writes_run_layer_per_call(tmp_path):
    """The per-call run_layer.py fallback is the path users can run
    directly without the pool. Must exist and accept --input/--output."""
    _emit_summa_rect_kernel(tmp_path, P_row=2, P_col=4, Mt=4, Kt=4, Nt=4)
    rl = (tmp_path / "run_layer.py").read_text()
    assert "def run_layer(" in rl
    assert "--input" in rl and "--output" in rl
    # No longer the Day 4 placeholder.
    assert "Day 5 work" not in rl

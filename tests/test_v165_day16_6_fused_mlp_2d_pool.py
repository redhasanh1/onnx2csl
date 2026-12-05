"""v1.65 Day 16-6: pool dispatch + orchestrator wiring for fused_mlp_2d.

Structural tests only — the actual pool _load/_run path is exercised
on simfab via experiments/mlp_block_2d_smoke/. These tests confirm:
  - _load_layer routes op==FusedMlp + kernel_kind=fused_mlp_2d to the
    2D loader
  - _run_layer handles kk=fused_mlp_2d
  - orchestrator chunks rows in groups of kernel_B for the 2D path
  - 1D path is unaffected (back-compat)
"""
from __future__ import annotations

from pathlib import Path

import onnx2csl.cnn_emitter as ce

REPO = Path(__file__).resolve().parent.parent


def _emitter_src() -> str:
    return (REPO / "onnx2csl" / "cnn_emitter.py").read_text()


# ---------- pool _load dispatch ----------

def test_load_layer_routes_fused_mlp_2d():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert 'if op == "FusedMlp":' in chunk
    # New: kernel_kind branch picks 2D loader.
    assert 'kernel_kind") == "fused_mlp_2d"' in chunk
    assert "_load_fused_mlp_2d_fp16(layer_dir)" in chunk
    # 1D loader still present as fallback
    assert "_load_fused_mlp_fp16(layer_dir)" in chunk


def test_run_layer_handles_fused_mlp_2d():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert 'kk == "fused_mlp_2d"' in chunk
    assert "_run_fused_mlp_2d_fp16(state" in chunk


# ---------- 2D pool funcs exist in the driver template ----------
# The pool functions live inside the _KERNEL_SESSION_DRIVER multi-line
# string (written out as kernel_session_driver.py at emit time and run
# by cs_python). Check the template body, not the module namespace.

def test_load_fused_mlp_2d_fp16_in_driver_template():
    src = ce._KERNEL_SESSION_DRIVER
    assert "def _load_fused_mlp_2d_fp16(" in src


def test_run_fused_mlp_2d_fp16_in_driver_template():
    src = ce._KERNEL_SESSION_DRIVER
    assert "def _run_fused_mlp_2d_fp16(" in src


def test_load_2d_shards_per_pe_tiles():
    """The 2D loader must produce per-PE tiles of W1 and W2 (each PE
    holds a slice along BOTH H and I axes), unlike the 1D loader which
    only shards along one axis."""
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_fused_mlp_2d_fp16"):]
    chunk = chunk[: chunk.index("def _run_fused_mlp_2d_fp16")]
    # 2D tile reshape pattern
    assert "(P_row, P_col, H_per_pe, I_per_pe)" in chunk
    assert "(P_row, P_col, I_per_pe, H_per_pe)" in chunk
    # memcpy_h2d uses width=P_col, height=P_row
    assert "P_col, P_row" in chunk


def test_run_2d_tiles_x_and_reassembles_y():
    """The 2D runner: tile x per row, read y from col=0 only."""
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_fused_mlp_2d_fp16"):]
    chunk = chunk[: chunk.index("def _run_fused_mlp_fp16")]
    # x tiling: row r holds x[:, r*H_per:(r+1)*H_per] replicated across cols
    assert "x_tile" in chunk
    assert "r*H_per_pe" in chunk or "r * H_per_pe" in chunk
    # y reassembly: col=0 only, concatenated across rows
    assert "y_tile[r, 0]" in chunk
    assert "concatenate" in chunk


# ---------- orchestrator dispatch ----------

def test_orchestrator_chunks_in_groups_of_kernel_B():
    """The orchestrator's FusedMlp branch detects kernel_kind=fused_mlp_2d
    and loops x_flat in chunks of meta.B per call (vs 1 row per call for
    the 1D path)."""
    src = _emitter_src()
    idx = src.index('elif op == "FusedMlp":')
    chunk = src[idx: idx + 6000]
    # 2D path detection
    assert 'kernel_kind") == "fused_mlp_2d"' in chunk
    assert 'kernel_B' in chunk
    # Chunked loop over rows in groups of kernel_B
    assert "range(0, rows, kernel_B)" in chunk
    # 1D path keeps kernel_B = 1 (back-compat)
    assert "kernel_B = int(meta.get(" in chunk


def test_orchestrator_keeps_1d_path():
    """The 1D loader/runner is still present and reachable when
    kernel_kind is not fused_mlp_2d."""
    src = _emitter_src()
    # Both pool functions co-exist.
    assert "def _load_fused_mlp_fp16(" in src
    assert "def _load_fused_mlp_2d_fp16(" in src
    assert "def _run_fused_mlp_fp16(" in src
    assert "def _run_fused_mlp_2d_fp16(" in src

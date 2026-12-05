"""v1.70 Day 5d: persistent driver pool integration for wafer-parallel
Gemm. These tests check the TEMPLATE-EMBEDDED dispatch surface (the
text of _KERNEL_SESSION_DRIVER) rather than actually running cs_python
(which requires apptainer + the SDK).
"""
from __future__ import annotations

from pathlib import Path

import onnx2csl.cnn_emitter as ce


def _driver_src() -> str:
    return ce._KERNEL_SESSION_DRIVER


def test_pool_has_load_gemm_batched_parallel_fp16():
    src = _driver_src()
    assert "def _load_gemm_batched_parallel_fp16(layer_dir: Path) -> dict:" in src


def test_pool_has_run_gemm_batched_parallel_fp16():
    src = _driver_src()
    assert "def _run_gemm_batched_parallel_fp16(state: dict" in src


def test_pool_load_uses_lowercase_xy_symbols():
    """v1.70 kernel exports x and y (lowercase), distinct from
    v1.61.5's X/Y. The loader must use the right names."""
    src = _driver_src()
    load_start = src.index("_load_gemm_batched_parallel_fp16")
    load_chunk = src[load_start: load_start + 4000]
    assert 'runner.get_id("x")' in load_chunk
    assert 'runner.get_id("y")' in load_chunk
    assert 'runner.get_id("W")' in load_chunk
    assert 'runner.get_id("b")' in load_chunk


def test_pool_load_replicates_W_and_b_across_B_rows():
    """The wafer-parallel layout has batch_size rows; each row is one
    slice and gets the SAME per-PE W and b. memcpy_h2d with height=B
    is how that replication happens."""
    src = _driver_src()
    chunk = src[src.index("_load_gemm_batched_parallel_fp16"):]
    chunk = chunk[: chunk.index("def _run_gemm_batched_parallel_fp16")]
    assert "broadcast_to" in chunk
    assert "batch_size, width, K, M_per_pe" in chunk  # W
    assert "batch_size, width, M_per_pe" in chunk     # b
    assert "width, batch_size," in chunk              # h2d height=batch_size


def test_pool_run_uses_rowbcast_with_B_distinct_rows():
    """v1.70's whole point: each fabric ROW gets a DIFFERENT row of X.
    memcpy_h2d_rowbcast with height=batch_size does that — distinct
    from v1.61.5 (height=1) where rowbcast sent ONE x row across all
    PEs in the single row."""
    src = _driver_src()
    chunk = src[src.index("_run_gemm_batched_parallel_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert "memcpy_h2d_rowbcast" in chunk
    # Look for the rowbcast call with width, B, K // 2 args.
    assert "memcpy_h2d_rowbcast(syms[\"x\"]" in chunk
    assert "width, B, K // 2" in chunk
    # Confirm reshape order: [B, width, M_per_pe] (Py-major ROW_MAJOR).
    assert "reshape(B, width, M_per_pe)" in chunk


def test_pool_run_chunks_N_into_ceil_N_over_B_launches():
    """If N > B, the runner must launch ceil(N/B) times. Otherwise
    a 64-input inference at B=16 silently drops 48 inputs."""
    src = _driver_src()
    chunk = src[src.index("_run_gemm_batched_parallel_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert "(N_total + B - 1) // B" in chunk
    assert "for c in range(n_chunks):" in chunk
    # Zero-pad short last chunk.
    assert "chunk_rows < B" in chunk
    assert "X_chunk[:chunk_rows]" in chunk
    assert "Y[c0:c1] = Y_chunk_full[:chunk_rows, :M_real]" in chunk


def test_pool_run_uses_nonblock_pipelining():
    """v1.61.5 Fix 1 nonblock pipelining stacks here too: every chunk
    except the last uses nonblock=True for h2d_rowbcast + launch +
    d2h. Otherwise multi-chunk inference serializes on every chunk."""
    src = _driver_src()
    chunk = src[src.index("_run_gemm_batched_parallel_fp16"):]
    chunk = chunk[: chunk.index("def _load_unary")]
    assert "is_last_chunk = (c == n_chunks - 1)" in chunk
    assert "nonblock=not is_last_chunk" in chunk
    assert 'runner.launch("main", nonblock=True)' in chunk


def test_pool_load_layer_dispatches_v170_before_v161():
    """In _load_layer, the v1.70 kernel_kind check MUST come before
    the v1.61.5 batch_n check. Otherwise a v1.70 emit dir with
    batch_n field absent would fall through to gemm_fp16 single-row
    -- silently wrong runtime path."""
    src = _driver_src()
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    v170_idx = chunk.index("gemm_batched_parallel")
    v161_idx = chunk.index('int(meta.get("batch_n", 1))')
    assert v170_idx < v161_idx, "v1.70 dispatch must come before v1.61.5 dispatch"


def test_pool_run_layer_dispatches_gemm_batched_parallel():
    """_run_layer's switch on state['kernel_kind'] must include the
    new value."""
    src = _driver_src()
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert 'if kk == "gemm_batched_parallel":' in chunk
    assert "_run_gemm_batched_parallel_fp16(state, x_path, y_path)" in chunk


def test_emit_meta_kernel_kind_matches_pool_dispatch():
    """Cross-check: the kernel_kind string that
    _emit_gemm_layer_batched_parallel writes to meta.json must
    EXACTLY match what _load_kernel + _run_layer look for. A typo
    here yields silent dispatch failures."""
    import tempfile
    import json
    import numpy as np
    from onnx2csl.cnn_emitter import _emit_gemm_layer_batched_parallel
    from onnx2csl.parser import GemmLayer

    with tempfile.TemporaryDirectory() as td:
        gemm = GemmLayer(name="t", in_dim=128, out_dim=64,
                         weight=np.zeros((64, 128), np.float32),
                         bias=np.zeros(64, np.float32))
        _emit_gemm_layer_batched_parallel(Path(td), gemm, batch_size=4)
        meta = json.loads((Path(td) / "meta.json").read_text())
    assert meta["kernel_kind"] == "gemm_batched_parallel"
    # The same string must appear in BOTH dispatch sites:
    src = _driver_src()
    assert src.count('"gemm_batched_parallel"') >= 2, (
        "kernel_kind must be referenced in both _load_kernel and _run_layer"
    )

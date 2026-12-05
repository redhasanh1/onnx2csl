"""v1.65 Day 18 #3 Phase 2-N: --gather-on-pe wiring through emit_cnn
for the multi-PE row-shard variant.

Companion to test_v165_day12_13_gather_wiring.py (which covers the
single-PE path). Here we exercise the budget-overflow fallback that
picks gather_multi_f16 + a sharded P_col fabric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx2csl.cnn_emitter as ce
from onnx2csl.cnn_emitter import (
    _emit_gather_multi_kernel, _gather_shape_fits,
    _pick_gather_grid, emit_cnn,
)
from onnx2csl.parser import GatherLayer, GemmLayer, ParsedModel

REPO = Path(__file__).resolve().parent.parent


# ---------- budget picker ----------

def test_pick_gather_grid_tiny_returns_smallest():
    # V=64 D=32 N=8: single-PE fits, but the picker should still return
    # the smallest P_col that satisfies the multi-PE budget (P=2).
    assert _pick_gather_grid(V=64, D=32, N=8) == 2


def test_pick_gather_grid_moderate_sharded():
    # V=2048 D=64 N=16: single-PE fails (~264 KB).
    # Multi-PE: fixed = 4*16 + 12*16*64 = 12352; remaining ~28 KB.
    # P=16 gives V_per=128, data=16384 ≤ remaining -> picks 16.
    assert _gather_shape_fits(V=2048, D=64, N=16) is False
    P = _pick_gather_grid(V=2048, D=64, N=16)
    assert P is not None
    assert P >= 4 and P <= 32
    assert 2048 % P == 0


def test_pick_gather_grid_distilbert_too_big_at_full_N():
    # DistilBERT (V=30522 D=768): even with full sharding the
    # per-PE y_partial_f32 (4*N*D) at N=16 is 49 KB > 40 KB budget.
    # Picker MUST return None — kernel as-written can't run this shape.
    # Day 18 #3 follow-up will chunk N inside the kernel.
    assert _pick_gather_grid(V=30522, D=768, N=16) is None


def test_pick_gather_grid_picks_divisible():
    # V chosen so only some P_col values divide it cleanly.
    # V=12 D=32 N=2; fixed = 8 + 12*2*32 = 776; remaining huge.
    # Smallest valid P that divides 12 is P=2 (V_per=6 -> data=384).
    assert _pick_gather_grid(V=12, D=32, N=2) == 2


# ---------- kernel emit (multi) ----------

def test_emit_gather_multi_kernel_creates_files(tmp_path):
    _emit_gather_multi_kernel(tmp_path, V=2048, D=64, N=16,
                                P_col=16, dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_gather_multi_meta(tmp_path):
    _emit_gather_multi_kernel(tmp_path, V=2048, D=64, N=16,
                                P_col=16, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "Gather"
    assert meta["mode"] == "data_const"
    assert meta["kernel_kind"] == "gather_multi"
    assert meta["V"] == 2048
    assert meta["D"] == 64
    assert meta["kernel_N"] == 16
    assert meta["P_col"] == 16
    assert meta["V_per_pe"] == 128
    assert meta["dtype"] == "fp16"


def test_emit_gather_multi_commands(tmp_path):
    _emit_gather_multi_kernel(tmp_path, V=2048, D=64, N=16,
                                P_col=16, dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    assert "V:2048" in cmd
    assert "D:64" in cmd
    assert "N:16" in cmd
    assert "V_per_pe:128" in cmd
    assert "P_col:16" in cmd
    # 1 x P_col strip with the standard +7 fabric-offsets padding.
    assert "--fabric-dims=23,3" in cmd


def test_emit_gather_multi_rejects_fp32(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="fp16-only"):
        _emit_gather_multi_kernel(tmp_path, V=2048, D=64, N=16,
                                    P_col=16, dtype="fp32")


def test_emit_gather_multi_rejects_indivisible(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="must be divisible"):
        _emit_gather_multi_kernel(tmp_path, V=2049, D=64, N=16,
                                    P_col=16, dtype="fp16")


# ---------- emit_cnn dispatch ----------

def _model_with_gather(V: int, D: int) -> ParsedModel:
    table = np.random.default_rng(0).standard_normal((V, D)).astype(np.float32)
    return ParsedModel(
        layers=[
            GemmLayer(name="gemm0", inputs=["x"], output="g",
                      weight=np.eye(D, dtype=np.float32),
                      bias=np.zeros(D, dtype=np.float32),
                      in_dim=D, out_dim=D),
            GatherLayer(name="emb", inputs=["idx"], output="y",
                        weight=table, indices=None, axis=0),
        ],
        input_dim=D, output_dim=D,
    )


def test_emit_cnn_routes_overflow_to_multi(tmp_path):
    # V=2048 D=64: single-PE budget overflows; multi-PE picks P_col=16.
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=2048, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(2048, 64, 16))
    g_dir = build / "gather_0"
    assert g_dir.exists()
    meta = json.loads((g_dir / "meta.json").read_text())
    assert meta["kernel_kind"] == "gather_multi"
    assert meta["P_col"] >= 4
    assert meta["V_per_pe"] * meta["P_col"] >= meta["V"]


def test_emit_cnn_multi_manifest_step(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=2048, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(2048, 64, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe") is True
    assert gstep.get("kernel_kind") == "gather_multi"
    assert gstep.get("V") == 2048
    assert gstep.get("D") == 64
    assert gstep.get("kernel_N") == 16
    assert gstep.get("P_col", 0) >= 4
    assert gstep.get("V_per_pe", 0) > 0
    assert gstep.get("dtype") == "fp16"


def test_emit_cnn_single_pe_path_still_works(tmp_path):
    """Sanity: when single-PE fits we still pick gather_single, not multi.
    Guards against a regression where the dispatch always falls through
    to multi-PE."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=128, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(128, 64, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe") is True
    # Single-PE path doesn't carry P_col / V_per_pe in the manifest.
    assert "P_col" not in gstep
    assert "V_per_pe" not in gstep
    assert gstep.get("kernel_kind") == "gather_single"


def test_emit_cnn_distilbert_routes_to_phase5_host_tiled(tmp_path):
    """DistilBERT-scale (V=30522 D=768 N=16) now routes through Phase 5
    (host-tiled). Pre-Phase-5 this test asserted host-only fallback —
    Phase 5 collapses on-PE y from N*D to N_HOST_TILE*D, unlocking
    the shape. V=30522 needs zero-padding to V_per_pe*P_col rows; the
    picker uses ceil-divide for V_per_pe."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=30522, D=768), build, input_shape=(1, 768),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(30522, 768, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe") is True
    assert gstep.get("kernel_kind") == "gather_multi_host_tiled"
    assert gstep.get("N_HOST") == 16
    assert gstep.get("N_HOST_TILE", 0) >= 1
    assert 16 % gstep["N_HOST_TILE"] == 0
    assert gstep.get("P_col", 0) >= 2
    # Padded V_per_pe * P_col >= 30522.
    assert gstep["V_per_pe"] * gstep["P_col"] >= 30522


# ---------- pool dispatch ----------

def test_pool_load_layer_dispatches_gather_multi():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert '"gather_multi"' in chunk
    assert "_load_gather_multi_fp16(layer_dir)" in chunk


def test_pool_run_layer_dispatches_gather_multi():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert '"gather_multi_fp16"' in chunk
    assert "_run_gather_multi_fp16" in chunk


def test_pool_load_gather_multi_signature():
    src = ce._KERNEL_SESSION_DRIVER
    assert "def _load_gather_multi_fp16(" in src
    assert "def _run_gather_multi_fp16(" in src
    # Loader must stage data sharded along vocab axis (P_col PEs).
    load_idx = src.index("def _load_gather_multi_fp16")
    load_end = src.index("def _run_gather_multi_fp16")
    loader = src[load_idx:load_end]
    assert "P_col" in loader
    assert "V_per_pe" in loader
    # data shards reshape (P_col, V_per_pe, D)
    assert "reshape(P_col, V_per_pe, D)" in loader


def test_pool_run_gather_multi_broadcasts_indices():
    src = ce._KERNEL_SESSION_DRIVER
    run_idx = src.index("def _run_gather_multi_fp16")
    run_end = src.index("def _load_ln_add_fp16")
    runner = src[run_idx:run_end]
    # Indices buffer broadcast across P_col PEs via memcpy_h2d_rowbcast
    # (matches experiments/gather_multi_f16_smoke/run_smoke.py).
    assert "memcpy_h2d_rowbcast" in runner
    assert 'syms["indices"]' in runner
    # Only root PE returns the assembled output.
    assert 'memcpy_d2h(y_u32, syms["y"], 0, 0, 1, 1' in runner


# ---------- auto-pick ----------

def test_auto_pick_routes_overflow_to_multi():
    """_auto_pick should choose multi-PE when single-PE doesn't fit but
    the multi-PE picker returns a viable P_col."""
    from onnx2csl.cnn_emitter import _auto_pick
    model = _model_with_gather(V=2048, D=64)
    picks = _auto_pick(model, seq_len=16)
    assert picks.get("gather_on_pe") is True
    assert picks.get("gather_shape") == (2048, 64, 16)
    notes = " ".join(picks["_auto_picked"])
    assert "multi-PE" in notes

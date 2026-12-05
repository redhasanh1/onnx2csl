"""v1.65 Day 18 #3 Phase 3: gather_multi_chunked_f16 wiring through
emit_cnn + auto-pick + persistent driver pool.

Companion to test_v165_day12_13_gather_wiring.py (single-PE) and
test_v165_day18_gather_multi_wiring.py (Phase 2 multi-PE). Here we
exercise shapes where the Phase 2 picker returns None but the
N-chunked picker finds a viable (P_col, N_TILE).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx2csl.cnn_emitter as ce
from onnx2csl.cnn_emitter import (
    _emit_gather_multi_chunked_kernel, _gather_shape_fits,
    _pick_gather_grid, _pick_gather_grid_chunked, emit_cnn,
)
from onnx2csl.parser import GatherLayer, GemmLayer, ParsedModel

REPO = Path(__file__).resolve().parent.parent


# ---------- picker ----------

def test_chunked_picker_unlocks_phase2_failure():
    # Shape where Phase 2 fails because partial_f32 at full N is the
    # bottleneck. Pick the smallest oversized example we can compute:
    # V=4096 D=128 N=32 -> Phase 2 fixed = 4*32 + 12*32*128 = 49280 > 40 KB.
    # Phase 3 with N_TILE in {32, 16, 8, 4, 2, 1} should find one that fits.
    assert _gather_shape_fits(V=4096, D=128, N=32) is False
    assert _pick_gather_grid(V=4096, D=128, N=32) is None
    pick = _pick_gather_grid_chunked(V=4096, D=128, N=32)
    assert pick is not None, "chunked picker must find (P_col, N_TILE) here"
    P, N_TILE = pick
    assert 4096 % P == 0
    assert 32 % N_TILE == 0
    # Total bytes (fixed Phase 3 layout) + data shard should fit budget.
    fixed = 4 * 32 + 2 * 32 * 128 + 2 * N_TILE * 128 + 8 * N_TILE * 128
    data_bytes = (4096 // P) * 128 * 2
    assert fixed + data_bytes <= 40 * 1024


def test_chunked_picker_prefers_largest_N_TILE_at_chosen_P():
    # At the chosen P_col the picker should prefer the largest N_TILE
    # that fits (fewer reduce passes -> better cycle count).
    pick = _pick_gather_grid_chunked(V=4096, D=128, N=32)
    assert pick is not None
    P, N_TILE = pick
    # Bump N_TILE one step up and confirm it doesn't fit at the same P.
    candidates = [1, 2, 4, 8, 16, 32]
    larger = [c for c in candidates if c > N_TILE and 32 % c == 0]
    for c in larger:
        fixed = 4 * 32 + 2 * 32 * 128 + 2 * c * 128 + 8 * c * 128
        data_bytes = (4096 // P) * 128 * 2
        assert fixed + data_bytes > 40 * 1024, (
            f"picker should have chosen N_TILE={c}, not {N_TILE}"
        )


def test_chunked_picker_returns_none_when_y_output_too_big():
    # When y[N,D] alone overflows the budget the chunked kernel still
    # can't fit because non-root PEs also hold y[N*D]. DistilBERT
    # V=30522 D=768 N=16: y = 2*16*768 = 24 KB. Plus a single-row tile
    # partial+reduced is 10*1*768 = 7680 bytes. Plus indices = 64. Plus
    # data shard with smallest P=2048 -> V_per=15, data=15*768*2=23040.
    # Total = 24576 + 7680 + 64 + 23040 = 55360. Above 40 KB. Won't fit.
    assert _pick_gather_grid_chunked(V=30522, D=768, N=16) is None


def test_chunked_picker_skipped_when_phase2_fits():
    # Phase 2 fits at V=2048 D=64 N=16; chunked picker should still
    # return a (P, N_TILE) that fits, but the manifest dispatch ladder
    # uses chunked only when Phase 2 returns None. Sanity: both return
    # viable picks.
    p2 = _pick_gather_grid(V=2048, D=64, N=16)
    p3 = _pick_gather_grid_chunked(V=2048, D=64, N=16)
    assert p2 is not None
    assert p3 is not None


def test_chunked_picker_n_must_divide_n_tile():
    # N=7 has no power-of-two divisor other than 1; the picker must
    # only return N_TILE values that evenly divide N.
    pick = _pick_gather_grid_chunked(V=64, D=32, N=7)
    if pick is not None:
        P, N_TILE = pick
        assert 7 % N_TILE == 0


# ---------- kernel emit (chunked) ----------

def test_emit_chunked_kernel_creates_files(tmp_path):
    _emit_gather_multi_chunked_kernel(tmp_path, V=4096, D=128, N=32,
                                          N_TILE=4, P_col=16, dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_chunked_meta(tmp_path):
    _emit_gather_multi_chunked_kernel(tmp_path, V=4096, D=128, N=32,
                                          N_TILE=4, P_col=16, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "Gather"
    assert meta["mode"] == "data_const"
    assert meta["kernel_kind"] == "gather_multi_chunked"
    assert meta["V"] == 4096
    assert meta["D"] == 128
    assert meta["kernel_N"] == 32
    assert meta["N_TILE"] == 4
    assert meta["P_col"] == 16
    assert meta["V_per_pe"] == 256
    assert meta["dtype"] == "fp16"


def test_emit_chunked_commands(tmp_path):
    _emit_gather_multi_chunked_kernel(tmp_path, V=4096, D=128, N=32,
                                          N_TILE=4, P_col=16, dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    assert "V:4096" in cmd
    assert "D:128" in cmd
    assert "N:32" in cmd
    assert "N_TILE:4" in cmd
    assert "V_per_pe:256" in cmd
    assert "P_col:16" in cmd
    assert "--fabric-dims=23,3" in cmd


def test_emit_chunked_rejects_fp32(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="fp16-only"):
        _emit_gather_multi_chunked_kernel(tmp_path, V=4096, D=128, N=32,
                                              N_TILE=4, P_col=16, dtype="fp32")


def test_emit_chunked_rejects_indivisible_N_TILE(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="must divide N"):
        _emit_gather_multi_chunked_kernel(tmp_path, V=4096, D=128, N=32,
                                              N_TILE=5, P_col=16, dtype="fp16")


# ---------- emit_cnn dispatch ladder ----------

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


def test_emit_cnn_routes_to_chunked_when_phase2_fails(tmp_path):
    # V=4096 D=128 N=32: Phase 2 picker returns None; Phase 3 picker
    # finds (P, N_TILE). emit_cnn must pick the chunked variant.
    assert _pick_gather_grid(V=4096, D=128, N=32) is None
    assert _pick_gather_grid_chunked(V=4096, D=128, N=32) is not None
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=4096, D=128), build, input_shape=(1, 128),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(4096, 128, 32))
    g_dir = build / "gather_0"
    meta = json.loads((g_dir / "meta.json").read_text())
    assert meta["kernel_kind"] == "gather_multi_chunked"
    assert meta["N_TILE"] in (1, 2, 4, 8, 16, 32)
    assert 32 % meta["N_TILE"] == 0


def test_emit_cnn_chunked_manifest_fields(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=4096, D=128), build, input_shape=(1, 128),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(4096, 128, 32))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe") is True
    assert gstep.get("kernel_kind") == "gather_multi_chunked"
    assert gstep.get("V") == 4096
    assert gstep.get("D") == 128
    assert gstep.get("kernel_N") == 32
    assert gstep.get("N_TILE", 0) >= 1
    assert 32 % gstep["N_TILE"] == 0
    assert gstep.get("P_col", 0) >= 2
    assert gstep.get("V_per_pe", 0) > 0
    assert gstep.get("dtype") == "fp16"


def test_emit_cnn_dispatch_ladder_prefers_phase2(tmp_path):
    """When Phase 2 fits, emit_cnn must NOT escalate to chunked even
    though the chunked picker would also accept the shape."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=2048, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(2048, 64, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("kernel_kind") == "gather_multi"  # Phase 2 picked.
    assert "N_TILE" not in gstep                       # Chunked field absent.


def test_emit_cnn_dispatch_ladder_prefers_single_pe(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=128, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(128, 64, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("kernel_kind") == "gather_single"


# ---------- pool dispatch ----------

def test_pool_load_layer_dispatches_chunked():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert '"gather_multi_chunked"' in chunk
    assert "_load_gather_multi_chunked_fp16(layer_dir)" in chunk


def test_pool_run_layer_dispatches_chunked():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert '"gather_multi_chunked_fp16"' in chunk
    assert "_run_gather_multi_chunked_fp16" in chunk


def test_pool_load_chunked_surfaces_N_TILE():
    src = ce._KERNEL_SESSION_DRIVER
    load_idx = src.index("def _load_gather_multi_chunked_fp16")
    load_end = src.index("def _run_gather_multi_chunked_fp16")
    loader = src[load_idx:load_end]
    assert 'meta["N_TILE"]' in loader
    assert '"N_TILE": N_TILE' in loader


def test_pool_run_chunked_keeps_phase2_protocol():
    """Phase 3 runner must use the same indices broadcast + single-root
    y readback contract as Phase 2 — only difference is internal."""
    src = ce._KERNEL_SESSION_DRIVER
    run_idx = src.index("def _run_gather_multi_chunked_fp16")
    run_end = src.index("def _load_ln_add_fp16")
    runner = src[run_idx:run_end]
    assert "memcpy_h2d_rowbcast" in runner
    assert 'syms["indices"]' in runner
    assert 'memcpy_d2h(y_u32, syms["y"], 0, 0, 1, 1' in runner


# ---------- auto-pick ----------

def test_auto_pick_routes_chunked():
    """_auto_pick should escalate to chunked when neither single nor
    Phase 2 multi fits."""
    from onnx2csl.cnn_emitter import _auto_pick
    model = _model_with_gather(V=4096, D=128)
    picks = _auto_pick(model, seq_len=32)
    assert picks.get("gather_on_pe") is True
    notes = " ".join(picks["_auto_picked"])
    assert "chunked" in notes
    assert "N_TILE=" in notes


def test_auto_pick_phase3_alone_skips_distilbert():
    """Phase 3 picker (chunked-N, keeps full y on-PE) returns None for
    DistilBERT-scale (V=30522 D=768 N=16): y[N*D] = 24 KB on every PE
    already overflows alongside the data shard. The auto-pick ladder
    escalates to Phase 5 (host-tiled, y collapses to N_HOST_TILE*D) —
    see test_auto_pick_routes_host_tiled_distilbert. This test stays
    scoped to the Phase 3 picker in isolation."""
    assert _pick_gather_grid_chunked(V=30522, D=768, N=16) is None

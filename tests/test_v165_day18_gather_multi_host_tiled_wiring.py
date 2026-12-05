"""v1.65 Day 18 #3 Phase 5: gather_multi_host_tiled wiring through
emit_cnn + auto-pick + persistent driver pool.

Phase 5 reuses the Phase 2 kernel (gather_multi_f16.csl) compiled
with N := N_HOST_TILE; the host loops N_HOST/N_HOST_TILE times per
call. Drops per-PE y from N*D to N_HOST_TILE*D, unlocking
DistilBERT-scale gathers that Phase 3 still rejected.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx2csl.cnn_emitter as ce
from onnx2csl.cnn_emitter import (
    _emit_gather_multi_host_tiled_kernel, _gather_shape_fits,
    _pick_gather_grid, _pick_gather_grid_chunked,
    _pick_gather_grid_host_tiled, emit_cnn,
)
from onnx2csl.parser import GatherLayer, GemmLayer, ParsedModel


# ---------- picker ----------

def test_host_tiled_picker_unlocks_distilbert():
    """V=30522 D=768 N=16 fits NONE of single/multi/chunked because
    the on-PE y[N*D] = 24 KB plus the data shard exceeds budget. The
    host-tiled picker drops y to N_HOST_TILE*D and unlocks it."""
    assert _gather_shape_fits(V=30522, D=768, N=16) is False
    assert _pick_gather_grid(V=30522, D=768, N=16) is None
    assert _pick_gather_grid_chunked(V=30522, D=768, N=16) is None
    pick = _pick_gather_grid_host_tiled(V=30522, D=768, N=16)
    assert pick is not None
    P, N_HOST_TILE = pick
    assert 16 % N_HOST_TILE == 0


def test_host_tiled_picker_handles_non_divisible_V():
    """DistilBERT V=30522 is divisible only by 2 among power-of-2
    P_col candidates. The picker uses ceil-divide so the loader
    zero-pads up to V_per_pe * P_col rows."""
    pick = _pick_gather_grid_host_tiled(V=30522, D=768, N=16)
    assert pick is not None
    P, _ = pick
    V_per = -(-30522 // P)
    assert V_per * P >= 30522


def test_host_tiled_picker_prefers_largest_N_HOST_TILE_at_chosen_P():
    """At the chosen P_col, picker should pick the LARGEST viable
    N_HOST_TILE to minimize the number of host launches per call."""
    pick = _pick_gather_grid_host_tiled(V=30522, D=768, N=16)
    assert pick is not None
    P, N_HOST_TILE = pick
    V_per = -(-30522 // P)
    data_bytes = V_per * 768 * 2
    candidates = [1, 2, 4, 8, 16]
    larger = [c for c in candidates if c > N_HOST_TILE and 16 % c == 0]
    for c in larger:
        fixed = 4 * c + 4 * c * 768 + 8 * c * 768
        assert fixed + data_bytes > 40 * 1024, (
            f"picker should have chosen N_HOST_TILE={c}, not {N_HOST_TILE}"
        )


def test_host_tiled_picker_returns_none_for_huge_D():
    """Genuinely impossible shape: even N_HOST_TILE=1 with smallest
    V_per won't fit if D is large enough to overflow with just the
    per-tile partial scratch."""
    # Smallest data shard at this V: pick P > V, V_per=1, data = 1*D*2.
    # At D=20000 (absurd): per-tile fixed at N_HOST_TILE=1 is
    # 4 + 4*20000 + 8*20000 = 240004 bytes. Well over 40 KB.
    assert _pick_gather_grid_host_tiled(V=64, D=20000, N=1) is None


# ---------- kernel emit ----------

def test_emit_host_tiled_creates_files(tmp_path):
    _emit_gather_multi_host_tiled_kernel(tmp_path, V=30522, D=768, N=16,
                                              N_HOST_TILE=1, P_col=2048,
                                              dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_host_tiled_meta(tmp_path):
    _emit_gather_multi_host_tiled_kernel(tmp_path, V=30522, D=768, N=16,
                                              N_HOST_TILE=1, P_col=2048,
                                              dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "Gather"
    assert meta["mode"] == "data_const"
    assert meta["kernel_kind"] == "gather_multi_host_tiled"
    assert meta["V"] == 30522
    assert meta["D"] == 768
    # kernel_N is the PER-LAUNCH N (= N_HOST_TILE); N_HOST is the
    # caller-facing N.
    assert meta["kernel_N"] == 1
    assert meta["N_HOST"] == 16
    assert meta["N_HOST_TILE"] == 1
    assert meta["P_col"] == 2048
    # Ceil-divide for padded V.
    assert meta["V_per_pe"] == 15
    assert meta["V_per_pe"] * meta["P_col"] >= meta["V"]
    assert meta["dtype"] == "fp16"


def test_emit_host_tiled_commands(tmp_path):
    _emit_gather_multi_host_tiled_kernel(tmp_path, V=30522, D=768, N=16,
                                              N_HOST_TILE=1, P_col=2048,
                                              dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    # cslc N param is the PER-LAUNCH N (= N_HOST_TILE).
    assert "N:1" in cmd
    assert "V:30522" in cmd
    assert "D:768" in cmd
    assert "V_per_pe:15" in cmd
    assert "P_col:2048" in cmd
    # Fabric width includes the +7 standard offset.
    assert "--fabric-dims=2055,3" in cmd


def test_emit_host_tiled_reuses_phase2_kernel_files(tmp_path):
    """Phase 5 should reuse the Phase 2 kernel files unchanged — the
    only difference is the cslc N param."""
    _emit_gather_multi_host_tiled_kernel(tmp_path, V=30522, D=768, N=16,
                                              N_HOST_TILE=1, P_col=2048,
                                              dtype="fp16")
    kernels_dir = (Path(__file__).resolve().parent.parent / "onnx2csl"
                    / "kernels")
    layout_src = (kernels_dir / "gather_multi_f16_layout.csl").read_bytes()
    pe_src     = (kernels_dir / "gather_multi_f16.csl").read_bytes()
    assert (tmp_path / "layout.csl").read_bytes() == layout_src
    assert (tmp_path / "pe_program.csl").read_bytes() == pe_src


def test_emit_host_tiled_rejects_fp32(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="fp16-only"):
        _emit_gather_multi_host_tiled_kernel(tmp_path, V=30522, D=768, N=16,
                                                  N_HOST_TILE=1, P_col=2048,
                                                  dtype="fp32")


def test_emit_host_tiled_rejects_indivisible_N_HOST_TILE(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="must divide N"):
        _emit_gather_multi_host_tiled_kernel(tmp_path, V=30522, D=768, N=16,
                                                  N_HOST_TILE=3, P_col=2048,
                                                  dtype="fp16")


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


def test_emit_cnn_distilbert_routes_to_host_tiled(tmp_path):
    """End-to-end: emit_cnn with DistilBERT-shaped gather + --gather-on-pe
    must produce a manifest step routed through Phase 5."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=30522, D=768), build, input_shape=(1, 768),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(30522, 768, 16))
    g_dir = build / "gather_0"
    meta = json.loads((g_dir / "meta.json").read_text())
    assert meta["kernel_kind"] == "gather_multi_host_tiled"
    assert meta["N_HOST"] == 16
    assert meta["V_per_pe"] * meta["P_col"] >= 30522


def test_emit_cnn_host_tiled_manifest_fields(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=30522, D=768), build, input_shape=(1, 768),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(30522, 768, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe") is True
    assert gstep.get("kernel_kind") == "gather_multi_host_tiled"
    assert gstep.get("V") == 30522
    assert gstep.get("D") == 768
    assert gstep.get("kernel_N") == gstep["N_HOST_TILE"]
    assert gstep.get("N_HOST") == 16
    assert gstep.get("N_HOST_TILE", 0) >= 1
    assert 16 % gstep["N_HOST_TILE"] == 0
    assert gstep.get("P_col", 0) >= 2
    # Ceil-divide V_per_pe so padded V fits.
    assert gstep["V_per_pe"] * gstep["P_col"] >= 30522
    assert gstep.get("dtype") == "fp16"


def test_dispatch_ladder_prefers_phase2_over_phase5(tmp_path):
    """When Phase 2 fits, emit_cnn must NOT escalate to Phase 5 even
    though the host-tiled picker would also accept the shape."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=2048, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(2048, 64, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("kernel_kind") == "gather_multi"  # Phase 2 picked.
    assert "N_HOST" not in gstep
    assert "N_HOST_TILE" not in gstep


def test_dispatch_ladder_prefers_phase3_over_phase5(tmp_path):
    """When Phase 3 (chunked) fits, emit_cnn must NOT escalate to
    Phase 5."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=4096, D=128), build, input_shape=(1, 128),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(4096, 128, 32))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("kernel_kind") == "gather_multi_chunked"
    assert "N_HOST" not in gstep


# ---------- pool dispatch ----------

def test_pool_load_layer_dispatches_host_tiled():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert '"gather_multi_host_tiled"' in chunk
    assert "_load_gather_multi_host_tiled_fp16(layer_dir)" in chunk


def test_pool_run_layer_dispatches_host_tiled():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert '"gather_multi_host_tiled_fp16"' in chunk
    assert "_run_gather_multi_host_tiled_fp16" in chunk


def test_pool_load_host_tiled_surfaces_N_HOST_fields():
    src = ce._KERNEL_SESSION_DRIVER
    load_idx = src.index("def _load_gather_multi_host_tiled_fp16")
    load_end = src.index("def _run_gather_multi_host_tiled_fp16")
    loader = src[load_idx:load_end]
    assert 'meta["N_HOST"]' in loader
    assert 'meta["N_HOST_TILE"]' in loader
    # Loader pads embedding table to V_per_pe * P_col rows.
    assert "V_per_pe * P_col > V" in loader


def test_pool_run_host_tiled_loops_per_call():
    """Phase 5 runner must execute n_tiles = N_HOST // N_HOST_TILE
    launches per call, slicing indices in and concatenating y tiles."""
    src = ce._KERNEL_SESSION_DRIVER
    run_idx = src.index("def _run_gather_multi_host_tiled_fp16")
    run_end = src.index("def _load_ln_add_fp16")
    runner = src[run_idx:run_end]
    assert "n_tiles = N_HOST // N_HOST_TILE" in runner
    assert "for ti in range(n_tiles):" in runner
    assert "indices[ti * N_HOST_TILE:(ti + 1) * N_HOST_TILE]" in runner
    assert "memcpy_h2d_rowbcast" in runner
    # Per-tile y readback from root PE 0.
    assert 'memcpy_d2h(y_u32, syms["y"], 0, 0, 1, 1' in runner
    # Wall cycles aggregate per-tile costs (sum, not max).
    assert "per_tile_max.sum()" in runner


# ---------- auto-pick ----------

def test_auto_pick_routes_host_tiled_distilbert():
    """_auto_pick should escalate to Phase 5 when single/multi/chunked
    all fail."""
    from onnx2csl.cnn_emitter import _auto_pick
    model = _model_with_gather(V=30522, D=768)
    picks = _auto_pick(model, seq_len=16)
    assert picks.get("gather_on_pe") is True
    notes = " ".join(picks["_auto_picked"])
    assert "host-tiled" in notes
    assert "N_HOST_TILE=" in notes
    assert "host launches" in notes


def test_auto_pick_phase5_skipped_at_huge_D():
    """When even Phase 5 can't fit (extreme D), gather is skipped
    entirely with the new ladder message."""
    from onnx2csl.cnn_emitter import _auto_pick
    # D=20000 forces Phase 5 fixed (4 + 4*D + 8*D ≈ 240KB) over budget
    # even at N_HOST_TILE=1.
    model = _model_with_gather(V=64, D=20000)
    picks = _auto_pick(model, seq_len=2)
    assert picks.get("gather_on_pe", False) is False
    notes = " ".join(picks["_auto_picked"])
    assert "single/multi/chunked/host-tiled" in notes

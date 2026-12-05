"""v1.65 Day 12-13: --gather-on-pe wiring through emit_cnn.

Mirrors v1.65 Day 10 GELU + Day 11 LN+Add wiring tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx2csl.cnn_emitter as ce
from onnx2csl.cnn_emitter import (
    _emit_gather_kernel, _gather_shape_fits, emit_cnn,
)
from onnx2csl.parser import GatherLayer, GemmLayer, ParsedModel

REPO = Path(__file__).resolve().parent.parent


# ---------- budget guard ----------

def test_gather_shape_fits_small_yes():
    assert _gather_shape_fits(V=128, D=64, N=16) is True


def test_gather_shape_fits_medium_yes():
    assert _gather_shape_fits(V=256, D=64, N=32) is True


def test_gather_shape_fits_distilbert_no():
    # vocab=30522, d=768 — way over single-PE budget.
    assert _gather_shape_fits(V=30522, D=768, N=128) is False


def test_gather_shape_fits_boundary():
    # 40 KB / 2 = 20480 f16 elements total.
    # V*D = 128*64 = 8192; N*D = 16*64 = 1024; N*4 = 64. Sum = 18560 bytes. OK.
    assert _gather_shape_fits(V=128, D=64, N=16) is True
    # V*D = 1024*64 = 65536 f16 = 131072 bytes >> 40 KB.
    assert _gather_shape_fits(V=1024, D=64, N=16) is False


# ---------- kernel emit ----------

def test_emit_gather_kernel_creates_files(tmp_path):
    _emit_gather_kernel(tmp_path, V=128, D=64, N=16, dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_gather_meta(tmp_path):
    _emit_gather_kernel(tmp_path, V=128, D=64, N=16, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "Gather"
    assert meta["mode"] == "data_const"
    assert meta["V"] == 128
    assert meta["D"] == 64
    assert meta["kernel_N"] == 16
    assert meta["dtype"] == "fp16"


def test_emit_gather_commands(tmp_path):
    _emit_gather_kernel(tmp_path, V=128, D=64, N=16, dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    assert "V:128" in cmd
    assert "D:64" in cmd
    assert "N:16" in cmd
    assert "--fabric-dims=8,3" in cmd


def test_emit_gather_rejects_fp32(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="fp16-only"):
        _emit_gather_kernel(tmp_path, V=128, D=64, N=16, dtype="fp32")


def test_emit_gather_rejects_oversized(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="doesn't fit single PE"):
        _emit_gather_kernel(tmp_path, V=30522, D=768, N=128, dtype="fp16")


def test_emit_gather_rejects_odd_VD(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="V\\*D even"):
        _emit_gather_kernel(tmp_path, V=127, D=65, N=16, dtype="fp16")


# ---------- emit_cnn plumbing ----------

def _model_with_gather(V: int = 128, D: int = 64) -> ParsedModel:
    """Tiny model: Gemm (forces parser acceptance) + Gather (embedding lookup).
    In this contrived IR the Gather is downstream of Gemm; the orchestrator
    will route through on-PE when --gather-on-pe is set."""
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


def test_emit_cnn_gather_on_pe_creates_kernel_dir(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=128, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(128, 64, 16))
    g_dir = build / "gather_0"
    assert g_dir.exists()
    assert (g_dir / "weights.npz").exists()
    meta = json.loads((g_dir / "meta.json").read_text())
    assert meta["op"] == "Gather"
    assert meta["V"] == 128
    assert meta["D"] == 64
    assert meta["kernel_N"] == 16


def test_emit_cnn_gather_manifest_on_pe(tmp_path):
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=128, D=64), build, input_shape=(1, 64),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(128, 64, 16))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe") is True
    assert gstep.get("mode") == "data_const"
    assert gstep.get("V") == 128
    assert gstep.get("D") == 64
    assert gstep.get("kernel_N") == 16
    assert gstep.get("dtype") == "fp16"


def test_emit_cnn_gather_default_off(tmp_path):
    """No --gather-on-pe flag → manifest step has no on_pe field; host
    fallback handles it."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=128, D=64), build, input_shape=(1, 64),
             dtype="fp16")
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    assert gstep.get("on_pe", False) is False


def test_emit_cnn_gather_oversized_escalates_through_ladder(tmp_path):
    """--gather-on-pe with a vocab that exceeds single-PE budget escalates
    through the multi-PE dispatch ladder (Day 18 #3 Phases 2-5). For
    DistilBERT-scale V=30522 D=768 the ladder lands on Phase 5
    (gather_multi_host_tiled) — none of the on-PE-full-y variants fit
    but host-tiled does."""
    build = tmp_path / "build"
    emit_cnn(_model_with_gather(V=30522, D=768), build, input_shape=(1, 768),
             dtype="fp16",
             gather_on_pe=True, gather_shape=(30522, 768, 128))
    manifest = json.loads((build / "manifest.json").read_text())
    gstep = next(s for s in manifest["steps"] if s.get("op") == "Gather")
    # Day 18 #3 Phase 5: DistilBERT-scale lands on host-tiled.
    assert gstep.get("on_pe") is True
    assert gstep.get("kernel_kind") == "gather_multi_host_tiled"


# ---------- pool dispatch ----------

def test_pool_load_layer_dispatches_gather():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert 'if op == "Gather":' in chunk
    assert "_load_gather_fp16(layer_dir)" in chunk


def test_pool_run_layer_handles_gather_fp16():
    src = ce._KERNEL_SESSION_DRIVER
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert '"gather_fp16"' in chunk
    assert "_run_gather_fp16" in chunk


# ---------- orchestrator dispatch ----------

def test_orchestrator_handles_on_pe_gather():
    src = (REPO / "onnx2csl" / "cnn_emitter.py").read_text()
    idx = src.index('elif op == "Gather":')
    chunk = src[idx: idx + 4000]
    assert "on_pe_gather" in chunk
    assert "call_kernel_session" in chunk
    # Bounds check protects against out-of-range indices.
    assert "out of [0" in chunk or "out of range" in chunk
    # Host fallback path stays present.
    assert "np.take(" in chunk


# ---------- CLI ----------

def _cli_src() -> str:
    return (REPO / "onnx2csl" / "__main__.py").read_text()


def test_cli_has_gather_flags():
    src = _cli_src()
    assert '"--gather-on-pe"' in src
    assert '"--gather-shape"' in src


def test_cli_validates_gather_flags():
    src = _cli_src()
    assert "--gather-on-pe requires --dtype fp16" in src
    assert "--gather-on-pe requires --gather-shape" in src


def test_cli_plumbs_gather_to_emit_cnn():
    src = _cli_src()
    assert "gather_on_pe=args.gather_on_pe" in src
    assert "gather_shape=gather_shape" in src

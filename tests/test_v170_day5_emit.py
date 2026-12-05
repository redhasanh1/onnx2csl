"""v1.70 Day 5: emit_cnn --batch-parallel emit path tests.

Verifies _pick_width_batched_parallel_fp16 + _emit_gemm_layer_batched_parallel
produce a build dir with the correct layout, kernel, weights, meta, and
commands.sh. Does NOT compile or run on simfab — those tests live in
the experiments/ harnesses (Day 5b adds the run-level sweep).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from onnx2csl.cnn_emitter import (
    _PER_PE_BUDGET_BYTES,
    _emit_gemm_layer_batched_parallel,
    _pick_width_batched_parallel_fp16,
)
from onnx2csl.parser import GemmLayer

REPO = Path(__file__).resolve().parent.parent


def _make_gemm(name: str, M: int, K: int, seed: int = 0) -> GemmLayer:
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
    b = (rng.standard_normal(M)     * 0.05).astype(np.float32)
    return GemmLayer(name=name, in_dim=K, out_dim=M, weight=W, bias=b)


# -------------------- width picker tests --------------------

def test_pick_width_batched_parallel_day3_shape_fits_smallest_width():
    """The Day 3 shape (M=64, K=128) fits at width=1 (~16.5 KB per PE):
    each slice is a single PE owning all 64 output rows. Picker returns
    the smallest fabric (width=1) since per-PE storage stays under
    budget. Day 3's sweep explicitly USED width=2 to exercise multi-PE
    behavior — the picker doesn't reproduce that test condition; it
    picks for emit efficiency."""
    width, mp = _pick_width_batched_parallel_fp16(out_dim=64, in_dim=128)
    assert width == 1
    assert mp == 64
    # Budget check: 64*128*2 + 64*2 + 128*2 + 64*2 = 16896 B
    per_pe = mp * 128 * 2 + mp * 2 + 128 * 2 + mp * 2
    assert per_pe <= _PER_PE_BUDGET_BYTES
    assert per_pe == 16896


def test_pick_width_skips_width1_when_storage_exceeds_budget():
    """Sanity: when M*K*2 > 47KB, width=1 doesn't fit and the picker
    must walk up the candidate list. Example: M=512 K=128 fp16 ->
    W alone is 512*128*2 = 128 KB at width=1."""
    width, mp = _pick_width_batched_parallel_fp16(out_dim=512, in_dim=128)
    assert width >= 4, f"width=1 or 2 can't fit M=512 K=128 fp16; got width={width}"
    per_pe = mp * 128 * 2 + mp * 2 + 128 * 2 + mp * 2
    assert per_pe <= _PER_PE_BUDGET_BYTES


def test_pick_width_distilbert_ffn_up_fits():
    """DistilBERT FFN-up: M=3072, K=768. Per-PE W budget: 47KB / (768*2)
    = ~30 rows max -> width >= 3072/30 = ~103. The picker should choose
    width=128 (next even-divisible candidate)."""
    width, mp = _pick_width_batched_parallel_fp16(out_dim=3072, in_dim=768)
    assert width * mp >= 3072
    per_pe = mp * 768 * 2 + mp * 2 + 768 * 2 + mp * 2
    assert per_pe <= _PER_PE_BUDGET_BYTES, f"per_pe={per_pe} over budget"


def test_pick_width_distilbert_ffn_down_fits():
    """DistilBERT FFN-down: M=768, K=3072. Per-PE W budget: 47KB / (3072*2)
    = ~7 rows max -> width >= 768/7 = ~110. Hard case for the picker."""
    width, mp = _pick_width_batched_parallel_fp16(out_dim=768, in_dim=3072)
    assert width * mp >= 768
    per_pe = mp * 3072 * 2 + mp * 2 + 3072 * 2 + mp * 2
    assert per_pe <= _PER_PE_BUDGET_BYTES, f"per_pe={per_pe} over budget"


def test_pick_width_attention_proj_fits():
    """DistilBERT attention projection: M=K=768. Square-ish, plenty of
    headroom."""
    width, mp = _pick_width_batched_parallel_fp16(out_dim=768, in_dim=768)
    assert width * mp >= 768
    per_pe = mp * 768 * 2 + mp * 2 + 768 * 2 + mp * 2
    assert per_pe <= _PER_PE_BUDGET_BYTES


def test_pick_width_rejects_odd_in_dim():
    """u32-paired x transfer requires in_dim to be even — picker rejects
    odd in_dim with a clear error."""
    with pytest.raises(ValueError, match="even"):
        _pick_width_batched_parallel_fp16(out_dim=64, in_dim=63)


def test_pick_width_independent_of_batch():
    """Sanity check: the picker takes only (out_dim, in_dim). Per-PE
    storage in the v1.70 path is INDEPENDENT of batch_size — that's
    the architectural distinction from the v1.61.5 picker."""
    w1, mp1 = _pick_width_batched_parallel_fp16(64, 128)
    w2, mp2 = _pick_width_batched_parallel_fp16(64, 128)
    assert (w1, mp1) == (w2, mp2)
    # Calling at "B=32" makes no sense as input — the picker doesn't accept it.
    import inspect
    sig = inspect.signature(_pick_width_batched_parallel_fp16)
    assert "batch_size" not in sig.parameters
    assert "batch_n" not in sig.parameters


# -------------------- emit function tests --------------------

@pytest.fixture
def emit_dir(tmp_path):
    gemm = _make_gemm("test_gemm", M=64, K=128)
    layer_dir = tmp_path / "gemm_0"
    _emit_gemm_layer_batched_parallel(layer_dir, gemm, batch_size=8)
    return layer_dir


def test_emit_creates_all_required_files(emit_dir):
    for name in ("layout.csl", "pe_program.csl", "weights.npz",
                 "meta.json", "commands.sh", "run_layer.py"):
        assert (emit_dir / name).exists(), f"missing {name}"


def test_emit_layout_is_batched_gemm(emit_dir):
    """layout.csl must be the v1.70 wafer-parallel layout, not the
    v1.61.5 row-batched layout."""
    layout = (emit_dir / "layout.csl").read_text()
    assert "@set_rectangle(width, batch_size)" in layout, (
        "must use width x batch_size rectangle (wafer-parallel layout)"
    )
    assert "<collectives_2d/" not in layout, (
        "v1.70 must NOT import collectives_2d"
    )
    assert ".slice_id = Py" in layout
    assert ".pe_in_slice = Px" in layout


def test_emit_kernel_is_pe_program_batched_gemm(emit_dir):
    """pe_program.csl must be the v1.70 per-slice 1-Gemm+ReLU kernel
    with tsc instrumentation."""
    pe = (emit_dir / "pe_program.csl").read_text()
    assert "param slice_id" in pe
    assert "param pe_in_slice" in pe
    assert "@fmach(" in pe
    assert "@faddh(" in pe
    assert "timestamp.enable_tsc()" in pe


def test_emit_meta_has_v170_kernel_kind(emit_dir):
    meta = json.loads((emit_dir / "meta.json").read_text())
    assert meta["kernel_kind"] == "gemm_batched_parallel"
    assert meta["dtype"] == "fp16"
    assert meta["op"] == "Gemm"
    assert meta["M_real"] == 64
    assert meta["K"] == 128
    assert meta["batch_size"] == 8
    assert meta["width"] * meta["M_per_pe"] == meta["M_padded"]
    assert meta["M_padded"] >= meta["M_real"]


def test_emit_commands_sh_matches_meta(emit_dir):
    """commands.sh must reflect meta: width, M_per_pe, K, batch_size
    in --params, and (width+7) x (batch_size+2) in --fabric-dims."""
    meta = json.loads((emit_dir / "meta.json").read_text())
    cmd = (emit_dir / "commands.sh").read_text()
    params_re = re.compile(
        rf"--params=batch_size:{meta['batch_size']},"
        rf"width:{meta['width']},"
        rf"M_per_pe:{meta['M_per_pe']},"
        rf"K:{meta['K']}"
    )
    assert params_re.search(cmd), f"--params line not matching meta in:\n{cmd}"
    fab_re = re.compile(rf"--fabric-dims={meta['width']+7},{meta['batch_size']+2}")
    assert fab_re.search(cmd), f"--fabric-dims must be (width+7) x (B+2)"


def test_emit_weights_padded_to_width(emit_dir):
    """Weights are padded to M_padded x K (multiple of width) so each PE
    owns exactly M_per_pe rows. b is padded to length M_padded."""
    meta = json.loads((emit_dir / "meta.json").read_text())
    w = np.load(emit_dir / "weights.npz")
    assert w["W"].shape == (meta["M_padded"], meta["K"])
    assert w["b"].shape == (meta["M_padded"],)
    # Real rows match the original; padding is zeros.
    if meta["M_padded"] > meta["M_real"]:
        assert np.allclose(w["W"][meta["M_real"]:], 0.0)
        assert np.allclose(w["b"][meta["M_real"]:], 0.0)


def test_emit_distinct_from_sequential_emit(tmp_path):
    """Sanity: the v1.70 emit produces a STRUCTURALLY DIFFERENT build
    dir from the v1.61.5 row-batched emit. The two paths must not
    silently overlap."""
    from onnx2csl.cnn_emitter import _emit_gemm_layer_for_cnn

    gemm = _make_gemm("test_gemm", M=64, K=128)
    v170_dir = tmp_path / "v170"
    v161_dir = tmp_path / "v161"
    _emit_gemm_layer_batched_parallel(v170_dir, gemm, batch_size=8)
    _emit_gemm_layer_for_cnn(v161_dir, gemm, dtype="fp16", batch_n=8)

    v170_meta = json.loads((v170_dir / "meta.json").read_text())
    v161_meta = json.loads((v161_dir / "meta.json").read_text())
    # v1.70 stores batch_size, v1.61.5 stores batch_n.
    assert "batch_size" in v170_meta and "batch_n" not in v170_meta
    assert "batch_n" in v161_meta and "batch_size" not in v161_meta
    # Fabric height differs: v1.70 has batch_size+2, v1.61.5 has 3.
    v170_cmd = (v170_dir / "commands.sh").read_text()
    v161_cmd = (v161_dir / "commands.sh").read_text()
    assert "--fabric-dims=" in v170_cmd and "--fabric-dims=" in v161_cmd
    assert f"--fabric-dims={v170_meta['width']+7},{v170_meta['batch_size']+2}" in v170_cmd
    assert ",3 " in v161_cmd  # v1.61.5 fabric height = 3


def test_emit_distilbert_ffn_up_doesnt_overflow(tmp_path):
    """DistilBERT FFN-up at B=8 should emit successfully (not raise
    OverflowError). This is the layer that broke v1.61.5 before the
    auto-batch-picker fix and is the canonical 'big shape' validation."""
    gemm = _make_gemm("ffn_up", M=3072, K=768)
    layer_dir = tmp_path / "ffn_up"
    _emit_gemm_layer_batched_parallel(layer_dir, gemm, batch_size=8)
    meta = json.loads((layer_dir / "meta.json").read_text())
    assert meta["batch_size"] == 8
    # No batch_n auto-degradation in v1.70 — full B=8 always lands.


def test_emit_distilbert_ffn_down_doesnt_overflow(tmp_path):
    """The harder case: FFN-down 3072 -> 768. v1.61.5 had to auto-degrade
    to batch_n=5 here; v1.70 should still emit at full B=8 (per-PE
    storage doesn't grow with B)."""
    gemm = _make_gemm("ffn_down", M=768, K=3072)
    layer_dir = tmp_path / "ffn_down"
    _emit_gemm_layer_batched_parallel(layer_dir, gemm, batch_size=8)
    meta = json.loads((layer_dir / "meta.json").read_text())
    assert meta["batch_size"] == 8

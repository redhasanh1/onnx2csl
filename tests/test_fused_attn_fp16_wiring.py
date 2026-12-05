"""v1.53 wiring test: --dtype fp16 propagates to fused attention.

Under fp16 + --fused-attention-on-pe + --fused-attn-shape, the shared
fused-attention kernel dir holds fused_attention_f16.csl and
fused_attention_f16_layout.csl; the manifest step gains a dtype field;
and the per-PE element-count even-divisibility constraints are enforced
(odd shapes get rejected with a clear ValueError).

Mixed precision design (matches v1.52 pattern):
  - Q, K_t, V, y: f16 host I/O
  - Q@K^T and p@V matmuls: full f16 (4 fmach/cycle)
  - Softmax body: f32 (a8 ≈ 2.48e-5, a9 ≈ 2.76e-6 are subnormal in f16)
  - Coefficient broadcast vectors: stay f32
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _build_attn_onnx(path: Path, N_q: int, N_k: int, d_k: int, d_v: int) -> None:
    """3-input attention pattern that the parser folds into a single
    FusedAttentionLayer (mirrors test_fused_attn_wiring.py)."""
    q  = helper.make_tensor_value_info("q",  TensorProto.FLOAT, [N_q, d_k])
    kt = helper.make_tensor_value_info("kt", TensorProto.FLOAT, [d_k, N_k])
    v  = helper.make_tensor_value_info("v",  TensorProto.FLOAT, [N_k, d_v])
    y  = helper.make_tensor_value_info("y",  TensorProto.FLOAT, [N_q, d_v])
    scale_const = np.array([math.sqrt(float(d_k))], dtype=np.float32)
    inits = [helper.make_tensor("scale", TensorProto.FLOAT, [1], scale_const.flatten().tolist())]
    nodes = [
        helper.make_node("MatMul", ["q", "kt"], ["scores"], name="qk"),
        helper.make_node("Div",    ["scores", "scale"], ["scaled"], name="scale_div"),
        helper.make_node("Softmax", ["scaled"], ["probs"], name="softmax", axis=-1),
        helper.make_node("MatMul", ["probs", "v"], ["y"], name="pv"),
    ]
    g = helper.make_graph(nodes, "attn", [q, kt, v], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_fused_attn_fp16_swaps_kernel(tmp_path):
    """Under --dtype fp16, the kernel dir holds fused_attention_f16.csl /
    fused_attention_f16_layout.csl; meta + manifest carry dtype=fp16."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "attn.onnx"
    build = tmp_path / "build_fp16"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64)
    model = parse(onnx_path)
    emit_cnn(model, build, (8, 64),
             onnx_input_name="q", onnx_input_names=["q", "kt", "v"],
             fused_attention_on_pe=True, fused_attn_shape=(8, 64, 64, 64),
             dtype="fp16")

    fa_dir = build / "_fused_attn_nq8_nk64_dk64_dv64"
    assert fa_dir.is_dir()

    pe = (fa_dir / "pe_program.csl").read_text()
    assert "fused_attention_f16" in pe.lower()
    # Q, K_t, V, y must be declared as f16 storage.
    for name in ("Q", "K_t", "V", "y"):
        line = next((ln for ln in pe.splitlines() if f"var {name}:" in ln), None)
        assert line is not None, f"missing var declaration for {name}"
        assert "f16" in line, f"{name} should be f16 under fp16, got: {line!r}"
    # Q@K^T and p@V matmuls use @fmach (the f16 FMA), not @fmacs.
    assert "@fmach" in pe, "expected @fmach (f16 matmul) in fused_attention_f16.csl"
    # Polynomial body should still use @fmuls/@fadds (f32) for the softmax.
    assert "@fmuls" in pe and "@fadds" in pe

    layout = (fa_dir / "layout.csl").read_text()
    for export_name in ('"Q"', '"K_t"', '"V"', '"y"'):
        # Each export should be [*]f16, not [*]f32, under fp16 build.
        line = next((ln for ln in layout.splitlines() if export_name in ln), None)
        assert line is not None
        assert "[*]f16" in line, f"{export_name} should be [*]f16, got: {line!r}"

    meta = json.loads((fa_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp16"
    rl = (fa_dir / "run_layer.py").read_text()
    assert "_pack_f16_pairs" in rl

    manifest = json.loads((build / "manifest.json").read_text())
    fa_steps = [s for s in manifest["steps"] if s.get("op") == "FusedAttention"]
    assert len(fa_steps) == 1
    assert fa_steps[0]["dtype"] == "fp16"
    assert fa_steps[0]["on_pe"] is True


def test_emit_fused_attn_fp32_default_unchanged(tmp_path):
    """Regression guard: dtype default produces the f32 kernel."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "attn.onnx"
    build = tmp_path / "build_fp32"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64)
    model = parse(onnx_path)
    emit_cnn(model, build, (8, 64),
             onnx_input_name="q", onnx_input_names=["q", "kt", "v"],
             fused_attention_on_pe=True, fused_attn_shape=(8, 64, 64, 64))
    # default dtype=fp32

    fa_dir = build / "_fused_attn_nq8_nk64_dk64_dv64"
    pe = (fa_dir / "pe_program.csl").read_text()
    # Must be the f32 baseline (no f16 storage decls).
    assert "@fmach" not in pe, "f32 build must not use @fmach"
    layout = (fa_dir / "layout.csl").read_text()
    assert "[*]f32" in layout and "[*]f16" not in layout
    meta = json.loads((fa_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp32"
    rl = (fa_dir / "run_layer.py").read_text()
    assert "_pack_f16_pairs" not in rl


def test_fused_attn_fp16_rejects_odd_per_pe_count(tmp_path):
    """f16 transfers are u32-paired. d_k=63 → odd Q per-PE count → error."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "attn.onnx"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64)
    model = parse(onnx_path)
    build = tmp_path / "build"
    try:
        emit_cnn(model, build, (8, 64),
                 onnx_input_name="q", onnx_input_names=["q", "kt", "v"],
                 fused_attention_on_pe=True,
                 fused_attn_shape=(8, 64, 63, 64),  # d_k=63 is odd
                 dtype="fp16")
        assert False, "expected ValueError for odd d_k under fp16"
    except ValueError as e:
        assert "even" in str(e).lower() or "u32-paired" in str(e)


def test_fused_attn_fp16_storage_check_relaxes(tmp_path):
    """f16 halves the activation footprint: a shape that overflows under
    fp32 should fit under fp16 (because Q+K_t+V+y+scores_f16 halve).

    Pick (N_k=64, d_k=96, d_v=96):
      - fp32 data: (96 + 96*64 + 64*96 + 4*64 + 96 + 11*64) * 4
                 = (96 + 6144 + 6144 + 256 + 96 + 704) * 4
                 = 13440 * 4 = 53760 B = 52.5 KB > 48 KB  -> OVERFLOW
      - fp16 data: f16(96 + 6144 + 6144 + 96 + 64) * 2 + f32(13*64) * 4
                 = 12544 * 2 + 832 * 4
                 = 25088 + 3328 = 28416 B = 27.75 KB     -> FITS
    """
    from onnx2csl.cnn_emitter import _emit_fused_attn_kernel

    fp32_dir = tmp_path / "fp32"; fp32_dir.mkdir()
    fp16_dir = tmp_path / "fp16"; fp16_dir.mkdir()

    raised_fp32 = False
    try:
        _emit_fused_attn_kernel(fp32_dir, N_q=4, N_k=64, d_k=96, d_v=96, dtype="fp32")
    except ValueError:
        raised_fp32 = True
    assert raised_fp32, "expected fp32 build to overflow at N_k=64 d_k=96 d_v=96"

    # fp16 fits — no exception.
    _emit_fused_attn_kernel(fp16_dir, N_q=4, N_k=64, d_k=96, d_v=96, dtype="fp16")
    meta = json.loads((fp16_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp16"


def test_fused_attn_fp16_coefficients_stay_f32(tmp_path):
    """Coefficient broadcast vectors (a0..a9, minK_vec) MUST stay [N_k]f32
    in the fp16 kernel — a8 ≈ 2.48e-5 and a9 ≈ 2.76e-6 are subnormal in
    f16 and would flush, breaking exp accuracy at the [-K, 0] tail."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "attn.onnx"
    build = tmp_path / "build_fp16"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64)
    model = parse(onnx_path)
    emit_cnn(model, build, (8, 64),
             onnx_input_name="q", onnx_input_names=["q", "kt", "v"],
             fused_attention_on_pe=True, fused_attn_shape=(8, 64, 64, 64),
             dtype="fp16")
    pe = (build / "_fused_attn_nq8_nk64_dk64_dv64" / "pe_program.csl").read_text()
    for cn in ("a0_vec", "a1_vec", "a2_vec", "a3_vec", "a4_vec",
               "a5_vec", "a6_vec", "a7_vec", "a8_vec", "a9_vec",
               "minK_vec"):
        line = next((ln for ln in pe.splitlines() if f"var {cn}" in ln), None)
        assert line is not None, f"missing {cn}"
        assert "[N_k]f32" in line, f"{cn} should be [N_k]f32, got: {line!r}"

"""v1.65 Day 9: dwconv f16 sibling — kernel + emit wiring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from onnx2csl.cnn_emitter import _emit_dwconv_layer
from onnx2csl.parser import ConvLayer

REPO = Path(__file__).resolve().parent.parent
KER  = REPO / "onnx2csl" / "kernels"


def _strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        out.append(line)
    return "\n".join(out)


def test_dwconv_f16_files_exist():
    assert (KER / "dwconv_f16.csl").exists()
    assert (KER / "dwconv_f16_layout.csl").exists()


def test_dwconv_f16_uses_fmach():
    """Kernel uses @fmulh (f16 multiply) + @faddh (f16 reduce).
    @fmulh @ 4 ops/cycle, vs @fmuls (f32) @ 2 ops/cycle. The
    architectural win for f16 is the FMA throughput at large K
    -- at K=10 the overhead dominates."""
    code = _strip_comments((KER / "dwconv_f16.csl").read_text())
    assert "@fmulh(" in code
    assert "@faddh(" in code
    assert "@fmuls(" not in code
    assert "@fadds(" not in code


def test_dwconv_f16_storage_is_f16():
    """All buffers in f16. Catches accidental f32 leaks."""
    code = _strip_comments((KER / "dwconv_f16.csl").read_text())
    for arr in ("var W:", "var b:", "var x:", "var y:", "var scratch:"):
        line = next((l for l in code.splitlines() if arr in l), None)
        assert line is not None, f"missing {arr}"
        assert "f16" in line and "f32" not in line, f"{arr} must be f16: {line!r}"


def test_dwconv_f16_pads_b_and_y():
    """b and y are length 2 (1 real + 1 pad) so the u32-paired
    transfer doesn't need a 1-element special case."""
    code = _strip_comments((KER / "dwconv_f16.csl").read_text())
    assert "var b:       [2]f16" in code
    assert "var y:       [2]f16" in code


def test_dwconv_f16_layout_exports_f16():
    """Layout exports are [*]f16 instead of [*]f32."""
    layout = (KER / "dwconv_f16_layout.csl").read_text()
    for export in ('@export_name("W", [*]f16, true)',
                   '@export_name("b", [*]f16, true)',
                   '@export_name("x", [*]f16, true)',
                   '@export_name("y", [*]f16, true)'):
        assert export in layout, f"missing {export}"


def test_dwconv_f32_kernel_untouched():
    """The v1.20 f32 baseline kernel stays intact — Day 9 is a new
    sibling, not a rewrite."""
    f32 = (KER / "dwconv.csl").read_text()
    assert "@fmuls(" in f32  # still using f32 ops
    assert "[K]f32" in f32   # still f32 storage
    assert "depthwise Conv2d kernel." in f32  # original header


def _make_dwconv(C: int, K_h: int, K_w: int) -> ConvLayer:
    """Build a depthwise ConvLayer (group == in_channels)."""
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((C, 1, K_h, K_w)).astype(np.float32) * 0.1
    bias   = rng.standard_normal(C).astype(np.float32) * 0.05
    return ConvLayer(
        name="dw", op="Conv",
        in_channels=C, out_channels=C, group=C,
        kernel_h=K_h, kernel_w=K_w,
        stride_h=1, stride_w=1, pad_h=0, pad_w=0,
        weight=weight, bias=bias,
        inputs=["x"], output="y",
    )


def test_emit_dwconv_fp32_uses_legacy_kernel(tmp_path):
    """Without dtype="fp16" the emit produces the f32 kernel
    (regression guard)."""
    _emit_dwconv_layer(tmp_path, _make_dwconv(C=4, K_h=3, K_w=3),
                       on_pe=True, dtype="fp32")
    assert (tmp_path / "pe_program.csl").read_text() == \
           (KER / "dwconv.csl").read_text()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["dtype"] == "fp32"
    assert "K_padded_for_fp16" not in meta


def test_emit_dwconv_fp16_uses_f16_kernel(tmp_path):
    """dtype="fp16" emits the new f16 kernel + layout."""
    _emit_dwconv_layer(tmp_path, _make_dwconv(C=4, K_h=3, K_w=3),
                       on_pe=True, dtype="fp16")
    assert (tmp_path / "pe_program.csl").read_text() == \
           (KER / "dwconv_f16.csl").read_text()
    assert (tmp_path / "layout.csl").read_text() == \
           (KER / "dwconv_f16_layout.csl").read_text()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["dtype"] == "fp16"


def test_emit_dwconv_fp16_pads_odd_K(tmp_path):
    """3x3 conv has K=9 (odd). f16 needs K even for u32-paired
    transfer. The emit pads K up to 10 and records in meta."""
    _emit_dwconv_layer(tmp_path, _make_dwconv(C=4, K_h=3, K_w=3),
                       on_pe=True, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["kernel_h"] * meta["kernel_w"] == 9
    assert meta["K_padded_for_fp16"] == 10
    cmd = (tmp_path / "commands.sh").read_text()
    assert "K:10" in cmd


def test_emit_dwconv_fp16_even_K_no_pad(tmp_path):
    """When K is naturally even (e.g. 2x4 conv -> K=8), no padding
    happens."""
    _emit_dwconv_layer(tmp_path, _make_dwconv(C=4, K_h=2, K_w=4),
                       on_pe=True, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert "K_padded_for_fp16" not in meta
    cmd = (tmp_path / "commands.sh").read_text()
    assert "K:8" in cmd

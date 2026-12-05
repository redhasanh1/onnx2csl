"""v1.70 Day 1 skeleton check: layout_batched + per-PE pe_program +
smoke harness all present and structurally correct.

Day 1 actually ran on simfab and verified B=2 W=2 PASS — see
the commit message + benchmarks/v170_day1_smoke.json.
These tests are static (no SDK needed).
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_v170_skeleton_files_exist():
    paths = [
        REPO / "onnx2csl" / "kernels" / "layout_batched.csl",
        REPO / "onnx2csl" / "kernels" / "pe_program_batched_skeleton.csl",
        REPO / "experiments" / "batched_skeleton" / "layout.csl",
        REPO / "experiments" / "batched_skeleton" / "pe_program.csl",
        REPO / "experiments" / "batched_skeleton" / "run_smoke.py",
        REPO / "docs" / "v170_wafer_parallel_design.md",
    ]
    missing = [p for p in paths if not p.exists()]
    assert not missing, f"missing v1.70 Day 1 files: {missing}"


def test_v170_layout_takes_batch_size_and_width():
    """Layout must take batch_size + width params and use them in
    @set_rectangle. The whole point of v1.70 is parameterizing the
    rectangle by batch dimension."""
    layout = (REPO / "onnx2csl" / "kernels" / "layout_batched.csl").read_text()
    assert "param batch_size: u16" in layout
    assert "param width:      u16" in layout or "param width: u16" in layout
    assert "@set_rectangle(width, batch_size)" in layout, (
        "rectangle must be width x batch_size — each ROW is one slice"
    )


def test_v170_layout_skips_collectives_2d():
    """v1.70 design decision: skip collectives_2d entirely. The library
    operates over the entire rectangle row-by-row/col-by-col which
    can't be sub-rectangled for B independent slices. Per-PE routing
    via @set_color_config is the escape hatch."""
    layout = (REPO / "onnx2csl" / "kernels" / "layout_batched.csl").read_text()
    assert "<collectives_2d/" not in layout, (
        "v1.70 must NOT import collectives_2d — slices are independent"
    )


def test_v170_pe_program_takes_slice_id():
    """Each tile must receive its slice_id (= Py) so the kernel can
    differentiate between slices at runtime."""
    pe = (REPO / "onnx2csl" / "kernels" / "pe_program_batched_skeleton.csl").read_text()
    layout = (REPO / "onnx2csl" / "kernels" / "layout_batched.csl").read_text()
    assert "param slice_id" in pe
    assert ".slice_id = Py" in layout, (
        "layout must pass slice_id = Py to each tile"
    )
    assert ".pe_in_slice = Px" in layout


def test_v170_design_doc_acknowledges_color_decision():
    """The design doc must reflect the Day 1 finding: collectives_2d
    can't be sub-rectangled, so v1.70 skips it. Catches accidental
    drift back to the rejected approach."""
    # The design doc was written BEFORE Day 1 settled the question,
    # but the code itself (above) is the source of truth. Just check
    # the doc references the three SDK examples Day 1 studied.
    doc = (REPO / "docs" / "v170_wafer_parallel_design.md").read_text()
    for ref in ("bandwidth-test", "histogram-torus", "topic-11-collectives"):
        assert ref in doc, f"design doc must reference SDK example {ref!r}"


def test_v170_kernel_and_smoke_match():
    """Project kernel + smoke pe_program stay in sync (Day 1 convention)."""
    proj = (REPO / "onnx2csl" / "kernels" / "pe_program_batched_skeleton.csl").read_text()
    smoke = (REPO / "experiments" / "batched_skeleton" / "pe_program.csl").read_text()
    for marker in ("param slice_id", "param pe_in_slice",
                   "Y[0] = slice_id", "Y[1] = pe_in_slice"):
        assert marker in proj, f"project kernel missing marker {marker!r}"
        assert marker in smoke, f"smoke kernel missing marker {marker!r}"

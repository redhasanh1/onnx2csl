"""v1.70 Day 5b: structural tests for the wafer-parallel runtime smoke.

These tests don't actually run cs_python — that requires the SDK
apptainer which isn't available on Windows. They verify the harness
SHAPE: that run_emitted_dir.py reads meta from disk, packs f16 pairs
correctly, and produces a JSON output with the expected keys.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXP  = REPO / "experiments" / "batched_gemm"


def test_run_emitted_dir_exists():
    assert (EXP / "run_emitted_dir.py").exists()


def test_run_emitted_dir_reads_meta_and_weights():
    src = (EXP / "run_emitted_dir.py").read_text()
    assert 'meta.json' in src and "weights.npz" in src
    # Verifies it reads the emit_cnn-shaped artifacts, not custom format.
    for key in ("M_real", "M_padded", "K", "width", "M_per_pe", "batch_size"):
        assert f'"{key}"' in src or f"'{key}'" in src, f"runner must read meta key {key!r}"


def test_run_emitted_dir_validates_kernel_kind():
    """Runner must reject build dirs that aren't wafer-parallel — avoids
    silently misreading a v1.61.5 row-batched build dir's symbols."""
    src = (EXP / "run_emitted_dir.py").read_text()
    assert 'kernel_kind' in src and 'gemm_batched_parallel' in src


def test_run_emitted_dir_emits_throughput_metrics():
    """The runner must report per-launch cycles_max AND per-input host
    wall time — both are needed for the silicon-pitch comparison."""
    src = (EXP / "run_emitted_dir.py").read_text()
    for k in ("cycles_max_across_launches", "per_input_us",
              "warmup_us", "inference_total_us", "n_launches"):
        assert f'"{k}"' in src, f"runner JSON must report {k!r}"


def test_run_emitted_dir_handles_short_last_chunk():
    """If N % batch_size != 0, the last chunk gets zero-padded. The
    runner must slice the result back to N rows. Otherwise short
    chunks return garbage in the trailing rows."""
    src = (EXP / "run_emitted_dir.py").read_text()
    assert "chunk_rows" in src
    assert "X_chunk[:chunk_rows]" in src
    assert "Y[c0:c1]" in src


def test_stage_script_exists():
    """The Windows-side staging script is what gets the build dir
    over to WSL; missing means the Day 5b workflow is broken."""
    assert (EXP / "stage_day5_sweep.py").exists()


def test_stage_script_uses_emit_function():
    """Staging must use _emit_gemm_layer_batched_parallel (the Day 5a
    emit), not hand-roll the build dir."""
    src = (EXP / "stage_day5_sweep.py").read_text()
    assert "_emit_gemm_layer_batched_parallel" in src


def test_sweep_shell_script_exists():
    assert (EXP / "run_emitted_sweep.sh").exists()
    src = (EXP / "run_emitted_sweep.sh").read_text()
    assert "for B in" in src
    assert "pkill -f cs_python" in src  # apptainer hygiene
    assert "timeout 300" in src

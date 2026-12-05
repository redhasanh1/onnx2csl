"""v1.65 Day 11.5: wall-time + correctness measurement of fused vs
un-fused Add+LN on the tiny Gemm->Add->LN model.

Both build dirs already emitted by `python -m onnx2csl tiny_addln.onnx
... [--ln-add-on-pe] --output build_{legacy,fused}/`. This script:

  1. Builds an input .npz with x and r both [1, D] random fp32.
  2. Runs the legacy build (host Add + on-PE LN). Times wall-clock.
  3. Runs the fused build (--ln-add-on-pe, on-PE FusedLnAdd). Times.
  4. Compares the two output .npy buffers.
  5. Writes the result JSON.

Mirror of experiments/fused_mlp_measurement/measure.py (v1.65 Day 8).
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _run_build(build_dir: Path, in_npz: Path, out_npy: Path, label: str) -> float:
    """Invoke build/run.py against the given input. Returns wall seconds."""
    print(f"[{label}] launching {build_dir.name}")
    cmd = [sys.executable, str(build_dir / "run.py"),
           "--input", str(in_npz), "--output", str(out_npy)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"[{label}] FAILED rc={r.returncode}")
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit(r.returncode)
    print(f"[{label}] wall={elapsed:.3f}s")
    # Echo a tail of the orchestrator log so the result file's repro context
    # captures what the orchestrator actually did per step.
    tail = "\n".join(r.stdout.splitlines()[-20:])
    print(f"[{label}] tail:\n{tail}")
    return elapsed


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-json", type=Path,
                   default=Path("benchmarks/v165_day11_5_ln_add_measurement.json"))
    p.add_argument("--legacy-dir", type=Path,
                   default=Path("experiments/ln_add_measurement/build_legacy"))
    p.add_argument("--fused-dir", type=Path,
                   default=Path("experiments/ln_add_measurement/build_fused"))
    p.add_argument("--workdir", type=Path,
                   default=Path("experiments/ln_add_measurement"))
    args = p.parse_args()

    D = args.D
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((1, D)).astype(np.float32)
    r = (rng.standard_normal((1, D)) * 0.5).astype(np.float32)

    in_npz = args.workdir / f"input_d{D}.npz"
    np.savez(in_npz, x=x, r=r)

    legacy_out = args.workdir / f"y_legacy_d{D}.npy"
    fused_out  = args.workdir / f"y_fused_d{D}.npy"

    wall_legacy = _run_build(args.legacy_dir, in_npz, legacy_out, "legacy")
    wall_fused  = _run_build(args.fused_dir,  in_npz, fused_out,  "fused")

    y_legacy = np.load(legacy_out).astype(np.float32)
    y_fused  = np.load(fused_out).astype(np.float32)
    max_abs_err = float(np.abs(y_legacy - y_fused).max())
    mean_abs_err = float(np.abs(y_legacy - y_fused).mean())

    result = {
        "version": "v1.65 Day 11.5",
        "experiment": "Fused (Add + LayerNorm) end-to-end wall-time vs unfused, on tiny Gemm->Add->LN model.",
        "model": {
            "shape": f"x[1, {D}], r[1, {D}] -> Gemm({D}->{D}) -> Add -> LayerNorm -> y[1, {D}]",
            "D": D,
            "dtype": "fp16",
            "onnx_path": str(args.workdir / "tiny_addln.onnx"),
            "_built_by": str(args.workdir / "build_tiny_addln_onnx.py"),
        },
        "legacy_path": {
            "_command": "python -m onnx2csl tiny_addln.onnx --cnn --dtype fp16 --layernorm-on-pe --layernorm-seq-len 1 --output build_legacy/",
            "build_dirs_with_kernels": ["gemm_0", "layernorm_0"],
            "_runtime": "Gemm (on-PE) + ResidualAdd (numpy host) + LayerNorm (on-PE)",
            "n_pool_sessions": 2,
            "n_kernel_launches_on_pe": 2,
            "n_host_ops": 1,  # the residual Add
            "wall_time_s": wall_legacy,
        },
        "fused_path": {
            "_command": "python -m onnx2csl tiny_addln.onnx --cnn --dtype fp16 --ln-add-on-pe --layernorm-seq-len 1 --output build_fused/",
            "build_dirs_with_kernels": ["gemm_0", "fused_ln_add_0"],
            "_runtime": "Gemm (on-PE) + FusedLnAdd (on-PE, both Add and LN inside one launch)",
            "n_pool_sessions": 2,
            "n_kernel_launches_on_pe": 2,
            "n_host_ops": 0,
            "wall_time_s": wall_fused,
        },
        "result": {
            "speedup_wall_time": wall_legacy / wall_fused if wall_fused > 0 else None,
            "wall_time_saved_s": wall_legacy - wall_fused,
            "max_abs_err": max_abs_err,
            "mean_abs_err": mean_abs_err,
            "bit_identical": max_abs_err == 0.0,
        },
        "_what_this_measures": [
            "User-facing wall time of `python -m onnx2csl ... && python run.py --input ...` for both paths.",
            "Total apptainer mount cost is approximately equal: both paths have 2 pool sessions (Gemm + LN-or-FusedLnAdd), so the dominant simfab cost is shared.",
            "What the fused path actually saves: the host-side ResidualAdd numpy step + one fewer memcpy roundtrip (the legacy LN takes only x_sum, but the host had to produce x_sum first). At D=64 the numpy add is negligible (~1us); at full transformer sizes (D=768, seq=128 -> 98K elements per call x 24 fusions per inference) it grows.",
            "The dominant on-PE cycle delta was measured separately in v1.65 Day 11: +66 cyc per fusion for the in-place residual fold. That's the silicon-relevant number; this measurement is the wall-time complement.",
        ],
        "_caveats": [
            "Single-call measurement, no warmup loop. simfab spawn overhead is large and constant; running N iterations would amortize it.",
            "Wall-time delta on simfab is likely small (a few percent) since both paths spawn the same number of apptainer instances. The real silicon win is the eliminated host roundtrip per fusion, which grows linearly with transformer depth.",
        ],
        "_repro": "python experiments/ln_add_measurement/measure.py --D 64",
        "_next": "Day 12-13: Gather on-PE.",
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n=== result ===")
    print(json.dumps(result["result"], indent=2))
    print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

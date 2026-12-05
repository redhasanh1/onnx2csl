"""Per-step profiler for an emitted onnx2csl build (v1.30 — execution-
path-aware).

After v1.29 the orchestrator has three execution paths:

1. **custom-pe** — runs through cs_python -> simulator (or, when on
   real silicon, on-PE). Cycle-counted via the `<time>` module's
   tsc_start / tsc_end exports, persisted to `_tmp_out.tsc.npz`
   per call (cnn_emitter.py:305, 449).
2. **host-numpy** — runs in pure numpy inside the orchestrator's
   `_run_steps`. Wall-clock timed only.
3. **ort-fallback** — runs via `onnxruntime.InferenceSession` for ops
   that don't have a native handler. Wall-clock timed only.

This profiler:
  - Times every manifest step via wall-clock (perf_counter_ns).
  - Classifies each step's execution path from manifest fields.
  - Reads `.tsc.npz` artifacts left by custom-pe steps and reports
    cycles-per-PE alongside wall.
  - Cross-references `benchmarks/baselines.json` for shape-projected
    on-PE cycles when an op runs through host-numpy or ort-fallback —
    the "if this op were a kernel, ~X cycles" estimate that turns
    profiling output into a kernel-promotion ROI list.
  - Emits a 3-section report:
       1. execution-path breakdown (count + total ms per path)
       2. on-PE cycle measurement (custom-pe path only)
       3. ORT/host promotion candidates (sorted by ORT_ms desc, with
          projected on-PE wall and gap)

Usage:
    python tools/profile_run.py BUILD_DIR --input X.npy [--host-only]
        [--report path/to/profile.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SILICON_HZ = 850_000_000.0  # WSE-2 nominal


# ---------------------------------------------------------------------------
# Loading + classification helpers


def load_run_module(build_dir: Path):
    run_path = build_dir / "run.py"
    if not run_path.exists():
        raise FileNotFoundError(f"no run.py in {build_dir}")
    spec = importlib.util.spec_from_file_location("orchestrator_run", run_path)
    mod = importlib.util.module_from_spec(spec)
    old_cwd = Path.cwd()
    os.chdir(build_dir)
    try:
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old_cwd)
    return mod


def classify_step(step: dict, host_only: bool) -> str:
    """Return one of {custom-pe, host-numpy, ort-fallback}."""
    if step.get("op") == "OrtFallback":
        return "ort-fallback"
    if step.get("on_pe", False) and not host_only:
        return "custom-pe"
    # Conv / Gemm / DepthwiseConv with a layer_dir BUT not on_pe go through
    # cs_python in non-host_only mode (the legacy per-call cs_python path),
    # OR through call_layer_host_only in host_only mode.
    if step.get("layer_dir") and step.get("op") in {"Conv", "Gemm", "DepthwiseConv"}:
        return "host-numpy" if host_only else "custom-pe"
    return "host-numpy"


def read_tsc_for_step(build_dir: Path, step: dict) -> dict | None:
    """If the step's layer_dir has a `_tmp_out.tsc.npz` artifact, load
    it and return cycle stats. Returns None if the artifact isn't
    present."""
    layer_dir = step.get("layer_dir")
    if not layer_dir:
        return None
    p = build_dir / layer_dir
    # bucket dirs (LayerNorm / RMSNorm) live one level deeper
    for cand in [p / "_tmp_out.tsc.npz"] + list(p.rglob("_tmp_out.tsc.npz")):
        if cand.exists():
            try:
                d = np.load(cand)
                elapsed = d["elapsed"]
                return {
                    "cycles_max": int(elapsed.max()),
                    "cycles_min": int(elapsed.min()),
                    "cycles_mean": float(elapsed.mean()),
                    "wall_us_at_850mhz": float(elapsed.max()) / 850.0,
                    "source_path": str(cand),
                }
            except Exception:
                return None
    return None


# ---------------------------------------------------------------------------
# Cycle projection from baselines.json


def load_baselines() -> dict | None:
    p = REPO_ROOT / "benchmarks" / "baselines.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def project_cycles(step: dict, output_shape: list | None,
                   baselines: dict | None) -> dict | None:
    """If we have a shape-keyed baseline that matches this step, project
    the on-PE cycle count. Returns None if no good projection exists.

    Heuristics (intentionally conservative — we'd rather omit than lie):
      - LayerNorm / RmsNorm at D=k: scale linearly from D=768 baseline
        (LN: 9,366 cycles. RMSNorm: 5,507).
      - Other ops: skip for now; user gets ORT_ms with no projection.
    """
    if not baselines or not output_shape or len(output_shape) < 1:
        return None
    op = step.get("op", "")
    last_dim = int(output_shape[-1]) if output_shape else 0
    if op in {"LayerNorm", "RmsNorm"} and last_dim > 0:
        anchor = 9366 if op == "LayerNorm" else 5507
        # Per-element: 9366 / 768 ≈ 12.2 cyc/elem for LN; 5507 / 768 ≈ 7.2
        # for RMSNorm. Linear scaling is approximate but anchored.
        per_elem = anchor / 768.0
        cycles = int(round(per_elem * last_dim))
        return {
            "est_pe_cycles_per_call": cycles,
            "est_pe_us_per_call": cycles / 850.0,
            "_anchor": f"{op}@D=768={anchor} cycles, scaled linear in D={last_dim}",
        }
    return None


def promote_roi_label(op: str, total_ms: float, total_pct: float) -> str:
    """Heuristic: high/medium/low. Used in the candidates table."""
    cheap_transcendentals = {"Softmax", "Sigmoid", "Tanh", "Gelu", "Erf",
                              "Exp", "Log"}
    if op in cheap_transcendentals and total_pct > 5.0:
        return "high"
    if op in cheap_transcendentals and total_pct > 1.0:
        return "medium"
    if total_pct > 5.0:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Main


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("build_dir", type=Path)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--host-only", action="store_true")
    p.add_argument("--report", type=Path,
                   help="Save the per-step JSON report alongside the build")
    args = p.parse_args()

    build_dir = args.build_dir.resolve()
    input_path = args.input.resolve()
    output_path = (args.output or (build_dir / "_y_profiled.npy")).resolve()

    mod = load_run_module(build_dir)
    orig_run_steps = mod._run_steps
    baselines = load_baselines()

    timings: list[dict] = []

    def timed_run_steps(activations, manifest, host_only):
        steps = manifest["steps"]
        for idx, step in enumerate(steps):
            t0 = time.perf_counter_ns()
            sub_manifest = {
                "steps": [step],
                "input_tensor_name": manifest.get("input_tensor_name", ""),
                "output_tensor_name": step.get("output", ""),
            }
            orig_run_steps(activations, sub_manifest, host_only)
            t1 = time.perf_counter_ns()
            elapsed_us = (t1 - t0) / 1000.0

            path = classify_step(step, host_only)
            out_shape = (list(activations[step["output"]].shape)
                         if step.get("output") and step["output"] in activations
                         else None)
            tsc = read_tsc_for_step(build_dir, step) if path == "custom-pe" else None
            projection = (project_cycles(step, out_shape, baselines)
                          if path != "custom-pe" else None)

            rec = {
                "idx": idx,
                "op": step["op"],
                "name": step.get("name", ""),
                "path": path,
                "output_shape": out_shape,
                "wall_clock_us": elapsed_us,
            }
            if tsc:
                rec["pe_cycles_max"] = tsc["cycles_max"]
                rec["pe_cycles_min"] = tsc["cycles_min"]
                rec["pe_wall_us_at_850mhz"] = tsc["wall_us_at_850mhz"]
            if projection:
                rec["est_pe_cycles_per_call"] = projection["est_pe_cycles_per_call"]
                rec["est_pe_us_per_call"] = projection["est_pe_us_per_call"]
                rec["est_pe_anchor"] = projection["_anchor"]
            if step.get("op") == "OrtFallback":
                rec["ort_op_type"] = step.get("op_type", "")
            timings.append(rec)

    mod._run_steps = timed_run_steps

    t0 = time.perf_counter_ns()
    mod.run(input_path, output_path, host_only=args.host_only)
    total_us = (time.perf_counter_ns() - t0) / 1000.0

    # ---------------- aggregations ----------------
    by_path: dict[str, dict] = defaultdict(lambda: {"count": 0, "us": 0.0})
    by_op: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "us": 0.0, "paths": defaultdict(int),
                 "ort_op_types": set()})
    by_op_pe: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "cycles_total": 0, "cycles_min": None,
                 "cycles_max": 0})
    for t in timings:
        by_path[t["path"]]["count"] += 1
        by_path[t["path"]]["us"] += t["wall_clock_us"]
        op_agg = by_op[t["op"]]
        op_agg["count"] += 1
        op_agg["us"] += t["wall_clock_us"]
        op_agg["paths"][t["path"]] += 1
        if t.get("ort_op_type"):
            op_agg["ort_op_types"].add(t["ort_op_type"])
        if t["path"] == "custom-pe" and "pe_cycles_max" in t:
            pe = by_op_pe[t["op"]]
            pe["count"] += 1
            pe["cycles_total"] += t["pe_cycles_max"]
            pe["cycles_max"] = max(pe["cycles_max"], t["pe_cycles_max"])
            pe["cycles_min"] = (t["pe_cycles_max"] if pe["cycles_min"] is None
                                else min(pe["cycles_min"], t["pe_cycles_max"]))

    # ---------------- output ----------------
    print()
    print("=" * 76)
    print(f"PROFILE: {build_dir.name}  (host_only={args.host_only})")
    print("=" * 76)
    print(f"total wall-clock: {total_us:>14.0f} us  ({total_us/1000:.1f} ms)")
    accounted = sum(v["us"] for v in by_path.values())
    print(f"per-step sum:     {accounted:>14.0f} us  (overhead: {total_us-accounted:+.0f} us)")
    print()

    # Section 1: execution-path breakdown
    print("=== Execution-path breakdown ===")
    print(f"{'path':<14s} {'count':>5s} {'total_us':>12s} {'%':>6s} {'avg_us':>10s}")
    print("-" * 60)
    for path in ("custom-pe", "host-numpy", "ort-fallback"):
        agg = by_path.get(path, {"count": 0, "us": 0.0})
        if agg["count"] == 0:
            continue
        pct = 100.0 * agg["us"] / total_us if total_us else 0.0
        avg = agg["us"] / max(1, agg["count"])
        print(f"{path:<14s} {agg['count']:>5d} {agg['us']:>12.0f} {pct:>5.1f}% {avg:>10.1f}")
    print()

    # Section 2: on-PE cycle measurement
    if by_op_pe:
        print("=== On-PE cycle measurement (custom-pe path only) ===")
        print(f"{'op':<20s} {'count':>5s} {'total_cyc':>12s} {'avg_cyc':>10s} "
              f"{'us@850MHz':>10s}")
        print("-" * 64)
        for op, pe in sorted(by_op_pe.items(), key=lambda kv: -kv[1]["cycles_total"]):
            avg = pe["cycles_total"] // max(1, pe["count"])
            us = pe["cycles_max"] / 850.0
            print(f"{op:<20s} {pe['count']:>5d} {pe['cycles_total']:>12,} "
                  f"{avg:>10,} {us:>9.2f}")
        print()
    else:
        print("=== On-PE cycle measurement ===")
        print("(no custom-pe steps captured TSC artifacts in this run; pass")
        print(" without --host-only against a build with on_pe kernels to populate.)")
        print()

    # Section 3: promotion candidates (host + ort)
    print("=== Promotion candidates (host-numpy + ort-fallback ops) ===")
    print(f"{'op':<22s} {'count':>5s} {'wall_ms':>10s} {'%':>6s} "
          f"{'est_pe_us':>10s} {'gap':>10s} {'roi':>6s}")
    print("-" * 76)
    candidates = []
    for op, agg in by_op.items():
        if agg["paths"].get("custom-pe", 0) > 0 and len(agg["paths"]) == 1:
            continue  # purely on-PE — already optimized
        wall_ms = agg["us"] / 1000.0
        pct = 100.0 * agg["us"] / total_us if total_us else 0.0
        # See if any timing record for this op has a projection.
        est_us_total = None
        for t in timings:
            if t["op"] == op and "est_pe_us_per_call" in t:
                if est_us_total is None:
                    est_us_total = 0.0
                est_us_total += t["est_pe_us_per_call"]
        gap = None
        if est_us_total and est_us_total > 0:
            gap = agg["us"] / est_us_total
        roi = promote_roi_label(op, wall_ms, pct)
        candidates.append((op, agg, wall_ms, pct, est_us_total, gap, roi))
    candidates.sort(key=lambda c: -c[2])  # by wall_ms desc
    for op, agg, wall_ms, pct, est_us_total, gap, roi in candidates[:15]:
        est_str = f"{est_us_total:.1f}" if est_us_total else "?"
        gap_str = f"{gap:.0f}x" if gap else "?"
        op_label = op
        if agg["ort_op_types"]:
            ort_types = ",".join(sorted(agg["ort_op_types"]))[:14]
            op_label = f"{op}({ort_types})"[:22]
        print(f"{op_label:<22s} {agg['count']:>5d} {wall_ms:>9.2f}ms "
              f"{pct:>5.1f}% {est_str:>10s} {gap_str:>10s} {roi:>6s}")
    print()

    if args.report:
        rpt = {
            "build_dir": str(build_dir),
            "host_only": bool(args.host_only),
            "total_us": total_us,
            "by_path": {k: {"count": v["count"], "us": v["us"]}
                        for k, v in by_path.items()},
            "by_op": {op: {"count": agg["count"], "us": agg["us"],
                            "paths": dict(agg["paths"]),
                            "ort_op_types": sorted(agg["ort_op_types"])}
                       for op, agg in by_op.items()},
            "by_op_pe": {op: {"count": pe["count"],
                                "cycles_total": pe["cycles_total"],
                                "cycles_max": pe["cycles_max"],
                                "cycles_min": pe["cycles_min"]}
                          for op, pe in by_op_pe.items()},
            "candidates": [
                {"op": op, "count": agg["count"], "wall_ms": wall_ms,
                 "pct_total": pct, "est_pe_us_total": est_us_total,
                 "gap_x": gap, "roi": roi,
                 "ort_op_types": sorted(agg["ort_op_types"])}
                for op, agg, wall_ms, pct, est_us_total, gap, roi in candidates
            ],
            "steps": timings,
        }
        args.report.write_text(json.dumps(rpt, indent=2), encoding="utf-8")
        print(f"wrote profile report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

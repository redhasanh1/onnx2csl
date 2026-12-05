"""Aggregate v1.30 profile JSONs across all profiled models and rank
ops by potential on-PE-kernel ROI. The output is a one-page "what to
build next" reference for v1.30+ kernel work.

Reads `benchmarks/profile_*.json` (the JSON output of
`tools/profile_run.py --report ...`) and emits a sorted list of the
highest-impact ops to promote.

Ranking: total wall time across all profiled models, weighted by the
"roi" label profile_run already computed (high/medium/low based on
op type + percentage).

Usage:
    python tools/promote_candidates.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

ROI_WEIGHTS = {"high": 1.0, "medium": 0.5, "low": 0.1}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--profiles-dir", default="benchmarks", type=Path,
                   help="Directory containing profile_*.json files")
    p.add_argument("--top", type=int, default=10,
                   help="Show top N candidates")
    p.add_argument("--out", type=Path, default=None,
                   help="Optional JSON output path")
    args = p.parse_args()

    pdir = REPO_ROOT / args.profiles_dir if not args.profiles_dir.is_absolute() else args.profiles_dir
    profiles = sorted(pdir.glob("profile_*.json"))
    if not profiles:
        print(f"no profile_*.json files in {pdir}", file=sys.stderr)
        return 1

    # Aggregate per op across models.
    by_op: dict[str, dict] = defaultdict(
        lambda: {"appearances": 0, "total_wall_ms": 0.0, "models": [],
                 "total_count": 0, "rois": [],
                 "best_gap_x": None, "ort_op_types": set()})
    for p_path in profiles:
        d = json.loads(p_path.read_text())
        model_name = d["build_dir"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        for cand in d.get("candidates", []):
            op = cand["op"]
            agg = by_op[op]
            agg["appearances"] += 1
            agg["total_wall_ms"] += float(cand["wall_ms"])
            agg["models"].append(model_name)
            agg["total_count"] += int(cand["count"])
            agg["rois"].append(cand["roi"])
            if cand.get("gap_x") is not None:
                gap = float(cand["gap_x"])
                if agg["best_gap_x"] is None or gap > agg["best_gap_x"]:
                    agg["best_gap_x"] = gap
            for t in cand.get("ort_op_types", []) or []:
                agg["ort_op_types"].add(t)

    # Score: total wall × max(roi weight observed).
    scored = []
    for op, agg in by_op.items():
        max_roi_weight = max(ROI_WEIGHTS.get(r, 0.1) for r in agg["rois"])
        score = agg["total_wall_ms"] * max_roi_weight
        scored.append((op, agg, score))
    scored.sort(key=lambda x: -x[2])

    print()
    print("=" * 78)
    print(f"Promote-candidate ranking across {len(profiles)} profiled models")
    print("=" * 78)
    print(f"profiles: {[p.name for p in profiles]}")
    print()
    print(f"{'rank':>4s} {'op':<22s} {'models':>6s} {'total_ms':>10s} "
          f"{'count':>6s} {'best_gap':>10s} {'roi':>6s}")
    print("-" * 78)
    for i, (op, agg, score) in enumerate(scored[:args.top], start=1):
        gap_str = f"{agg['best_gap_x']:.0f}x" if agg["best_gap_x"] else "?"
        roi_str = max(agg["rois"], key=lambda r: ROI_WEIGHTS.get(r, 0.1))
        op_label = op
        if agg["ort_op_types"]:
            ort_types = ",".join(sorted(agg["ort_op_types"]))[:14]
            op_label = f"{op}({ort_types})"[:22]
        print(f"{i:>4d} {op_label:<22s} {agg['appearances']:>6d} "
              f"{agg['total_wall_ms']:>9.1f}ms {agg['total_count']:>6d} "
              f"{gap_str:>10s} {roi_str:>6s}")
    print()
    print("Notes:")
    print("  - 'models' = how many profiled models contain this op")
    print("  - 'best_gap' = highest measured wall_ms / projected_pe_us across runs")
    print("  - 'roi' = profile_run's heuristic; high = transcendental + >5% wall")
    print()

    if args.out:
        rpt = {
            "profiles": [str(p) for p in profiles],
            "ranked": [
                {"op": op, "appearances": agg["appearances"],
                 "total_wall_ms": agg["total_wall_ms"],
                 "total_count": agg["total_count"],
                 "best_gap_x": agg["best_gap_x"],
                 "rois": agg["rois"],
                 "ort_op_types": sorted(agg["ort_op_types"]),
                 "score": score}
                for op, agg, score in scored
            ],
        }
        args.out.write_text(json.dumps(rpt, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

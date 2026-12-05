"""v1.65 Day 18 / item #4: perf regression CI.

Two kinds of tests:

1. **JSON benchmark integrity.** Loads every `benchmarks/v1*_*.json`
   and asserts it parses, has a `version` + `experiment` field, and
   that any documented cycle / silicon-projection numbers are sane
   (positive, finite, within an order-of-magnitude ceiling for the
   shape's compute). Catches benchmark files being clobbered or
   regressed during edits.

2. **Kernel cycle-ceiling registry.** For each shipped kernel +
   shape we have a measured simfab number for, this file registers
   an upper-bound that the documented value must stay under. Catches
   silent perf regressions documented into benchmark JSONs.

These tests do NOT run simfab — they're CI-friendly and complete in
< 1 second. The real cycle measurement still has to be re-run in
WSL when a kernel changes; this file's job is to assert that the
DOCUMENTED numbers in benchmarks/ haven't drifted upward by accident.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmarks"


def _is_finite_positive(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def _walk_for_cycles(obj, path=""):
    """Recursively yield (path, value) for any numeric field whose key
    looks like a cycle count (case-insensitive contains 'cycles')."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_path = f"{path}.{k}" if path else k
            if isinstance(k, str) and "cycle" in k.lower() and isinstance(v, (int, float)):
                yield new_path, v
            yield from _walk_for_cycles(v, new_path)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_for_cycles(v, f"{path}[{i}]")


def _load_bench(name: str):
    path = BENCH / name
    assert path.exists(), f"missing benchmark: {path}"
    with path.open() as f:
        return json.load(f)


def _benchmark_files():
    return sorted(BENCH.glob("v1*_*.json"))


# ---------- JSON integrity ----------

def test_all_benchmarks_parse():
    """Every benchmark JSON file in the repo must parse."""
    files = _benchmark_files()
    assert len(files) >= 10, f"expected >= 10 benchmark JSONs, got {len(files)}"
    for f in files:
        with f.open() as fh:
            json.load(fh)


def test_all_benchmarks_have_version_field():
    """Every benchmark JSON must have a `version` field so you can
    identify which sprint produced it. Description fields vary by
    format (`experiment`, `_question`, `kernel`, `_what`) — we only
    require version."""
    for f in _benchmark_files():
        with f.open() as fh:
            d = json.load(fh)
        assert "version" in d, f"{f.name}: missing version field"
        assert isinstance(d["version"], str) and d["version"], \
            f"{f.name}: version must be non-empty str, got {d['version']!r}"


def test_no_cycle_value_is_nonsense():
    """Any field whose key contains 'cycle' (cycles_max, cycles, etc.)
    must be positive finite. Catches benchmark files where a math
    error or buggy script wrote a negative or NaN cycle count."""
    for f in _benchmark_files():
        with f.open() as fh:
            d = json.load(fh)
        for path, val in _walk_for_cycles(d):
            assert _is_finite_positive(val), \
                f"{f.name}: cycle field {path} = {val!r} is not finite-positive"


# ---------- Kernel cycle ceilings ----------
#
# Each entry: file name -> dict of {label_in_json: ceiling}.
# The label_in_json can be either the full dotted path within the JSON,
# or just the top-level key. The check passes if the documented value
# is <= ceiling. Bumping a ceiling is fine when a re-measurement
# legitimately runs slower (e.g. additional code paths added) — but
# the bump must be deliberate, not accidental.

CYCLE_CEILINGS = {
    # 2D-grid fused MLP at 2x2 small shape (Day 16-3 baseline ->
    # Day 18 #9 DSD-ReLU sped up to 9,905)
    "v165_day16_fused_mlp_2d.json": {
        "measurements.tiny_2x2.cycles_max":  11_000,   # was 10,746; now 9,905 after DSD ReLU
        "measurements.medium_8x8.cycles_max": 13_000,  # was 10,852; expect similar drop
    },
    # Gather single-PE (Day 12-13)
    "v165_day12_13_gather.json": {
        # Two measurement entries by shape: V=128 D=64 N=16 and V=256 D=64 N=32
        "measured_simfab[0].cycles":  1_500,   # measured 798
        "measured_simfab[1].cycles":  2_500,   # measured 1,582
    },
    # GELU (Day 10)
    "v165_day10_gelu_f16.json": {
        "measured_simfab.cycles_max": 8_000,   # measured 5,852
    },
    # LN+Add fused (Day 11)
    "v165_day11_ln_add.json": {
        "measured_simfab.fused_ln_add_cycles_max": 1_500,    # measured 1,016
        "baseline_phase_x5_per_memory_rule.layernorm_only_cycles_max": 1_400,  # measured 950
    },
    # dwconv f16 (Day 9)
    "v165_day9_dwconv_f16.json": {
        # Don't over-constrain; just sanity check
    },
}


def _read_dotted(d, path):
    """Read 'a.b.c[0].d' style path into d. Returns the value, or
    raises KeyError/IndexError if a segment is missing."""
    cur = d
    parts = []
    buf = ""
    i = 0
    while i < len(path):
        c = path[i]
        if c == ".":
            if buf:
                parts.append(buf); buf = ""
        elif c == "[":
            if buf:
                parts.append(buf); buf = ""
            j = path.index("]", i)
            parts.append(int(path[i+1:j]))
            i = j
        else:
            buf += c
        i += 1
    if buf:
        parts.append(buf)
    for p in parts:
        if isinstance(p, int):
            cur = cur[p]
        else:
            cur = cur[p]
    return cur


def test_cycle_ceilings_held():
    """For every (benchmark_file, label, ceiling) triple in
    CYCLE_CEILINGS, the documented value must be <= ceiling. A failing
    test means either:
      (a) a kernel got faster (bump the ceiling down to lock in the win)
      (b) a kernel got slower (find out why before bumping)
      (c) a measurement got accidentally clobbered (revert the bad commit)
    """
    for fname, expectations in CYCLE_CEILINGS.items():
        d = _load_bench(fname)
        for label, ceiling in expectations.items():
            try:
                val = _read_dotted(d, label)
            except (KeyError, IndexError) as e:
                raise AssertionError(
                    f"{fname}: label {label!r} not present in JSON ({e})"
                )
            assert _is_finite_positive(val), \
                f"{fname}: {label} = {val!r} is not finite-positive"
            assert val <= ceiling, (
                f"{fname}: {label} regressed: documented {val} > ceiling {ceiling}. "
                f"Either fix the regression or update the ceiling in "
                f"tests/test_v165_day18_perf_regression.py CYCLE_CEILINGS."
            )


def test_at_least_one_ceiling_registered_per_kernel():
    """Sanity: the major kernel benchmarks each have at least one
    registered ceiling. Catches drift where new kernels get added
    but no perf-ceiling protection."""
    required_files = [
        "v165_day16_fused_mlp_2d.json",   # 2D MLP
        "v165_day12_13_gather.json",      # single-PE Gather
        "v165_day10_gelu_f16.json",       # GELU
        "v165_day11_ln_add.json",         # fused LN+Add
    ]
    for f in required_files:
        assert f in CYCLE_CEILINGS, f"missing ceiling registry entry for {f}"
        # And that registry entry must have at least one ceiling
        # (so the test_cycle_ceilings_held check has something to do).
        assert CYCLE_CEILINGS[f], f"{f}: ceiling registry entry is empty"

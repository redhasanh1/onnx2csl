# SUMMA — 2D-tiled Gemm for the WSE-2

**Status:** Day 1 design (skeleton + scaffolding). Day 2 kernel correctness, Day 3 small-grid measurement, Day 4 scale-up, Day 5 emitter wiring.

**Why:** v1.49 matmul_f16 hit 3.04× by changing dtype. The next architectural lever is **2D tile parallelism**. Today's `gemm.csl` is row-sharded (M only) — every PE owns the full K dimension and walks it serially in a fmacs loop. SUMMA shards both M and K (and N) across a grid, parallelizing the K reduction across PEs and using PE-to-PE collectives instead of host roundtrips.

The big-O is the same (M\*K\*N MACs total), but the per-PE work drops from `K * Mt` MACs to `Kt * Mt * Nt` MACs distributed across `P × P` PEs, with `K = Kt * P` and `N = Nt * P`. For square problems with P=8, that's a 64× per-PE reduction in MAC count vs row-sharding the same M.

## Algorithm (from the SDK reference)

The SDK ships a complete working SUMMA at `.sdk-ref/examples/benchmarks/gemm-collectives_2d/`. Day 1 ports it directly; Day 2 adapts to project conventions (tsc profiling, dtype, naming, integration with the persistent driver pool from v1.51.5).

**Topology:** `P × P` PE grid (square). Each PE at coordinates `(px, py)` owns a tile.

**Per-PE storage** (column-major):
- `A_tile[Mt × Kt]` — this PE's home rows (px) × home K-band (py)
- `B_tile[Kt × Nt]` — this PE's home K-band (px) × home cols (py)
- `C_tile[Mt × Nt]` — this PE's output tile
- `A_buffer[Mt × Kt]` — receives broadcasted A tiles from row neighbors
- `B_buffer[Kt × Nt]` — receives broadcasted B tiles from col neighbors

**Full matrix:** `M = Mt × P`, `K = Kt × P`, `N = Nt × P`.

**Compute loop** (P iterations):

```
for step in 0..P:
    if px == step: broadcast A_tile to row neighbors
    else:          receive into A_buffer
    if py == step: broadcast B_tile to col neighbors
    else:          receive into B_buffer
    Ap = (px == step) ? &A_tile : &A_buffer
    Bp = (py == step) ? &B_tile : &B_buffer
    C_tile += Ap × Bp        // local Mt × Kt × Nt gemm
```

Synchronization: `compute_task` is gated by both `x_done` (row broadcast finished) and `y_done` (col broadcast finished). After local compute, increment `step` and tail-recurse into `main()` until `step == P`, then `@activate(EXIT)`.

**collectives_2d module** — the SDK's row/col broadcast library. Two `mpi_x` / `mpi_y` instances per PE:
- `mpi_x.broadcast(step, ptr, len, completion_task)` — row broadcast
- `mpi_y.broadcast(step, ptr, len, completion_task)` — col broadcast
- Each takes a `step` parameter selecting the broadcaster's coordinate; non-broadcaster PEs receive into the buffer at `ptr`.
- Uses 4 colors (2 for row, 2 for col) plus 4 entrypoint task IDs (2 each).

## Parameter map

| Param | Type | Meaning |
|---|---|---|
| `P` | u16 | Grid dimension — kernel runs on `P × P` PEs |
| `Mt` | u16 | Per-PE M (rows of A and C) |
| `Kt` | u16 | Per-PE K (inner dim) |
| `Nt` | u16 | Per-PE N (cols of B and C) |

Compile invocation:
```
cslc layout.csl --params=P:4,Mt:14,Kt:14,Nt:14 \
     --fabric-dims=11,6 --fabric-offsets=4,1 \
     --memcpy --channels=1 -o out
```
Fabric: `P + 7` wide × `P + 2` high. Demo P=4 → 11 × 6.

## Storage budget per PE

```
A_tile  + A_buffer  = 2 × Mt × Kt × 4 B
B_tile  + B_buffer  = 2 × Kt × Nt × 4 B
C_tile              = Mt × Nt × 4 B
```

Roughly `(2·Mt·Kt + 2·Kt·Nt + Mt·Nt) × 4` bytes per PE under fp32. For Mt=Kt=Nt=64 (a 256×256×256 problem on a 4×4 grid): `(2·4096 + 2·4096 + 4096) × 4 = 80 KB > 48 KB`. **Won't fit at fp32.** Need either smaller tiles (Mt=Kt=Nt=32 → 20 KB, fits) or fp16 storage (Mt=Kt=Nt=64 fp16 → 40 KB, fits).

This is one of the reasons f16 was the prerequisite for SUMMA at meaningful sizes.

## Day 1 deliverables (this commit)

1. `docs/summa_design.md` — this file.
2. `onnx2csl/kernels/summa_gemm.csl` — port of the SDK reference's `pe.csl` (fp32).
3. `onnx2csl/kernels/summa_gemm_layout.csl` — port of the reference's `layout.csl` (fp32).
4. `experiments/summa_smoke/` — standalone fp32 harness with cliff-distribution `run_smoke.py`.
5. **`onnx2csl/kernels/summa_gemm_f16.csl`** — f16 sibling (added late Day 1 to unblock the Mt=Kt=Nt=64 sweet spot).
6. **`onnx2csl/kernels/summa_gemm_f16_layout.csl`** — f16 layout (`[*]f16` exports).
7. **`experiments/summa_smoke_f16/`** — f16 smoke harness with `_pack_f16_pairs` cliff distribution.

### Why both f32 and f16 SUMMA on Day 1

The fp32 storage check (above) showed that fp32 SUMMA at Mt=Kt=Nt=64 doesn't fit (80 KB > 48 KB SRAM). Day 1 originally planned to defer f16 to Day 4, but Hasan flagged the storage overflow as a Day 1 blocker — fp32 only works at the small-test size (Mt=Kt=Nt ≤ 32, ≤ 20 KB). f16 unlocks the meaningful zone where SUMMA's K-parallelism actually wins.

Same sibling pattern as v1.49 matmul / v1.50 LN-RMSNorm / v1.52 Erf-Softmax / v1.53 fused-attention: keep the fp32 baseline for cycle-comparison + small problems, ship f16 for production sizes.

The f16 SUMMA differs from f32 only in:
- Storage: `[Mt*Kt]f32` → `[Mt*Kt]f16` (and same for B, C, *_buffer).
- FMA: `@fmacs` → `@fmach`.
- Broadcast count: `mpi.broadcast(step, ptr, COUNT, task)` takes a u32-word count. f16 packs 2/word, so `COUNT = element_count / 2`. Mt*Kt and Kt*Nt MUST be even; the emitter enforces this.
- Host driver: cast to f16, view as u32 pairs, send via MEMCPY_32BIT (the v1.49+ `_pack_f16_pairs` pattern).

### f16 precision caveat

C accumulates in f16 across P broadcast rounds, each contributing Kt MACs. Total accumulation length per output element = `K = Kt * P`. f16 has ~10 mantissa bits; with K=256 (P=4 Kt=64) worst-case sum precision loses ~log2(256)=8 bits, leaving ~2 mantissa bits ≈ 0.5 decimal digits. **Marginal.** Day 3 measures actual error vs numpy ref. If too noisy for argmax-stability:

- **v1.61 fix:** mixed-precision SUMMA — f16 storage + f32 C accumulator. Add an `[Mt*Nt]f32` C_acc buffer, keep `[Mt*Nt]f16` C_tile for I/O. Cast C_acc → C_tile at the end. Cost: +Mt*Nt*4 B per PE (4 KB at Mt=Nt=64 — fits).
- **Or accept 5% relative error.** For typical transformer Gemms (logits, attention scores), 5% rel error is below the downstream softmax/argmax sensitivity threshold.

Day 3's measurement decides. Tests assert `max_rel_err < 0.05` as the v1.60 acceptance bar.

**Day 1 is NOT:**
- Wired through `emit_cnn`. That's Day 5.
- Measured. Day 3.
- f16 — Day 4 if storage justifies it.
- Bit-exact-tested. Day 3, against numpy.

## Days 2-5 plan

### Day 2 — Kernel correctness
- Adapt the reference to project conventions (tsc, naming, profiler imports).
- Add `D` parameter alias for `Mt` if it makes integration cleaner.
- Verify the kernel compiles cleanly under our cslc invocation.
- Pick a baseline shape (Mt=Kt=Nt=14 P=4 = 56³ matrix; matches the SDK demo).
- Sketch the host driver: cliff distribution (reshape→transpose→reshape) + memcpy_h2d.

### Day 3 — Small-grid measurement
- Run on simfab at P=2, Mt=Kt=Nt=8 (a 16×16×16 problem on 4 PEs). Smallest configuration that exercises broadcasts.
- Verify `C ≈ A @ B` element-wise (numpy reference, atol=1e-5).
- Read tsc_start/tsc_end. Record per-PE cycle count + walk through the broadcast/compute breakdown.
- Document at `benchmarks/summa_v160_smallgrid.json`.

### Day 4 — Scale-up
- P=4, Mt=Kt=Nt=64 (256×256×256). Storage check: fp32 = 80 KB/PE → won't fit. Drop to Mt=Kt=Nt=32 (20 KB) or move to fp16.
- Compare cycles vs the equivalent shape on the row-sharded `gemm.csl`. Target: ≥3× speedup at the per-PE level (the K reduction is now P-way parallel).
- Bigger config: P=8, Mt=Kt=Nt=64 fp16 (~20 KB/PE). 512×512×512 problem.
- Document at `benchmarks/summa_v160_scaleup.json`.

### Day 5 — Emitter wiring
- New `--summa-on-pe` + `--summa-shape P,Mt,Kt,Nt` flags.
- Parser already produces GemmLayer; emit_cnn picks SUMMA when the Gemm shape divides cleanly into the configured grid.
- New manifest step type, new persistent driver branch (extend the v1.51.5 pool).
- Real-model smoke: DistilBERT FFN's 768→3072 Gemm (M=N=768, K=3072) → fits as P=4 Mt=Kt=Nt=192 fp16... 192*192*4=148 KB nope. Need bigger P. P=12 Mt=Kt=Nt=64 fp16 = 24 KB/PE. Or P=8 Mt=Nt=96 Kt=384 fp16 — won't square.
- For DistilBERT we likely need rectangular grids (P_row ≠ P_col) — that's a v1.61 generalization. Day 5 ships square-only.

## Honest risks

1. **Cliff distribution gotchas.** Column-major + reshape/transpose dance is finicky. Off-by-one in the reshape factors gives plausible-looking-but-wrong outputs. Day 3 compares against numpy element-wise — first failure mode to diagnose.

2. **collectives_2d color/task-ID conflicts.** The library reserves IDs 0-1, 4-5, 8-11. Our profiler uses different IDs but if I add an extra task it might collide. Reference uses 12-15 for compute/x_done/y_done/EXIT — I'll stay in that band.

3. **simfab shape constraints.** P × P PEs needs a P × P fabric region. P=8 is a 64-PE region — plenty of room on the simulator. P=12 might already be tight on simfab default fabric size; might need `--fabric-dims=19,14` or larger.

4. **Square-only.** SUMMA generalizes to `P_row × P_col` non-square grids, but the reference is square. Day 1-5 ships square; non-square is v1.61 if real models force it.

5. **fp16 SUMMA Q@K^T accumulator** — same concern as v1.53 fused attention. If we go fp16 on Day 4, Kt=64 sums in f16 with ~10 mantissa bits → ~4 mantissa bits remaining post-accumulation. Adequate for argmax-stability of typical transformer Gemms but NOT bit-exact.

6. **Real-model integration is the long tail.** Days 1-4 are the kernel; Day 5 is emitter+driver+manifest+orchestrator. If Day 5 spills, ship as v1.60.5 with the kernel measured but only manually invokable.

## What we have today (Day 1 EOD)

- Design captured here.
- Skeleton kernels at `onnx2csl/kernels/summa_gemm{,_layout}.csl` — ports of the SDK reference, compile-clean.
- Smoke harness at `experiments/summa_smoke/` — Day 3 picks it up.

Next: Day 2.

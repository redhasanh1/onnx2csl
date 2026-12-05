# v1.62 Day 3: rectangular SUMMA algorithm — three options, recommended pick

## State at end of Day 2

- `summa_gemm_f16_rect.csl` compiles at any (P_row, P_col).
- It produces **mathematically correct output ONLY when P_row == P_col**.
- At P_row != P_col, the kernel's `N_STEPS = min(P_row, P_col)` outer
  loop sums only `min` K-blocks. A has `P_col` K-blocks (sharded along
  X) and B has `P_row` K-blocks (sharded along Y). At rectangular
  configs these K-shards don't align — the result is a partial sum
  with the wrong number of terms.
- The Day 2 harness has `--allow-square-only` so a sweep can't
  accidentally claim correctness at a broken config.

## What we need

DistilBERT FFN-up is **M=3072, K=768, N=batch_seq** (typically 128).
v1.60 square SUMMA can't run this — it'd need P*Mt = 3072 AND P*Kt =
768 AND P*Nt = 128 simultaneously, which constrains P to common
divisors of all three (gcd(3072, 768, 128) = 128, so P=128 with
Mt=24, Kt=6, Nt=1). 16,384 PEs for ONE Gemm, and Kt=6 wastes most
of the per-PE compute budget.

A rectangular grid (e.g. P_col=16 for M, P_row=12 for K) tiles this
shape better: P_col*Mt = 3072 -> Mt=192, P_row*Kt = 768 -> Kt=64,
plus an Nt axis for the N=128 batch dim. 192 PEs total per layer.

## The three options

### Option A: K shards along ONE axis only; other axis REPLICATES

Pick the convention that K shards along (say) X. Then:
- A: M on Y (`Mt = M/P_row`), K on X (`Kt = K/P_col`)
- B: K on X (`Kt = K/P_col`), N on Y (`Nt = N/P_row`)
- Outer loop: `P_col` steps
- At step s: mpi_x.broadcast A from x=s, mpi_x.broadcast B from x=s
  - PE (Px, Py) gets A_full[Py*Mt:..., s*Kt:...]
  - PE (Px, Py) gets B_full[s*Kt:..., Py*Nt:...]
  - Both depend on Py only — same data for all Px in same Py row

The Px dimension does NOT distinguish per-PE outputs in this scheme.
Px PEs in the same Py row all compute the **same** C_tile.
**Wasteful** — Px serves no compute purpose; it's pure replication.

**Verdict:** simple but the "other axis replicates" loses the SUMMA
M/N parallelism benefit. Not really an extension; just runs P_col
sequential outer steps with P_row-wide replication.

### Option B: independent Kt_A and Kt_B; LCM-step outer loop

K_block size Kt' = K / LCM(P_row, P_col). Each PE holds:
- `LCM/P_col` K-blocks of A (each block is `Mt × Kt'`)
- `LCM/P_row` K-blocks of B (each block is `Kt' × Nt`)

Outer loop has **LCM(P_row, P_col)** iterations. At iteration i:
- A's K-block i is at PE column `i mod P_col`
- B's K-block i is at PE row `i mod P_row`
- Both broadcasts happen on their respective axes from those sources

**Per-PE storage example (DistilBERT FFN-up P_row=12 P_col=16):**
LCM(12, 16) = 48. Kt' = 768/48 = 16. Per PE:
- 48/16 = 3 K-blocks of A, each Mt × Kt' = 192 × 16 = 3072 f16 = 6 KB
- 48/12 = 4 K-blocks of B, each Kt' × Nt. At Nt=8 (N=128 / P_row=12...
  doesn't divide cleanly. Adjust: P_row=8 N=128 -> Nt=16. LCM(8, 16)=16):
  - Pick P_row=8 P_col=16 -> LCM=16 -> Kt' = 768/16 = 48
  - A blocks per PE: 16/16 = 1 (Mt × Kt' = 384 × 48 = 36 KB)
  - B blocks per PE: 16/8 = 2 (each Kt' × Nt = 48 × 16 = 1.5 KB, x2 = 3 KB)
  - C tile: Mt × Nt = 384 × 16 = 12 KB
  - Total: 36 + 3 + 12 = 51 KB -> OVER 47 KB budget

  Smaller: P_row=16 P_col=24 -> LCM=48 -> Kt'=16. Mt = 3072/24 = 128.
  Nt = 128/16 = 8.
  - A blocks per PE: 48/24 = 2 (Mt × Kt' × 2 = 128 × 16 × 2 = 8 KB)
  - B blocks per PE: 48/16 = 3 (Kt' × Nt × 3 = 16 × 8 × 3 = 0.75 KB)
  - C tile: Mt × Nt = 128 × 8 = 2 KB
  - Total: ~11 KB / 47 KB -> fits. 384 PEs.

**Verdict:** most rigorous; handles arbitrary (P_row, P_col) where
LCM-based partitioning is desired. Substantial kernel rewrite
(outer loop over `i`, inner mod arithmetic for block indices,
multiple K-blocks per PE).

### Option C: constrain to P_row | P_col (one divides the other)

If P_row | P_col (say P_row divides P_col), then LCM = P_col.
- A: K on X with P_col chunks; each PE has 1 K-block of A
- B: K on Y with P_row chunks; each PE has (P_col/P_row) K-blocks of B
  (the bigger axis covers more K-blocks per PE)

Outer loop: P_col steps. At step s:
- mpi_x.broadcast A from x=s: source (s, py) — A's K-block s
- mpi_y.broadcast B from y=(s div (P_col/P_row)): source (px, s/r) —
  - That PE holds (P_col/P_row) consecutive K-blocks of B
  - Sub-select the (s mod (P_col/P_row))-th block from the local set

**Per-PE storage example (P_row=8 P_col=16 -> ratio 2):**
- Mt = 3072/8 = 384, Kt = 768/16 = 48, Nt = 128/16 = 8
- A: 1 K-block: Mt × Kt = 384 × 48 = 36 KB
- B: 2 K-blocks: 2 × Kt × Nt = 2 × 48 × 8 = 768 B
- C: Mt × Nt = 384 × 8 = 6 KB
- Total: ~43 KB / 47 KB -> fits TIGHT (just under budget)

For Mt to fit comfortably: P_row=16 P_col=16 (square, already works)
OR P_row=4 P_col=16 (4 | 16):
- Mt = 3072/4 = 768 -> A block 768*48 = 72 KB -> OVER
- Need P_row >= 8 OR pick another factor.

For FFN-down M=768 K=3072 (transposed):
- P_row=8 P_col=16: Mt=96, Kt=3072/16=192, Nt=128/16=8
- A: 96*192*2 = 36 KB
- B: 2 × 192 × 8 = 3 KB
- C: 96 × 8 = 0.75 KB
- Total ~40 KB / 47 KB -> fits

**Verdict:** simpler than B; covers DistilBERT shapes if we pick
P_row | P_col carefully. Less flexibility (some grid configs forbidden)
but the kernel modification is smaller.

## Recommendation

**Option C for first commit; Option B as v1.63 follow-up.**

Rationale:
- Option C is the smallest kernel diff from Day 1 (existing P broadcast
  pattern + a B-side sub-block selector based on s mod ratio)
- Covers DistilBERT FFN-up AND FFN-down at the P_row=8, P_col=16 grid
- LCM-based Option B is the right end state but is a larger rewrite
  with multiple K-blocks per PE — more risk
- Option A is rejected (lossy: replication, doesn't extend SUMMA's
  parallelism benefit)

## Constraints for Option C implementation

- Require `P_col % P_row == 0` (P_row divides P_col); flip axes if
  the user passes the inverse
- Outer loop: P_col steps
- Each PE holds 1 A-tile (Mt × Kt) + R B-tiles (Kt × Nt each) where
  R = P_col / P_row
- B storage: `[R][Kt][Nt]` f16 in row-major or whatever the inner
  walk wants
- At step s:
  - Ap from broadcast of A_tile at (s, py)
  - Bp from local B_tiles[s mod R] (NO y-broadcast needed at every step;
    instead, broadcast once per group of R steps from y=s/R)
- Per-PE storage: `(2*Mt*Kt + 2*R*Kt*Nt + Mt*Nt) * 2` bytes — note
  the `R` factor on B (doesn't shrink with bigger P_col)

## Open questions for Hasan

1. **Option C vs B**: ship the constrained version first (C), or invest
   the extra week to get the fully general LCM-stepping (B)?
2. **Grid auto-pick**: emitter should auto-pick (P_row, P_col) given
   (M, K, N, per-PE budget). What's the search strategy? Greedy
   (maximize P_col*P_row total PEs, subject to budget) or
   shape-aware (favor P_col >= P_row for fat K)?
3. **Naming**: keep the file as `summa_gemm_f16_rect.csl` (current),
   or split into `_rect_optC.csl` if we want both options coexisting?
   Recommendation: replace the current file's algorithm in place;
   Day 1's compile-only kernel had a known-wrong body.

## Next commit (when approved)

`v1.62 Day 4`: implement Option C in the existing
`summa_gemm_f16_rect.csl` file. New host cliff distribution that
packs R K-blocks of B per PE. Smoke test at P_row=2, P_col=4 grid
(R=2). Validate correctness vs numpy.

`v1.62 Day 5+`: DistilBERT-shape emit + measurement (was the original
plan; on hold until algorithm correctness is in).

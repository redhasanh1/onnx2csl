# On-PE attention fusion: blocked on `@exp` (CSL 2.10.0)

## Verdict

**Bit-exact on-PE softmax is not buildable in CSL 2.10.0.** Softmax
requires an exponential, and CSL exposes no transcendental compute
primitives. The fused-attention plan therefore loses bit-exactness vs
ORT — a step back from the v1.x correctness story.

## Method

I wrote a 4-line CSL kernel for each candidate transcendental builtin
and ran cslc. I also exhaustively searched the SDK 2.10.0 reference
examples (`.sdk-ref/examples/`) for any usage of these names.

## Results

**Math primitives that DO exist in CSL 2.10.0:**

| Primitive             | Source                                                              |
|-----------------------|---------------------------------------------------------------------|
| `math.sqrt_f32(x)`    | tutorials/topic-02-libraries/pe_program.csl, cholesky/pe.csl, ...   |
| `math.invsqrt_f32(x)` | benchmarks/cholesky/pe.csl:90 — used for 1/sqrt in linear algebra   |
| `math.inv(x)`         | benchmarks/power-method/src/kernel.csl:137 — computes 1/x           |
| `math.abs(x)`         | <math> module                                                       |
| `math.NEGATIVE_INF_f32` | <math> module                                                     |
| `@fmaxs(&s, s, dsd)`  | benchmarks/25-pt-stencil/task.csl:463 — max-reduce DSD into scalar  |
| `@fadds(&s, s, dsd)`  | benchmarks/25-pt-stencil/task.csl:621 — sum-reduce DSD into scalar  |
| `@add16` (i16 add)    | <integer> module                                                    |

**Math primitives that DO NOT exist:**

| Primitive       | Compiler response                |
|-----------------|----------------------------------|
| `@exp`          | unknown builtin                  |
| `@fexp`/`@expf` | unknown builtin                  |
| `@log` / `@flog`| not found in any SDK example     |
| `@tanh`         | not found in any SDK example     |
| `@sigmoid`      | not found                        |
| `@erf`          | not found                        |
| `@pow`          | not found                        |

The `<math>` module's complete public surface is `abs`, `inv`,
`sqrt_f32`, `invsqrt_f32`, `NEGATIVE_INF_f32`. **No transcendentals.**

## What this means for fused attention

Standard scaled-dot-product attention is:

    scores = (Q @ K.T) / sqrt(d)
    attn   = softmax(scores, axis=-1)
    out    = attn @ V

Step-by-step on-PE feasibility:

| Step             | Math                                  | Buildable on-PE? |
|------------------|---------------------------------------|------------------|
| Q@K.T scale      | scalar `* invsqrt(d)`                 | YES (math.invsqrt_f32) |
| softmax max-sub  | `s - max(s)` per-row                  | YES (@fmaxs reduce) |
| softmax exp      | `exp(s - max(s))`                     | **NO** (no @exp) |
| softmax sum      | `sum(exp_values)`                     | YES (@fadds reduce) |
| softmax divide   | `exp_values * inv(sum)`               | YES (math.inv) |
| attn@V           | matmul                                | YES (existing GEMV pattern) |

The exp is the only blocker.

## Workarounds (each has a real cost)

### A. Polynomial / minimax-fit exp approximation

A degree-5 minimax fit gives ~1e-6 max relative error, costs ~10-15
multiplies + adds per element. For a [seq, seq] attention score matrix
at seq=128, that's 128*128 = 16K elements * 15 ops = 245K cycles per
attention layer just for the exp. Plus loses bit-exactness (~1e-6 vs
ORT's libm exp, which is ~1e-7). The transformer accuracy story goes
from "argmax-token-identical to ORT" to "approximate."

### B. LUT-based exp

256-entry lookup of 2^x with linear interpolation. Faster than
polynomial (~5 cycles/elem) but worse accuracy (~1e-3). Token argmax
will diverge from ORT for some inputs.

### C. Partial fusion (max-reduce + sum-reduce on-PE, exp on host)

Compute max on-PE, send max back to host, host computes
`exp(scores - max)`, sends back, on-PE computes sum-reduce + divide.
Saves one host roundtrip per attention layer but requires three.
Marginal.

### D. Wait for SDK that exposes hardware transcendentals

WSE-2 hardware *probably* has fast-exp (every modern accelerator does)
but it's not in the public CSL surface in 2.10.0. Same situation as
INT16: hardware exists, public SDK doesn't expose it.

## Decision

**Defer attention fusion.** The honest path forward without
transcendentals is partial fusion (option C), which is marginal. The
big wins (option A or hardware exp) either lose bit-exactness or
require an SDK update we don't have.

## What WAS shipped instead (v1.17 Phase 3a)

On-PE **LayerNorm** kernel — same architectural slot (per-token
operation that was previously host-numpy in transformers), uses only
math primitives that DO exist (sqrt + inv), bit-exact vs numpy
reference. 24 LayerNorm calls per DistilBERT inference (12 layers ×
2) become on-PE.

## Re-investigate when

- A future SDK release exposes `@exp` or a `<math>` `exp_f32` function
- We're given access to internal Cerebras builtins (e.g. via the
  developer program at ALCF / Cerebras direct)
- We're willing to ship a polynomial-approximate softmax with a
  documented accuracy delta vs ORT

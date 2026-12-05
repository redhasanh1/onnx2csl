# INT16 quantization feasibility — closed (CSL 2.10.0)

## Verdict

**The public Cerebras SDK 2.10.0 does NOT expose integer multiply or
multiply-accumulate primitives.** Quantized GEMM kernels using
hardware integer compute are not buildable on this SDK version.

## Method

For each candidate builtin name, write a 4-line CSL kernel that
tries to call it on three i16 DSDs and run cslc. If the compiler
accepts it (no "unknown builtin" error), the primitive exists.

## Results (all candidates rejected)

```
@imuls       : error: unknown builtin @imuls
@imadds      : error: unknown builtin @imadds
@imach       : error: unknown builtin @imach
@imulh       : error: unknown builtin @imulh
@imach16     : error: unknown builtin @imach16
@i16mul      : error: unknown builtin @i16mul
@i32mul      : error: unknown builtin @i32mul
@i16macs     : error: unknown builtin @i16macs
@intmul      : error: unknown builtin @intmul
```

## Cross-check vs SDK ref examples

Searched `.sdk-ref/examples/` exhaustively. Integer compute builtins
that DO exist:

- `@add16` — i16 addition (DSD or scalar)
- `@mov16` / `@mov32` — integer move

Integer compute builtins that DO NOT exist anywhere in SDK 2.10.0:

- Any integer multiply
- Any integer multiply-accumulate
- Any integer dot-product / fused inner-product

## What this means

The WSE-2 datasheet advertises INT16 hardware support but the
public CSL builtins surface in 2.10.0 are floating-point-only for
compute. INT16 compute, if available at all, would require an
internal-Cerebras code path not exposed to SDK users.

## Decision

Abandon the INT16 quantization track. The honest perf story for
public-SDK users is FP16 (already implemented and ~1.45–1.49×
faster than FP32 per the v1.16 baselines). Pivot to on-PE attention
fusion (Phase 3) where the perf win is in fusing multiple
floating-point ops into a single kernel, not in changing the dtype.

If we ever regain access to a SDK that exposes integer compute, the
quantization machinery (quantize-dequantize at parse time, store
int16 weights, upcast for compute) is mechanically straightforward
to add — but it's not a perf win without hardware integer MAC.

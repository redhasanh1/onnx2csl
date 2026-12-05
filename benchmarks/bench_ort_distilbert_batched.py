"""ORT baseline for DistilBERT batched inference.

Times B=1 (single inference, repeated N times sequentially) vs B=32
(one batched call). The CPU "batch" is logically the same work as 32
independent inferences, but a smart implementation can amortize
constants across the batch. We measure both honestly.

Output: per-sample effective times for B=1-loop vs B=32-batched, plus
the implied throughput (samples/sec).
"""
from __future__ import annotations
import argparse, json, statistics, time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path,
                   default=Path("public_models/distilbert_simp.onnx"))
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n-iters", type=int, default=20)
    p.add_argument("--out", type=str, default="benchmarks/ort_distilbert_batched.json")
    args = p.parse_args()

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(args.model), sess_options=sess_options,
                                providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()
    print(f"=== ORT DistilBERT batched ===")
    print(f"  model: {args.model}")
    for m in in_meta:
        print(f"  input '{m.name}': {m.shape} {m.type}")

    rng = np.random.RandomState(7)
    seq_len = args.seq_len
    B = args.batch
    N = args.n_iters

    # Build input dicts.
    def make_inputs(batch: int):
        out = {}
        for m in in_meta:
            # Use the model's declared dim names if present; substitute B/seq_len.
            shape = []
            for d in m.shape:
                if isinstance(d, int):
                    shape.append(d if d > 0 else 1)
                else:
                    # symbolic — assume batch then seq_len
                    if "batch" in str(d).lower() or len(shape) == 0:
                        shape.append(batch)
                    elif "seq" in str(d).lower() or "sequence" in str(d).lower():
                        shape.append(seq_len)
                    else:
                        shape.append(seq_len)
            arr = rng.randint(0, 30000, size=shape, dtype=np.int64)
            if "mask" in m.name.lower():
                arr = np.ones_like(arr)
            out[m.name] = arr
        return out

    # Warmup
    _ = sess.run(None, make_inputs(1))
    _ = sess.run(None, make_inputs(B))

    # B=1 sequential N iterations
    print(f"\n=== B=1 sequential x {N} iterations ===")
    inp1 = make_inputs(1)
    times_b1 = []
    for _ in range(N):
        t0 = time.perf_counter()
        sess.run(None, inp1)
        times_b1.append(time.perf_counter() - t0)
    b1_min = min(times_b1)
    b1_med = statistics.median(times_b1)
    b1_mean = statistics.mean(times_b1)
    print(f"  per-call min:    {b1_min*1000:7.3f} ms")
    print(f"  per-call median: {b1_med*1000:7.3f} ms")
    print(f"  per-call mean:   {b1_mean*1000:7.3f} ms")

    # B=32 batched
    print(f"\n=== B={B} batched x {N} iterations ===")
    inpB = make_inputs(B)
    times_bB = []
    for _ in range(N):
        t0 = time.perf_counter()
        sess.run(None, inpB)
        times_bB.append(time.perf_counter() - t0)
    bB_min = min(times_bB)
    bB_med = statistics.median(times_bB)
    bB_mean = statistics.mean(times_bB)
    print(f"  per-batch min:    {bB_min*1000:7.3f} ms")
    print(f"  per-batch median: {bB_med*1000:7.3f} ms")
    print(f"  per-sample (min): {bB_min*1000/B:7.3f} ms")

    # Sequential B=1 x B times — what naive batching would cost
    seq_total_min = b1_min * B
    seq_total_med = b1_med * B
    print(f"\n=== Comparison ===")
    print(f"  Sequential B=1 x {B}:  {seq_total_min*1000:7.2f} ms (min) / {seq_total_med*1000:7.2f} ms (median)")
    print(f"  Batched B={B}:         {bB_min*1000:7.2f} ms (min) / {bB_med*1000:7.2f} ms (median)")
    print(f"  Speedup (min):     {seq_total_min/bB_min:5.2f}x")
    print(f"  Speedup (median):  {seq_total_med/bB_med:5.2f}x")
    print(f"  Throughput @batched min: {B/bB_min:.0f} samples/sec")

    out = {
        "model": str(args.model),
        "seq_len": seq_len,
        "batch": B,
        "n_iters": N,
        "b1_min_ms": b1_min * 1000,
        "b1_median_ms": b1_med * 1000,
        "b1_mean_ms": b1_mean * 1000,
        "batched_min_ms": bB_min * 1000,
        "batched_median_ms": bB_med * 1000,
        "batched_mean_ms": bB_mean * 1000,
        "batched_per_sample_min_ms": bB_min * 1000 / B,
        "throughput_samples_per_sec_min": B / bB_min,
        "speedup_batch_vs_sequential_min": seq_total_min / bB_min,
        "speedup_batch_vs_sequential_median": seq_total_med / bB_med,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI entrypoint: `python -m onnx2csl model.onnx --output build/`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .emitter import emit
from .parser import parse


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="onnx2csl", description=__doc__)
    p.add_argument("model", type=Path, help="path to the input .onnx file")
    p.add_argument("-o", "--output", type=Path, default=Path("build"), help="output build directory")
    p.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32",
                   help="data type for kernel storage and ops (per-layer mode only)")
    p.add_argument("--pipelined", action="store_true",
                   help="emit a chained on-chip Gemm->ReLU->Gemm pipeline "
                        "(width=4 row sharding, no host roundtrip between layers). "
                        "Requires exactly 2 Gemm + 1 ReLU. Currently fp32 only.")
    p.add_argument("--cnn", action="store_true",
                   help="emit a per-layer build supporting Conv2d in addition to "
                        "Gemm/ReLU/Flatten. Uses host-side im2col + the existing "
                        "single-Gemm kernel for each Conv layer; multi-PE row "
                        "sharded for Gemm layers.")
    p.add_argument("--depthwise-on-pe", action="store_true",
                   help="(v1.16) emit on-PE CSL kernels for depthwise Conv "
                        "layers (one PE per channel). Default keeps depthwise "
                        "on the host (numpy).")
    p.add_argument("--layernorm-on-pe", action="store_true",
                   help="(v1.18) emit on-PE CSL kernels for LayerNorm layers "
                        "(one PE per token). Requires --layernorm-seq-len. "
                        "Falls back to host at runtime if seq_len mismatches.")
    p.add_argument("--layernorm-seq-len", type=str, default=None,
                   help="(v1.18) seq_len to pin LayerNorm-on-PE kernels to. "
                        "Required with --layernorm-on-pe. v1.20+ accepts a "
                        "comma-separated list (e.g. '8,16,32,64') to emit "
                        "multiple buckets; orchestrator dispatches to the "
                        "smallest bucket >= runtime seq_len.")
    p.add_argument("--erf-on-pe", action="store_true",
                   help="(v1.33) emit on-PE polynomial Erf kernels for every "
                        "Erf op in the model. The per-call cycle cost is "
                        "~14k cycles (~16us silicon) at the kernel tile shape "
                        "(see --erf-shape); orchestrator chunks larger "
                        "activations into tile-shaped slabs and runs the "
                        "kernel per slab. Falls back to scipy.special.erf "
                        "for the ragged tail (numel %% (N*D) != 0). "
                        "Requires --erf-shape.")
    p.add_argument("--erf-shape", type=str, default=None,
                   help="(v1.33) tile shape 'N,D' for the Erf kernel. N is "
                        "the PE column count (rows per tile), D is the "
                        "per-PE feature length. Total per-PE storage is "
                        "10*D*4 bytes; must fit in 48KB SRAM (so D <= ~1200). "
                        "Required with --erf-on-pe.")
    p.add_argument("--gelu-on-pe", action="store_true",
                   help="(v1.65 Day 10) emit on-PE polynomial GELU kernels "
                        "for every GELU op in the model. Per-call ~6.9us "
                        "silicon at D=64; max_abs_err ~1e-3 (under the 1e-2 "
                        "argmax-stable bar). Polynomial design range: x in "
                        "[-4, 4]. Kernel is fp16 I/O + f32 internal poly. "
                        "Falls back to host numpy GELU when shape[-1] != "
                        "kernel_D (ragged tail). Requires --gelu-shape and "
                        "--dtype fp16.")
    p.add_argument("--gelu-shape", type=str, default=None,
                   help="(v1.65 Day 10) tile shape 'N,D' for the GELU "
                        "kernel. N is the PE column count (rows per tile), "
                        "D is the per-PE feature length. D must be even "
                        "(u32-paired f16 transfer). Required with --gelu-on-pe.")
    p.add_argument("--softmax-on-pe", action="store_true",
                   help="(v1.35) emit on-PE polynomial Softmax kernels. "
                        "Algorithm: y = poly_exp(clamp(x - max(x), -K, 0)) / "
                        "sum(...). Per-call cost ~10us silicon at D=128, "
                        "~20us at D=256. Orchestrator chunks each "
                        "last-axis softmax into N-row tiles; non-last-axis "
                        "softmaxes fall through to scipy host. Falls back "
                        "to scipy when shape[-1] != kernel_D. "
                        "Requires --softmax-shape.")
    p.add_argument("--softmax-shape", type=str, default=None,
                   help="(v1.35) tile shape 'N,D' for the Softmax kernel. "
                        "N = rows per tile (PE count), D = softmax axis "
                        "length. Total per-PE storage is 14*D*4 bytes; "
                        "must fit in 48KB SRAM (so D <= 768). Required "
                        "with --softmax-on-pe.")
    p.add_argument("--matmul-on-pe", action="store_true",
                   help="(v1.40) emit on-PE dynamic MatMul kernels for "
                        "attention-style 2-activation matmul (Q@K^T, "
                        "QK@V). Both A and B are memcpy'd per call (no "
                        "static-weight staging). Requires --matmul-shape.")
    p.add_argument("--matmul-shape", type=str, default=None,
                   help="(v1.40) tile shape 'N,K,M' for the MatMul kernel. "
                        "N = rows per tile (PE count), K = inner dim, "
                        "M = output cols. Per-PE storage = (K + K*M + M)*4 "
                        "bytes; must fit in 48KB SRAM. Common attention "
                        "shapes: '8,64,128' (Q@K^T) or '8,128,64' (QK@V). "
                        "Required with --matmul-on-pe.")
    p.add_argument("--gemm-batch", type=int, default=1,
                   help="(v1.61.5) batch N input rows per Gemm launch. "
                        "Under --dtype fp16, swaps gemm_fp16.csl for "
                        "gemm_batched_fp16.csl which iterates over N "
                        "rows internally — eliminates ~N-1 launches per "
                        "Gemm step. Storage budget recomputes per-PE; "
                        "max N depends on K (typical: 4-16 at K=768 "
                        "fp16). Default 1 = legacy per-row launch path.")
    p.add_argument("--batch-parallel", type=int, default=0,
                   help="(v1.70) wafer-parallel batching: lay B slices "
                        "across fabric rows so ONE launch processes B "
                        "distinct inputs in parallel. Each Gemm becomes a "
                        "width x B rectangle (vs --gemm-batch's width x 1). "
                        "Per-PE storage is INDEPENDENT of B (slices live on "
                        "different rows, not in a per-PE batch dimension), "
                        "so big layers like DistilBERT FFN-down (768->3072) "
                        "don't auto-degrade. Default 0 = disabled. Requires "
                        "--dtype fp16. Mutually exclusive with --gemm-batch.")
    p.add_argument("--gather-on-pe", action="store_true",
                   help="(v1.65 Day 12-13, Day 18 #3) emit on-PE embedding-lookup "
                        "Gather kernels for data_const Gather steps (the standard "
                        "transformer input-embedding pattern). fp16 only. "
                        "Auto-dispatches: single-PE if the embedding table fits "
                        "~40 KB / 48 KB SRAM; otherwise multi-PE row-shard across "
                        "the smallest P_col strip whose per-PE budget fits "
                        "(DistilBERT 30522x768 needs P_col=2048). Requires "
                        "--gather-shape.")
    p.add_argument("--gather-shape", type=str, default=None,
                   help="(v1.65 Day 13, Day 18 #3) on-PE Gather tile shape 'V,D,N' "
                        "where V = vocab capacity (>= actual table size), D = "
                        "embedding dim, N = max indices per kernel call. "
                        "Single-PE budget: 2*V*D + 2*N*D + 4*N bytes <= 40 KB. "
                        "Multi-PE (Day 18 #3) row-shards V across P_col PEs when "
                        "the single-PE budget overflows; emit_cnn picks the "
                        "smallest P_col that fits. Common: '256,64,32' (PoC, "
                        "single-PE), '30522,768,16' (DistilBERT, multi-PE). "
                        "Required with --gather-on-pe.")
    p.add_argument("--ln-add-on-pe", action="store_true",
                   help="(v1.65 Day 11) detect ResidualAdd -> LayerNorm "
                        "subgraphs in the parser and emit them as a fused "
                        "(Add+LayerNorm) kernel (ln_add_f16.csl). One launch "
                        "instead of two — eliminates the host roundtrip for "
                        "the Add stage in every transformer block. fp16 only. "
                        "Reuses --layernorm-seq-len for the kernel bucket N "
                        "(must be set with a seq_len value for the on-PE path "
                        "to actually fire; otherwise the fold still happens "
                        "but the runtime falls back to host numpy).")
    p.add_argument("--fused-mlp-allow-gelu", action="store_true",
                   help="(v1.65 Day 18 #1c) extend the Gemm->ReLU->Gemm "
                        "fold to also match Gemm->GELU->Gemm (the standard "
                        "DistilBERT/BERT/GPT FFN). The FusedMlpLayer's "
                        "activation field records 'gelu'; emit_cnn currently "
                        "routes GELU-activation FFNs through the HOST "
                        "fallback (the on-PE kernels are ReLU-only; GELU "
                        "kernel variant lands in Phase 2). Even without "
                        "the GELU kernel, the fold gives IR clarity + "
                        "single-step manifest entry for the FFN block.")
    p.add_argument("--fused-mlp-2d-on-pe", action="store_true",
                   help="(v1.65 Day 16) when --fused-mlp-on-pe is set, "
                        "allow the parser fold to admit shapes that fit "
                        "the 2D-grid kernel (mlp_block_2d_f16.csl) even if "
                        "they don't fit the 1D kernel. DistilBERT FFN "
                        "(H=768 I=3072) fits at 32x32 grid (1024 PEs). "
                        "fp16 only. Use with --fused-mlp-2d-batch N to set "
                        "the per-PE batch dimension (default 16).")
    p.add_argument("--fused-mlp-2d-batch", type=int, default=16,
                   help="(v1.65 Day 16) batch size B for the 2D-grid fused "
                        "MLP kernel. Sets the per-PE activation storage "
                        "(B*H_per_pe + B*I_per_pe + f32 partials). Larger "
                        "B requires smaller grid tiles; default 16 fits "
                        "DistilBERT at 32x32.")
    p.add_argument("--fused-mlp-on-pe", action="store_true",
                   help="(v1.65) detect Gemm->ReLU->Gemm subgraphs in the "
                        "parser and emit them as fused MLP blocks "
                        "(mlp_block_multi_f16.csl). One launch does both "
                        "Gemms + ReLU + intra-slice all-gather of y1; "
                        "saves the host roundtrip between Gemms. Requires "
                        "--dtype fp16. Works at moderate shapes (in_dim "
                        "<= ~256, inter_dim <= ~1024). DistilBERT-scale "
                        "(in=768, inter=3072) doesn't fit single-row "
                        "fabric and falls back to legacy Gemm path.")
    p.add_argument("--summa-on-pe", action="store_true",
                   help="(v1.60) emit on-PE SUMMA Gemm kernels for every "
                        "MatMul whose shape matches the configured grid. "
                        "SUMMA distributes M, K, AND N across a P x P PE "
                        "grid via collectives_2d row+col broadcasts — "
                        "linear scaling vs CPU's cubic, crossover at "
                        "~1024^2. v1.60 ships SQUARE grids only "
                        "(M=K=N=Mt*P); non-square is v1.61. Requires "
                        "--summa-shape.")
    p.add_argument("--summa-shape", type=str, default=None,
                   help="(v1.60) grid shape 'P,Mt,Kt,Nt' for the SUMMA "
                        "kernel. Per-PE storage at fp16 is "
                        "(2*Mt*Kt + 2*Kt*Nt + Mt*Nt) * 2 bytes — must "
                        "fit 48 KB SRAM. Common: '4,64,64,64' "
                        "(256x256x256, 16 PEs, 40 KB/PE), '8,64,64,64' "
                        "(512x512x512, 64 PEs). Mt*Kt, Kt*Nt, Mt*Nt all "
                        "must be even under fp16. Required with "
                        "--summa-on-pe.")
    p.add_argument("--summa-rect-on-pe", action="store_true",
                   help="(v1.62) emit on-PE RECTANGULAR SUMMA kernels for "
                        "MatMul ops whose [M, K, N] match Mt*P_row, "
                        "Kt*P_col, Nt*P_col. fp16 only. Option A: K shards "
                        "along wider axis (X=P_col); B held full-K per "
                        "Nt-slice; no Y-broadcast (one direction less than "
                        "v1.60 square SUMMA). Day 3 projection: ~1.2x "
                        "speedup vs row-shard at DistilBERT shapes; the "
                        "broadcast overhead dominates per-step compute "
                        "until Mt*Kt*Nt > 200K. Requires --summa-rect-shape.")
    p.add_argument("--summa-rect-shape", type=str, default=None,
                   help="(v1.62) grid + tile shape 'P_row,P_col,Mt,Kt,Nt' for "
                        "rect SUMMA. P_col >= P_row required (K shards on "
                        "wider axis). Per-PE storage at fp16 = "
                        "(2*Mt*Kt + K_full*Nt + Mt*Nt) * 2 bytes where "
                        "K_full = P_col * Kt; must fit 48 KB SRAM. DistilBERT "
                        "FFN-up best fit: '96,8,32,96,16'. Mt*Kt, K_full*Nt, "
                        "Mt*Nt all must be even. Required with --summa-rect-on-pe.")
    p.add_argument("--fused-attention-on-pe", action="store_true",
                   help="(v1.43) emit on-PE fused attention kernels for "
                        "MatMul -> [Div by const] -> Softmax -> MatMul "
                        "subgraphs (auto-detected by parser). One launch "
                        "handles Q@K^T, scaled softmax, and p@V in a single "
                        "SdkRuntime — sidesteps the v1.41 multi-simfab limit. "
                        "Requires --fused-attn-shape.")
    p.add_argument("--fused-attn-shape", type=str, default=None,
                   help="(v1.43) tile shape 'N_q,N_k,d_k,d_v' for the "
                        "fused-attention kernel. Per-PE storage roughly = "
                        "(d_k + d_k*N_k + N_k*d_v + 4*N_k + d_v + 11*N_k)*4 "
                        "bytes; must fit in 48KB SRAM. BERT-base attention "
                        "head N_k=128 d=64 doesn't fit (K_t+V=64KB); reduce "
                        "to e.g. '8,64,64,64' for a working shape. Required "
                        "with --fused-attention-on-pe.")
    p.add_argument("--auto", action="store_true",
                   help="(v1.65 Day 17 #2) auto-pick shapes for the on-PE "
                        "elementwise ops (GELU, LayerNorm, Gather, "
                        "fused MLP, fused Add+LN) from the model's IR + "
                        "--auto-seq-len. Walks each layer's dim and fills "
                        "in --gelu-shape, --gather-shape, etc. so you "
                        "don't have to know each per-layer shape. "
                        "Manually-supplied flags still take precedence. "
                        "Requires --dtype fp16. MatMul/Softmax/SUMMA/"
                        "fused-attention shape picks are deferred (Phase 2).")
    p.add_argument("--auto-seq-len", type=int, default=16,
                   help="(v1.65 Day 17 #2) seq_len bucket for --auto "
                        "shape derivation. Default 16 fits most demo "
                        "shapes; bump for longer-context inference.")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.batch_parallel:
        if args.batch_parallel < 2:
            p.error("--batch-parallel must be >= 2 (or 0 to disable)")
        if args.dtype != "fp16":
            p.error("--batch-parallel requires --dtype fp16")
        if args.gemm_batch != 1:
            p.error("--batch-parallel and --gemm-batch are mutually exclusive; "
                    "pick one batching strategy")

    if args.auto and args.dtype != "fp16":
        p.error("--auto requires --dtype fp16")
    # v1.65 Day 17 #2: when --auto is set, do an initial dry-parse (no
    # folds) to derive shapes, then re-parse with the auto-picked folds
    # turned on. User-supplied flags override auto picks.
    if args.auto:
        from .cnn_emitter import _auto_pick
        # Dry parse: no folds, just to see what ops are in the model.
        dry_model = parse(args.model)
        auto = _auto_pick(dry_model, seq_len=args.auto_seq_len)
        if args.verbose:
            print("[--auto] picks:")
            for line in auto.get("_auto_picked", []):
                print(f"  {line}")
        # Apply auto picks where the user didn't override.
        if auto.get("fused_mlp_on_pe") and not args.fused_mlp_on_pe:
            args.fused_mlp_on_pe = True
        if auto.get("fused_mlp_2d_on_pe") and not args.fused_mlp_2d_on_pe:
            args.fused_mlp_2d_on_pe = True
        if "fused_mlp_2d_batch" in auto and args.fused_mlp_2d_batch == 16:
            args.fused_mlp_2d_batch = auto["fused_mlp_2d_batch"]
        # v1.65 Day 18 #1c follow-up: when --auto detects a Gelu-bracketed
        # FFN (DistilBERT / BERT / GPT-2), thread fused_mlp_allow_gelu
        # through to the parser so the Gemm-GELU-Gemm fold fires.
        if auto.get("fused_mlp_allow_gelu") and not args.fused_mlp_allow_gelu:
            args.fused_mlp_allow_gelu = True
        if auto.get("ln_add_on_pe") and not args.ln_add_on_pe:
            args.ln_add_on_pe = True
        if auto.get("layernorm_on_pe") and not args.layernorm_on_pe:
            args.layernorm_on_pe = True
        if "layernorm_seq_len" in auto and not args.layernorm_seq_len:
            args.layernorm_seq_len = str(auto["layernorm_seq_len"])
        if auto.get("gelu_on_pe") and not args.gelu_on_pe:
            args.gelu_on_pe = True
            args.gelu_shape = ",".join(str(x) for x in auto["gelu_shape"])
        if auto.get("erf_on_pe") and not args.erf_on_pe:
            args.erf_on_pe = True
            args.erf_shape = ",".join(str(x) for x in auto["erf_shape"])
        if auto.get("gather_on_pe") and not args.gather_on_pe:
            args.gather_on_pe = True
            args.gather_shape = ",".join(str(x) for x in auto["gather_shape"])

    if args.fused_mlp_on_pe and args.dtype != "fp16":
        p.error("--fused-mlp-on-pe requires --dtype fp16")
    if args.fused_mlp_2d_on_pe and not args.fused_mlp_on_pe:
        p.error("--fused-mlp-2d-on-pe requires --fused-mlp-on-pe")
    if args.fused_mlp_2d_on_pe and args.dtype != "fp16":
        p.error("--fused-mlp-2d-on-pe requires --dtype fp16")
    if args.ln_add_on_pe and args.dtype != "fp16":
        p.error("--ln-add-on-pe requires --dtype fp16")
    model = parse(args.model,
                  detect_fused_mlp=args.fused_mlp_on_pe,
                  detect_fused_ln_add=args.ln_add_on_pe,
                  fused_mlp_allow_2d=args.fused_mlp_2d_on_pe,
                  fused_mlp_2d_batch=args.fused_mlp_2d_batch,
                  fused_mlp_allow_gelu=args.fused_mlp_allow_gelu)
    if args.verbose:
        print(f"parsed {args.model}")
        print(f"  input_dim={model.input_dim} output_dim={model.output_dim}")
        for layer in model.layers:
            if hasattr(layer, "in_dim"):
                print(f"  {layer.op} '{layer.name}' [{layer.in_dim} -> {layer.out_dim}]")
            else:
                print(f"  {layer.op} '{layer.name}'")
        print(f"  total Gemm ops: {model.num_gemms}")

    if args.pipelined:
        from .pipelined_emitter import emit_pipelined
        repo_root = Path(__file__).resolve().parent.parent
        out = emit_pipelined(model, args.output, repo_root, dtype=args.dtype)
        print(f"wrote pipelined build directory: {out.resolve()} (width=4, dtype={args.dtype}, on-chip Gemm->ReLU->Gemm)")
    elif args.cnn or model.has_conv:
        from .cnn_emitter import emit_cnn
        # Read the ONNX-declared input shape so the emitter knows H, W, C.
        import onnx as _onnx
        onnx_model = _onnx.load(str(args.model))
        in_shape = tuple(
            (d.dim_value or 1)
            for d in onnx_model.graph.input[0].type.tensor_type.shape.dim
        )
        in_name = onnx_model.graph.input[0].name
        in_names = [i.name for i in onnx_model.graph.input]
        # Parse layernorm seq_len(s): single int or comma-separated list of ints.
        ln_seq = None
        if args.layernorm_seq_len:
            ln_seq = [int(s) for s in str(args.layernorm_seq_len).split(",") if s]
        erf_shape = None
        if args.erf_on_pe:
            if not args.erf_shape:
                p.error("--erf-on-pe requires --erf-shape 'N,D'")
            try:
                eN, eD = (int(s.strip()) for s in args.erf_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--erf-shape must be 'N,D' (got {args.erf_shape!r})")
            erf_shape = (eN, eD)
        gather_shape = None
        if args.gather_on_pe:
            if args.dtype != "fp16":
                p.error("--gather-on-pe requires --dtype fp16")
            if not args.gather_shape:
                p.error("--gather-on-pe requires --gather-shape 'V,D,N'")
            try:
                gV, gD, gN = (int(s.strip()) for s in args.gather_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--gather-shape must be 'V,D,N' (got {args.gather_shape!r})")
            gather_shape = (gV, gD, gN)
        gelu_shape = None
        if args.gelu_on_pe:
            if args.dtype != "fp16":
                p.error("--gelu-on-pe requires --dtype fp16")
            if not args.gelu_shape:
                p.error("--gelu-on-pe requires --gelu-shape 'N,D'")
            try:
                gN, gD = (int(s.strip()) for s in args.gelu_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--gelu-shape must be 'N,D' (got {args.gelu_shape!r})")
            if gD % 2:
                p.error(f"--gelu-shape D must be even for u32-paired f16 transfer (got D={gD})")
            gelu_shape = (gN, gD)
        softmax_shape = None
        if args.softmax_on_pe:
            if not args.softmax_shape:
                p.error("--softmax-on-pe requires --softmax-shape 'N,D'")
            try:
                sN, sD = (int(s.strip()) for s in args.softmax_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--softmax-shape must be 'N,D' (got {args.softmax_shape!r})")
            softmax_shape = (sN, sD)
        matmul_shape = None
        if args.matmul_on_pe:
            if not args.matmul_shape:
                p.error("--matmul-on-pe requires --matmul-shape 'N,K,M'")
            try:
                mN, mK, mM = (int(s.strip()) for s in args.matmul_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--matmul-shape must be 'N,K,M' (got {args.matmul_shape!r})")
            matmul_shape = (mN, mK, mM)
        summa_shape = None
        if args.summa_on_pe:
            if not args.summa_shape:
                p.error("--summa-on-pe requires --summa-shape 'P,Mt,Kt,Nt'")
            try:
                sP, sMt, sKt, sNt = (int(s.strip()) for s in args.summa_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--summa-shape must be 'P,Mt,Kt,Nt' (got {args.summa_shape!r})")
            summa_shape = (sP, sMt, sKt, sNt)
        summa_rect_shape = None
        if args.summa_rect_on_pe:
            if args.dtype != "fp16":
                p.error("--summa-rect-on-pe requires --dtype fp16 (no f32 sibling kernel)")
            if not args.summa_rect_shape:
                p.error("--summa-rect-on-pe requires --summa-rect-shape "
                        "'P_row,P_col,Mt,Kt,Nt'")
            try:
                rPr, rPc, rMt, rKt, rNt = (
                    int(s.strip()) for s in args.summa_rect_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--summa-rect-shape must be 'P_row,P_col,Mt,Kt,Nt' "
                        f"(got {args.summa_rect_shape!r})")
            if rPc < rPr:
                p.error(f"--summa-rect-shape requires P_col >= P_row "
                        f"(K shards on wider axis); got P_row={rPr} P_col={rPc}")
            summa_rect_shape = (rPr, rPc, rMt, rKt, rNt)
        fused_attn_shape = None
        if args.fused_attention_on_pe:
            if not args.fused_attn_shape:
                p.error("--fused-attention-on-pe requires --fused-attn-shape 'N_q,N_k,d_k,d_v'")
            try:
                fN_q, fN_k, fd_k, fd_v = (int(s.strip()) for s in args.fused_attn_shape.split(","))
            except (ValueError, TypeError):
                p.error(f"--fused-attn-shape must be 'N_q,N_k,d_k,d_v' (got {args.fused_attn_shape!r})")
            fused_attn_shape = (fN_q, fN_k, fd_k, fd_v)
        out = emit_cnn(model, args.output, in_shape, onnx_input_name=in_name,
                       onnx_input_names=in_names,
                       depthwise_on_pe=args.depthwise_on_pe,
                       layernorm_on_pe=args.layernorm_on_pe,
                       layernorm_seq_len=ln_seq,
                       erf_on_pe=args.erf_on_pe,
                       erf_shape=erf_shape,
                       gelu_on_pe=args.gelu_on_pe,
                       gelu_shape=gelu_shape,
                       softmax_on_pe=args.softmax_on_pe,
                       softmax_shape=softmax_shape,
                       matmul_on_pe=args.matmul_on_pe,
                       matmul_shape=matmul_shape,
                       summa_on_pe=args.summa_on_pe,
                       summa_shape=summa_shape,
                       summa_rect_on_pe=args.summa_rect_on_pe,
                       summa_rect_shape=summa_rect_shape,
                       fused_attention_on_pe=args.fused_attention_on_pe,
                       fused_attn_shape=fused_attn_shape,
                       ln_add_on_pe=args.ln_add_on_pe,
                       gather_on_pe=args.gather_on_pe,
                       gather_shape=gather_shape,
                       fused_mlp_2d_on_pe=args.fused_mlp_2d_on_pe,
                       fused_mlp_2d_batch=args.fused_mlp_2d_batch,
                       dtype=args.dtype,
                       gemm_batch=args.gemm_batch,
                       batch_parallel=args.batch_parallel)
        kind = f"batch-parallel B={args.batch_parallel}" if args.batch_parallel else (
            f"gemm-batch N={args.gemm_batch}" if args.gemm_batch > 1 else "single-row")
        print(f"wrote CNN build directory: {out.resolve()} ({model.num_convs} Conv + {model.num_gemms} Gemm layers, dtype={args.dtype}, gemm path={kind})")
    else:
        out = emit(model, args.output, dtype=args.dtype)
        print(f"wrote build directory: {out.resolve()} (dtype={args.dtype})")
    print(f"  to compile + run: cd {out} && python run.py --input <x.npy> --output <y.npy>")
    return 0


if __name__ == "__main__":
    sys.exit(main())

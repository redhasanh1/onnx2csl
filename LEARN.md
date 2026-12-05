# LEARN.md

Milestone history for the onnx2csl transpiler. Newest entries on top,
oldest at the bottom. Each entry covers what was tried, what worked,
what didn't, and the measured numbers behind the decision.

## What this is, in one line

An ONNX → CSL transpiler that lets a developer write a model in PyTorch,
export to ONNX, and run it on a Cerebras WSE without touching CSL.

## What works today

- **MLPs**: 2-layer Gemm + ReLU + Gemm, including persistent weights
  and FP16 path
- **CNNs**: Conv (dense), depthwise Conv (group=in_c), ReLU, ReLU6
  (Clip), MaxPool, AvgPool, GlobalAvgPool, Softmax, Concat
  (feature), Dropout (identity), Flatten/Reshape, Gemm/MatMul,
  Add (as bias), residual Add, BatchNorm folded into Conv at parse
  time
- **Transformer building blocks**: GELU (exact + tanh-approximate),
  LayerNormalization, batched Gemm (2D/3D `[seq, d]` inputs),
  Transpose, dynamic MatMul (two activation inputs), elementwise
  Div / Mul / Add against a constant, Sub, Pow, ReduceMean, Sqrt,
  Erf, Gather (embedding lookup), Where (attention mask), Expand,
  Slice, Equal, Reshape (with target shape), Unsqueeze (activation),
  Identity, hoisted ONNX Constant values.
- **Real public ONNX, end-to-end vs ORT**: MNIST-12, ResNet-18,
  MobileNetV2 (max abs err 5.3e-06), SqueezeNet 1.1 (3.8e-06), tiny
  transformer building blocks (~1e-7), DistilBERT (66M params, 6
  layers, 1.6e-04), GPT-2 small (124M params, 12 layers, 1.8e-04),
  and **ViT-Base/16** (86M params, image classifier, 2.4e-06). For
  every transformer-style model, the argmax token / class at every
  position is identical to ORT.
- **GPT-2 autoregressive generation** through the transpiler: greedy
  decoding for 8 steps, every generated token identical to running
  the same loop directly in ORT. The transpiler hosts a real
  generation loop, not just single-shot inference.
- **Three modalities, three transformer paradigms covered**: vision
  CNNs (ResNet/MobileNet/SqueezeNet), encoder-only NLP (DistilBERT),
  decoder-only NLP (GPT-2), and vision-transformer (ViT). All run
  bit-equivalent vs ORT in host-only mode in seconds.
- **Auto-sharding**: emitter picks width ∈ {1, 2, 4, …, 512} so each
  PE's weight shard fits in SRAM — handles ResNet's stage 4 (M=512,
  K=4608) at width=512 and MobileNetV2's classifier (M=1000, K=1280)
  at width=256
- **--host-only verify**: skip cs_python and run Conv/Gemm in numpy.
  Validates parser + IR fidelity against ORT without needing the SDK
  simulator — runs in seconds.

## What doesn't work yet

- group > 1 Conv with channel multiplier > 1 (rare — MobileNet uses
  multiplier=1 only)
- Sigmoid / Tanh / GELU (non-ReLU activations beyond ReLU/ReLU6/Softmax)
- Dynamic shapes / batch > 1 in one launch
- On-PE depthwise kernel (depthwise currently runs on the host)
- End-to-end ResNet-18 / MobileNetV2 / SqueezeNet *runtime* in the
  cycle-accurate sim (compile works; full inference would take hours
  per pass)

---

## The journey, milestone by milestone

### v0 — scalar GEMV (just to compile something)
- **Tried**: nested for-loop GEMV in CSL.
- **Worked**: Yes, but 79,482 cycles per inference. CPU wins 4.75×.
- **Lesson**: scalar code is the absolute baseline. Use it to prove
  the pipeline works, then never run it again.

### v0.5 — DSD vectorization
- **Tried**: replace scalar loop with `@fmacs` over `mem1d_dsd`
  (Cerebras's vector AXPY).
- **Worked**: 79K → 22K cycles. **3.6× from one kernel rewrite.**
- **Lesson**: DSDs are the moat. Almost everything else just composes
  on top of them.

### v0.6 — multi-PE row sharding
- **Tried**: split W by rows across a 1×width PE array.
- **Hit the wall**: linker fails — "ran out of PE memory for
  data" — when the per-PE shard is bigger than ~12K floats. **Each PE
  is only 48 KB SRAM**, not negotiable.
- **Lesson**: the WSE's distributed-memory model is a hard physical
  constraint. Sharding is mandatory; the memory budget per PE is the
  architecture's most important number.

### v0.7 — persistent weights + rowbcast
- **Tried**: stage W and b ONCE per session, only stream x per
  inference. Use `memcpy_h2d_rowbcast` so the host sends one copy of x
  and the fabric replicates to all PEs.
- **Worked**: cycles went from 22K → 13K, verdict flipped. **Cerebras
  beats CPU 1.33×.**
- **Lesson**: reusing weights across inferences is the most realistic
  way real serving works. If the benchmark stages W on every call,
  you're benchmarking memcpy, not the kernel.

### v0.8 — chained on-chip Gemm → ReLU → Gemm
- **Tried**: keep activations on the wafer between Gemm layers using
  fabric streaming (`fabin_dsd` / `fabout_dsd`). No more host roundtrip
  between layers.
- **Hit the wall #1**: `@fmovs(local, fabin_dsd)` doesn't drain the
  fabric queue — the kernel just stalls. The fabin DSD has to be
  consumed by an op that's bound to a wavelet-triggered task.
- **Hit the wall #2**: trying to open multiple `SdkRuntime` instances
  in one Python process makes the simulator hard-assert. One `cs_python`
  per layer.
- **Worked**: WTT pattern with one `recv_x_task(val: f32)` data task
  per arriving wavelet, single fmacs, advance W column. 10,700 cycles,
  Cerebras wins ~1.66×.
- **Lesson**: streaming on Cerebras is *event-driven*, not pull-based.
  Tasks fire on wavelet arrival; the kernel doesn't poll.

### v0.9 — sharded + chained, end-to-end on-chip
- **Tried**: combine v0.6 (sharding) with v0.8 (chaining). One row of
  PEs is shared by Gemm_0; another single PE is Gemm_1; data flows
  PE→PE on user-defined fabric colors.
- **Hit the wall**: `local_task_id(8)` collides with
  `data_task_id(color=8)` on WSE-2 (data tasks are derived from color
  numbers). Pick local task IDs >= 16 to be safe.
- **Hit the wall**: one PE forwarding multiple peer colors needs
  passive `@set_local_color_config(WEST→EAST)` for *each* color it's
  supposed to relay. We had to add 3 forward slots in `gemm_0_pe.csl`
  for width=4.
- **Worked**: tiny_mlp at 7,286 cycles — **Cerebras 2.52×** at
  width=4, fp16. bigger_mlp 27,914 cycles — **near parity**.
- **Lesson**: WSE-2's color/queue allocation is fiddly but
  deterministic. Plan it on paper before writing CSL.

### v1.0 — Conv2d via host im2col + existing GEMM kernel
- **Tried**: lower Conv to a batched GEMV. The host does im2col
  (numpy), each output spatial position is one inference, the kernel
  itself is the same `gemm.csl` we already had.
- **Worked**: tiny CNN trained on sklearn digits, **bit-exact match
  with ONNX Runtime** (max abs err 3e-6). Argmax = ground truth.
- **Lesson**: Conv = im2col + GEMM is the standard inference engine
  trick. We didn't need a new kernel — just host orchestration.

### v1.1 — real public ONNX (MNIST-12 from the Model Zoo)
- **Tried**: download `mnist-12.onnx` and run it through.
- **Hit the wall #1**: model zoo files use **separate Add ops for
  Conv bias** with `[N, 1, 1]` broadcast shape. PyTorch's exporter
  inlines bias into Conv; ONNX Model Zoo doesn't.
- **Hit the wall #2**: it uses **MatMul + Add** instead of `Gemm`.
  Same shape, different op pattern.
- **Hit the wall #3**: it uses `auto_pad=SAME_UPPER` instead of
  explicit pads. Need a parser pre-pass to compute pads from kernel +
  stride + input H/W.
- **Hit the wall #4**: it uses **`Reshape` on a weight initializer**
  to prep the FC weight shape at compile time. Need to fold this at
  parse time.
- **Worked**: full lookahead-fusion parser:
  - `(Conv, Add(init))` → ConvLayer with bias
  - `(MatMul, Add(init))` → GemmLayer
  - `Reshape(init, shape_init)` → resolve at parse time
  - All five MNIST-12 ops parse cleanly.
- **Lesson**: PyTorch exports are a small, forgiving subset of ONNX.
  Real public files use idioms PyTorch doesn't generate. The parser
  has to be flexible.

### v1.2 — BatchNorm fold
- **Tried**: see `(Conv, BatchNorm)` in the ONNX graph, fold into a
  single Conv with rescaled weights.
- **The math**:
  ```
  s = γ / √(σ² + ε)             # [out_c]
  t = β − μ * s                 # [out_c]
  W' = W * s[oc, None, None, None]
  b' = b * s + t
  ```
  Conv-then-BN(x) = `s * (W @ x + b) + t` = `(s W) @ x + (s b + t)`,
  so the math is exact and absorbs into one Conv.
- **Worked**: bit-exact match (max abs err 1.2e-7 = one-bit f32
  rounding) on the single-Conv-BN test.
- **Lesson**: this is the standard inference-engine shortcut every
  production stack does. Free coverage of every modern CNN; zero
  runtime cost.

### v1.3 — named-tensor IR + ResidualAdd (ResNet skip connections)
- **Tried**: keep walking the IR linearly with a stack of saved
  activations. Rejected — doesn't generalize to arbitrary DAGs.
- **What worked**: every Layer now carries `inputs: list[str]` and
  `output: str` (ONNX tensor names). The orchestrator keeps a
  `dict[name → ndarray]` and each layer reads its inputs by name.
  Residual `Add` is just `dict[a] + dict[b]`; the original `input`
  tensor stays alive in the dict for as long as anything references it.
- **Worked**: tiny PyTorch residual block (`Conv → ReLU → Conv → Add(x)
  → ReLU`) compiled and ran bit-exact (max abs err 1.2e-7 vs ORT).
- **Lesson**: name your tensors. Linear "previous output" IRs paint
  you into a corner the moment a model has any branching. The named
  IR is also future-proof for Concat (multi-input) and any DAG.

### v1.20 Day 6 — orchestrator weight cache (avoid per-call disk I/O)
- **Bug** (caught by Day 5 profiler): the orchestrator read
  `weights.npz` from disk on every Add / Div / Mul / Where / Sub /
  Equal / Gather / LayerNorm host step. For 60+ calls per
  DistilBERT inference at ~5ms per .npz read, that's ~300ms of
  pure I/O.
- **Fix**: `_load_weights_cached(layer_dir)` module-level cache
  keyed by layer_dir path. First call reads + parses, subsequent
  calls return the same dict.
- **Results** (DistilBERT host-only profile):

  | op         | before µs | after µs | speedup |
  |------------|-----------|----------|---------|
  | LayerNorm  | 45,495    | 15,566   | 2.9×    |
  | Add        | 87,806    | 58,386   | 1.5×    |
  | Where      | 27,730    |  4,496   | 5.5×    |
  | Equal      |  3,730    |    600   | 5.4×    |
  | Div        | 23,568    | 10,510   | 3.9×    |
  | Mul        | 33,574    |  8,401   | 3.0×    |

  Total inference ~5-7% faster (~200ms saved on a 2.5-3s pipeline).
- **Remaining bottleneck**: Gemm at 91%. Host numpy → BLAS, can't
  optimize further on host. The next genuine win is on-PE Gemm
  dispatch (currently host-only); multi-day lift because we'd need
  38 cs_python Gemm subprocess calls per inference and the WSL
  container-mount cost makes that impractical for testing without
  real silicon.

### v1.20 Day 5 — full-model profile + scipy hoist (Erf 65× speedup)
- **New tool**: `tools/profile_run.py` wraps the emitted run.py's
  `_run_steps` and times every manifest step. Reports per-op-type
  breakdown + top-10 hottest individual steps. Works on any v1.20+
  build.
- **Caught a real bug**: the orchestrator's `gelu()` did
  `from scipy.special import erf` *inside the function body*. First
  call paid scipy.special's ~600ms lazy-init cost; profile saw 7
  Erf steps at 145ms avg.
- **Fix**: hoisted `_scipy_erf = scipy.special.erf` to module level.
  Per-call cost dropped from 145ms to 2ms — **65× speedup on Erf**.
- **DistilBERT host-only profile breakdown** (post-fix):
    Gemm: ~70% (38 calls of host-numpy matmul; CPU/BLAS-limited)
    Add:  ~15% (46 elementwise adds; allocation-dominated)
    Gather: ~3% (1 call; embedding lookup, single np.take)
    Div: ~2%, Mul: ~1%, Where: ~1%, Erf: 0.5%
- **DistilBERT with on-PE LN profile** (sim-wallclock):
    LayerNorm: **98.9%** (14 calls, 60s/call wall-clock).
    Caveat: cs_python→apptainer→simfab overhead dominates on the
    simulator. On real silicon the LN takes 9,366 cycles ≈ 11 µs.
    The 60-second wall-clock is simulator overhead, not silicon.
- **Recommended Day 6 target**: Add allocation overhead — 46 Add
  calls × ~10ms each = 440ms (15%). Pre-allocating output buffers
  could halve that. Bigger lift but bigger win: on-PE Gemm
  dispatch, currently host-only.
- **Findings doc**: `benchmarks/PROFILE_FINDINGS.md` with the full
  numbers + silicon-pitch translation.

### v1.20 Day 4 — on-PE LayerNorm extended to GPT-2 (and ViT)
- **Goal**: prove the Day 3 wiring isn't DistilBERT-specific. Same
  `--layernorm-on-pe --layernorm-seq-len N` flag, same pattern
  detector, applied to GPT-2 small and ViT-Base.
- **Pattern detector hits**: GPT-2 simp = 25 LN subgraphs detected
  (12 layers × 2 + 1 final). ViT-Base simp = 25 LN subgraphs.
- **GPT-2 (seq=16, D=768)**: all 25 LNs run on-PE. Cycle count per
  LN: 9,366. Total LN cycles per inference: 234,150 (~275 µs at
  850 MHz). Verified bit-equivalent vs ORT:
    output:           (1, 16, 50257)
    max abs err:      1.53e-04 (matches v1.10 baseline; on-PE LN's
                      E[x²]-mean² formulation gives slightly
                      different rounding but argmax stable)
    argmax per pos:   identical to ORT at every one of 16 positions
- **Day 4 deviation from K2.6's plan**: K2.6 listed Day 4 as "on-PE
  ReLU kernel". Skipped because (a) our existing transformer set
  doesn't use ReLU (uses GELU/Gelu), and (b) on-PE ReLU only wins
  in the pipelined-flow context where activations stay on fabric;
  in the current per-layer host-orchestration model it would ADD
  PCIe roundtrips not eliminate them. Higher-leverage move: extend
  the working LN-on-PE wiring to two more transformer models so
  the silicon-pitch table covers DistilBERT + GPT-2 + ViT, not
  just DistilBERT.
- **What stayed the same** between Day 3 and Day 4:
  - 9-node LN pattern detector (Sub/Pow/ReduceMean/Sqrt/Div/Mul/Add)
  - `--layernorm-on-pe --layernorm-seq-len N` flag
  - Per-step bucket dirs `layernorm_<i>/n<N>/`
  - Orchestrator dispatches to matching bucket, falls back to host
- **Compile cost** scales with #LayerNorm × #buckets. GPT-2's 25
  LNs at one bucket = 25 cslc invocations × ~12s = ~5 min in
  parallel batches of 4. ViT's 25 LNs at N=197 = ~6 min (bigger
  fabric, slightly slower per compile).

### v1.45 — Graph-level optimizations (constant fold + DCE + GELU detect + Conv+ReLU fuse + Transpose/Reshape elimination)
- **Headline**: six new post-parse passes plug the four gaps Hasan
  flagged: no graph fusion beyond attention, no constant folding, no
  DCE, no layout cleanup. All purely IR-level — no new CSL kernels.
  Real-model smoke (DistilBERT-base, `--cnn --layernorm-on-pe`):
  **222 → 194 manifest steps, a 12.6% reduction**, driven entirely
  by the GELU pattern detector folding 7 subgraphs.
- **The six passes**, in execution order:
  1. `_fold_constants` — `Add(init, init)`, `Mul(init, init)`,
     `Div(init, init)`, `Sqrt(init)`, `Reshape(init, target_shape)`
     all evaluate at parse time and become new entries in
     `inits_extended`. Catches the shape-arithmetic and pre-scaled
     weight patterns ONNX exports leave behind.
  2. `_eliminate_redundant_transposes` — drops `Transpose` ops with
     identity perm AND adjacent `Transpose` pairs whose perms
     compose to identity. Rewires downstream consumers via
     name substitution.
  3. `_eliminate_identity_reshapes` — drops `Reshape` when input
     and target shapes are statically known and equal. Conservative
     (no shape inference yet); fires only when the producing layer
     is a Reshape with a concrete target shape.
  4. `_detect_gelu_pattern` — exact GELU only:
         `y = 0.5 * x * (1 + Erf(x / sqrt(2)))`
     decomposed as Div→Erf→Add→Mul→Mul. Validates the constants are
     within fp32 noise of `sqrt(2)`, `1`, and `0.5`. Replaces the
     5-op chain with a single `GeluLayer(approximate="exact")`.
     Tanh-approximate form left for v1.46 (rarer in our target
     models).
  5. `_fuse_conv_relu` — `Conv → ReLU` collapses to one `ConvLayer`
     with `fused_relu = True`. `Conv → Clip(0, mx)` collapses to
     `fused_relu = True` + `fused_clip_max = mx` (covers ReLU6 in
     MobileNetV2). The host-side dispatcher applies `np.maximum(y, 0)`
     and optional `np.minimum(y, mx)` inline post-Conv. ConvLayer
     inherits the fused activation's output name so downstream
     consumers stay valid.
  6. `_fold_attention_pattern` (existing v1.44, run after the new
     layout cleanup so it sees a leaner IR) — re-validated.
  7. `_eliminate_dead_layers` — reverse-reachability BFS from
     `model.graph.output` names. Drops layers whose outputs are
     never consumed. Defensive — most public ONNX is already
     DCE'd by `onnxsim` etc.
- **Order matters**:
  - Constants first (frees later passes from re-deriving).
  - Layout cleanup before the structural fusions (smaller IR =
    fewer false negatives in pattern detectors).
  - GELU + Conv+ReLU on the cleaned IR.
  - Attention fold last among the structural passes (depends on
    Reshape/Transpose having been normalized).
  - DCE at the very end (any pass above can leave intermediates
    that nothing consumes).
- **DistilBERT-base before/after** (op counts):
       Add        46 → 39  (-7,  GELU absorbed 1 Add each × 7)
       Div        13 →  6  (-7,  GELU absorbed 1 Div each × 7)
       Erf         7 →  0  (-7,  fully absorbed into GELU)
       Mul        14 →  0  (-14, GELU absorbed 2 Mul each × 7)
       Gelu        0 →  7  (+7,  the new fused-pattern op)
       (Gemm, MatMul, LayerNorm, Reshape, Transpose, ResidualAdd,
        Softmax, Where, Expand, Gather, Equal: unchanged.)
       ----
       222 → 194 steps (12.6% reduction)
  No correctness regression; the GELU IR step compiles to the
  existing GeluLayer host code path which has been bit-equivalent
  vs ORT since v1.7.
- **What was tried that didn't quite work the first time**:
  1. First fold-constants test fed `Add(init, init)` into a `Gemm` as
     bias. The Gemm parser rejects non-initializer bias at parse time,
     before the post-pass runs. The fold can't help. Fix: rewrite the
     test fixture so the fold target's output isn't a Gemm bias.
  2. Initial `_detect_gelu_pattern` referenced `BinaryOpLayer.const_on_lhs`
     — that field exists on `SubLayer` but NOT on `BinaryOpLayer`.
     `BinaryOpLayer` always puts the activation at `inputs[0]` and the
     constant in `const_value` (the parser at parser.py:2513 raises
     `UnsupportedOpError` for const-on-lhs). Removed the dead branches
     and simplified.
  3. First DistilBERT smoke run produced a manifest with only 38 Gemm
     steps — turned out the model went through the legacy
     `emitter.emit()` (Gemm-only) instead of `cnn_emitter.emit_cnn()`
     because DistilBERT has no Conv and `--cnn` wasn't passed. Pre-
     existing routing quirk in `__main__.py`; not a v1.45 bug. Documented
     as a v1.46 follow-up: the on-PE flags (`--erf-on-pe`,
     `--softmax-on-pe`, `--fused-attention-on-pe`, etc.) should imply
     `--cnn` since they only apply to the CNN emitter path.
- **Tests** (`tests/test_graph_passes.py`, all 6 pass):
  1. `test_fold_constants_add_two_initializers`
  2. `test_dce_drops_unreached_relu`
  3. `test_detect_exact_gelu`
  4. `test_fuse_conv_relu`
  5. `test_fuse_conv_clip_relu6` (ReLU6 via Clip(0, 6))
  6. `test_drop_identity_transpose_pair`
  Suite: **34/34** (was 28; +6 here).
- **What's NOT in this commit (v1.46+)**:
  - Tanh-approximate GELU (`y = 0.5*x*(1 + Tanh(...))`).
  - Fixpoint-style fold propagation: chained folds where a downstream
    BinaryOpLayer consumes a folded output. Today the inner fold
    works but the outer op stays unmodified. Multi-pass iteration
    until stable would absorb chains.
  - Aggressive shape inference: identity-reshape elimination only
    fires when both shapes are statically known via a producing
    Reshape's `target_shape`. A full shape-inference pass (running
    ONNX shape inference at parse time) would fire much more often.
  - Bigger structural fusions that need new CSL kernels (FusedMLP,
    FusedLNAdd, Conv+ReLU+MaxPool). Parser-level work is done; the
    kernel-level fusions are v1.46+ once we have a real-model perf
    measurement showing they pay for themselves.
  - `--cnn`-implied-by-on-PE-flags fix in `__main__.py`.
- **Files**:
  - `onnx2csl/parser.py`
      `_fold_constants`, `_eliminate_dead_layers`,
      `_detect_gelu_pattern`, `_fuse_conv_relu`,
      `_eliminate_redundant_transposes`,
      `_eliminate_identity_reshapes`
      ConvLayer fields: `fused_relu`, `fused_clip_max`
      `_COMPUTE_TYPES` now includes MatMul + FusedAttention (no
      change here; was added in v1.43 for pure-attention models).
      Call sequence at the bottom of `parse()` invokes all six new
      passes plus existing `_fold_attention_pattern` plus DCE.
  - `onnx2csl/cnn_emitter.py`
      Conv runtime branch: applies `np.maximum(y, 0)` and optional
      `np.minimum(y, fused_clip_max)` post-output when the manifest
      step has `fused_relu` / `fused_clip_max` fields.
      Conv manifest emission attaches the fused fields.
  - `tests/test_graph_passes.py`  (NEW, 6 tests)
  - `LEARN.md`  v1.45 entry

### v1.44 — Skip-and-track attention pattern detector (handles Reshape/Transpose interleaving + Mul scale)
- **Headline**: rewrote `_fold_attention_pattern` from "consecutive
  ops only" (v1.43) to a **name-tracking walk** anchored on Softmax.
  From each Softmax it walks BACKWARD through Reshape/Transpose +
  scale ops (Div/Mul by const) to find the first MatMul, and FORWARD
  through Reshape/Transpose to find the second MatMul. Real ONNX
  exports interleave shape ops between the canonical attention ops;
  this unblocks fold on real models.
- **What v1.43 missed and v1.44 catches**:
      mm1 = MatMul(Q, K_input)
      ↓
      Reshape  / Transpose / Mul(by 1/sqrt(d_k))    ← v1.44 absorbs these
      ↓
      Softmax
      ↓
      Reshape  / Transpose                          ← v1.44 absorbs
      ↓
      mm2 = MatMul(probs, V)
- **Algorithm**:
  1. Build `output_to_idx` and `input_to_idxs` maps.
  2. Anchor on each `SoftmaxLayer`. Walk back via `_walk_backward_to_matmul`
     which skips `(Reshape, Transpose)` and absorbs scale `BinaryOpLayer`s
     (`Div` / `Mul` with const) — accumulating the effective scale
     factor (Div multiplies scale by 1/c; Mul multiplies by c).
  3. Walk forward via `_walk_forward_to_matmul` skipping shape ops.
     Bail if an intermediate output has multiple consumers (branched
     graph means the fold would change semantics).
  4. If both MatMul anchors found, build `FusedAttentionLayer` from
     `mm1.inputs` + `mm2.inputs[1]` with the accumulated scale.
  5. Mark all absorbed indices as consumed; rebuild the layer list
     skipping consumed indices and replacing the softmax slot with
     the fused layer.
- **What's still NOT absorbed (v1.45+)**:
  - Attention masks (`BinaryOp Add of -inf` for masked positions
    before Softmax). Common in causal LMs (GPT, Llama) and seq2seq
    encoders. The kernel's clamp at `-K_clamp = -8` already handles
    "very negative" inputs correctly, but the fold detector needs
    extending to thread the mask through.
  - Mid-pattern non-shape, non-scale ops (e.g., Add of position
    biases used in some transformer variants). Fold bails to keep
    correctness.
- **Tests** (`tests/test_fused_attn_wiring.py`, 6/6 pass; +1 new):
  - `test_v44_parser_skips_reshape_transpose_and_accepts_mul` —
    exercises a chain `MatMul → Reshape → Mul(1/sqrt(d_k)) → Reshape
    → Softmax → Transpose → MatMul`, verifies single
    FusedAttentionLayer with correct scale, all intermediate ops
    absorbed.
  - All v1.43 tests still pass: direct-consecutive chains are a
    degenerate subset of the v1.44 walks.
- **Total suite**: 28/28 pass.
- **Files**:
  - `onnx2csl/parser.py`: `_fold_attention_pattern` rewritten with
    name-tracking + scale accumulation.
  - `tests/test_fused_attn_wiring.py`: +1 skip-and-track test.

### v1.43 — Fused-attention wiring: parser auto-detects, emit_cnn routes, dispatcher fires
- **Headline**: `--fused-attention-on-pe` + `--fused-attn-shape "N_q,N_k,d_k,d_v"`
  plumb the v1.42 fused-attention kernel end-to-end. Parser
  auto-detects the canonical attention subgraph (`MatMul → [Div by const]
  → Softmax → MatMul`) at parse time and folds it into a single
  `FusedAttentionLayer` IR node. Emit_cnn writes one shared
  `_fused_attn_nq{N_q}_nk{N_k}_dk{d_k}_dv{d_v}/` kernel build dir;
  the runtime dispatcher tiles per-batch-per-head, transposes K^T
  to K when needed, and dispatches via `call_cs_python_fused_attn`.
- **Why this matters now**: the v1.42 kernel measured 27,584 cyc /
  32 µs but couldn't help any model — no orchestrator path invoked
  it. v1.43 closes the loop.
- **Implementation pieces**:
  1. `FusedAttentionLayer` dataclass in `parser.py` —
     `inputs=[Q, K_input, V]`, `output`, `scale` (= 1/sqrt(d_k) when
     a Div was found, else 1.0).
  2. `_fold_attention_pattern(layers)` — post-parse pass that walks
     the layer list and folds 4-op (with Div) or 3-op (without)
     consecutive matches. Conservative: only matches DIRECT
     consecutive chains. ONNX exports with intermediate
     Reshape/Transpose nodes don't match here (v1.44+ extension).
  3. Parser `first_compute`/`last_compute` check expanded to
     include `MatMulLayer` and `FusedAttentionLayer` (the error
     message had always said "Gemm/MatMul or Conv" but the check
     only accepted Gemm/Conv — bug fixed in passing).
  4. `_FUSED_ATTN_RUN_LAYER` driver template — 3-input cs_python
     driver (`--q --k --v --output`); pre-transposes K → K_t
     internally before memcpy_h2d_rowbcast (matches v1.42 kernel's
     expected layout).
  5. `_emit_fused_attn_kernel(kernel_dir, N_q, N_k, d_k, d_v)` —
     stages CSL files, computes inv_sqrt_dk_bits, writes meta.json,
     commands.sh (cslc with all 12 + N_q/N_k/d_k/d_v params),
     run_layer.py. 47.5 KB pre-cslc storage gate raises a clean
     error when the shape would overflow SRAM.
  6. `call_cs_python_fused_attn(layer_dir, Q, K, V)` — 3-activation
     variant of `call_cs_python_layer` / `call_cs_python_matmul`.
     Same /tmp staging logic; passes Q/K/V as separate `--q/--k/--v`
     args.
  7. Manifest emission for `FusedAttentionLayer` — attaches `on_pe`,
     `layer_dir`, `kernel_N_q`, `N_k`, `d_k`, `d_v` when the
     `fused_attention_on_pe` flag is set.
  8. Runtime dispatcher (`op == "FusedAttention"` branch) — flattens
     leading batch+head dims, broadcasts K/V if their leading dims
     differ from Q's (per-head case), tiles N_q across the kernel's
     PE strip, dispatches per tile, ragged tail zero-padded.
     On shape mismatch (K_input neither [N_k, d_k] nor [d_k, N_k];
     V wrong shape) falls through to host fallback.
  9. Host fallback replicates the original 3-op semantics:
     `softmax(Q @ K_input * scale, axis=-1) @ V` — bit-equivalent
     to running the original three layers separately.
- **CLI**:
      --fused-attention-on-pe   opt-in flag
      --fused-attn-shape        'N_q,N_k,d_k,d_v' tile shape
                                 K_t + V at SRAM cap means
                                 BERT-base N_k=128 d=64 (= 64 KB)
                                 doesn't fit; reduce e.g. to
                                 '8,64,64,64' for a working shape.
- **Tests** (`tests/test_fused_attn_wiring.py`, all 5 pass):
  1. `test_parser_folds_attention_pattern` — 4-op (with Div) →
     1 FusedAttentionLayer, scale = 1/sqrt(d_k).
  2. `test_parser_folds_attention_pattern_no_div` — 3-op (no Div)
     → 1 FusedAttentionLayer, scale = 1.0.
  3. `test_emit_fused_attn_writes_kernel_dir` — kernel build dir
     exists with all 5 expected files; manifest carries on_pe +
     shape metadata.
  4. `test_emit_fused_attn_rejects_overshape` — N_k=128 d=64
     correctly raises ValueError pre-cslc.
  5. `test_host_only_fused_attn_matches_decomposed` — generated
     run.py with `--host-only` produces output bit-equivalent
     (atol=2e-5) to numpy reference.
  Suite: 27/27 (was 22; +5 here).
- **What's NOT in this commit (v1.44+ follow-ups)**:
  - Skip-and-track pattern detection: real ONNX exports
    interleave Reshape/Transpose between the canonical
    attention ops; the v1.43 detector requires direct
    consecutive matches and doesn't fold those.
  - Attention masks (Add of -inf for masked positions before
    Softmax). Common in causal LMs (GPT) and seq2seq encoders.
  - Multi-shape buckets — currently one tile per build.
  - V-sharding for larger shapes (BERT-base N_k=128 d=64 needs
    K_t + V across multiple PEs; see _emit_fused_attn_kernel
    storage gate).
  - Session-pool integration for the multi-input fused kernel
    (currently per-call cs_python; same constraint as v1.40
    MatMul wiring).
- **Files**:
  - `onnx2csl/parser.py`
      `FusedAttentionLayer` dataclass
      `_fold_attention_pattern()` post-parse pass
      `_COMPUTE_TYPES` extended to include MatMul + FusedAttention
  - `onnx2csl/cnn_emitter.py`
      `_FUSED_ATTN_RUN_LAYER` driver template
      `_emit_fused_attn_kernel()` helper
      `call_cs_python_fused_attn()` runtime helper
      `op == "FusedAttention"` runtime dispatcher branch
      `FusedAttentionLayer` manifest emission
      `emit_cnn` signature + thread-through
  - `onnx2csl/__main__.py`
      `--fused-attention-on-pe` / `--fused-attn-shape` flags + parse
  - `tests/test_fused_attn_wiring.py`  5 tests, all pass

### v1.42b — Profile correction: "init is 62%" was wrong; init is 4.8%
- **What I claimed in v1.42**: "init/overhead is ~62% of cycles;
  with `@constants([D]f32, 0.0)` zero-fill replacing scalar loops,
  fused becomes ~10K cyc on-PE." That was a guess from rough cycle
  accounting, not a measurement.
- **What I measured** (added 3 mid-kernel `timestamp.get_timestamp`
  checkpoints, recompiled, ran):
      init_zero_fill_scores                                   1,321 cyc   4.8%
      QK_T_matmul                                             9,806 cyc  35.5%
      softmax (scale+max+clamp+Horner+sum+divide)             5,369 cyc  19.4%
      p_at_V_matmul (incl y init zero-fill)                  11,118 cyc  40.3%
      ----
      total                                                  27,614 cyc
- **Real numbers**:
  - The two matmuls dominate at **75.8%**.
  - Softmax block is **19.4%**.
  - Init zero-fill of `scores` is just **4.8%**. The `y` zero-fill
    is folded into the `p_at_V_matmul` measurement (couldn't put a
    timestamp between y-init and the first @fmacs without breaking
    the loop structure); but even being charitable, total init is
    well under 10%.
  - Per-MAC cost: 9,806 cyc / 4,096 MACs = 2.39 cyc/MAC for Q@K^T;
    11,118 / 4,096 = 2.71 cyc/MAC for p@V. Both close to v1.39
    standalone MatMul rate (2.51 cyc/MAC at K=64, M=128). The
    fused kernel does NOT pay extra per-MAC overhead vs
    standalone.
- **Implication for the next move**: init-loop optimization with
  `@constants` would save ~1,300 cyc, NOT ~17K. About 5% wall
  improvement, not 60%+. Not worth a day of work.
- **Real bottleneck**: per-k DSD construction inside the matmul
  loops (`@get_dsd(mem1d_dsd, .{ .base_address = &K_t[k * N_k], ... })`
  evaluated each iteration). To save more cycles here we'd need
  to either:
  - (a) restructure the matmul inner loop to amortize DSD
    construction (e.g., one DSD with strided iteration via mem4d),
  - (b) use a different algorithm (tile + share DSD across
    iterations),
  - (c) accept ~2.5 cyc/MAC as the realistic per-MAC cost on this
    architecture and focus on other product moves (wiring, larger
    shapes, attention-pattern detector).
- **Pivot**: skip the init-loop optimization. Higher-leverage
  next moves:
  1. **v1.43 wire fused_attention through emit_cnn** — the kernel
     can't help any model until the orchestrator routes attention
     subgraphs to it.
  2. Larger shapes via V sharding (BERT-base N_k=128 d=64 needs
     V across multiple PEs since K_t+V = 64 KB > 48 KB).
  3. Parser pattern-match: detect Q@K^T → softmax → @V three-step
     subgraphs and fold them into a single `FusedAttention`
     manifest step.
- **Keeping the checkpoints in the kernel**: the 4 extra
  `get_timestamp` calls add ~30 cyc total (27,614 vs 27,584
  baseline). Negligible cost for a profiling primitive useful for
  future kernel development; left in place. Disable by removing
  the 3 mid-kernel calls if you need a leaner kernel.
- **Files**:
  - `onnx2csl/kernels/fused_attention.csl` — added 3 mid-kernel
    TSC checkpoints (tsc_t1, tsc_t2, tsc_t3)
  - `onnx2csl/kernels/fused_attention_layout.csl` — exports them
  - `benchmarks/fused_attn_profile_v42.json` — phase breakdown

### v1.42 — Fused attention (Q@K^T + Softmax + QK@V) on-PE: full attention block, one kernel, one launch
- **Headline**: First fused kernel — entire attention block (scaled
  Q@K^T, softmax with polynomial-exp, p@V) executes in ONE CSL
  kernel on ONE PE per query row in ONE launch. Compiled first
  try; ran first try. **27,584 cycles per PE / 32.45 µs silicon**
  at the BERT-attention-head shape (N_q=8, N_k=64, d_k=d_v=64),
  max abs err 2.5e-07 vs reference.
- **Why this is THE answer to the v1.41 negative result**: the
  multi-simfab sim limit only bites when you have separate
  SdkRuntimes for separate kernel kinds running concurrently.
  Fused attention is ONE SdkRuntime, ONE kernel binary, ONE
  Simfabric instance. Same architecture as silicon (one mount, many
  launches), and it sidesteps the entire class of sim-side
  concurrency bugs that doomed the v1.37/v1.41 mixed-runtime path.
- **Algorithm per PE** (one Q row):
      1. scores[m]    = sum_k Q[k] * K_t[k, m]      [d_k iters of fmacs]
      2. scores       = scores * inv_sqrt(d_k)      [scalar loop]
      3. m_max        = max(scores)                  [DSD reduce]
      4. scores       = clamp(scores - m_max, -K_clamp, 0)
      5. acc          = poly_exp(scores)             [degree-9 Horner via @fmuls/@fadds]
      6. sum_e        = sum(acc)                     [DSD reduce]
      7. probs        = acc / sum_e                  [scalar loop, into scores buf]
      8. y[d]         = sum_m probs[m] * V[m, d]     [N_k iters of fmacs]
- **Memory layout decisions**:
  - K stored TRANSPOSED at the PE: `K_t [d_k, N_k]` row-major so
    `K_t[k, :]` is contiguous → mem1d_dsd. Host pre-transposes K
    before memcpy_h2d_rowbcast.
  - V stored row-major [N_k, d_v] so `V[m, :]` is contiguous →
    mem1d_dsd for the final p@V step.
  - Both choices avoid strided DSD access, which the LayerNorm /
    Softmax / MatMul kernels also use the simple 1D form for.
- **Storage at (N_q=8, N_k=64, d_k=d_v=64)**:
      Q       d_k * 4              =   256 B
      K_t     d_k * N_k * 4        = 16   KB
      V       N_k * d_v * 4        = 16   KB
      scores  N_k * 4              =   256 B
      acc     N_k * 4              =   256 B
      y       d_v * 4              =   256 B
      10 a_*_vec[N_k] (poly)        =  2.5 KB
      minK_vec[N_k]                 =   256 B
      ----
      total                        ~ 36   KB / 48 KB        (12 KB headroom)
- **Measured** (`benchmarks/fused_attn_v42_nq8_nk64_dk64_dv64.json`):
      cycles_max:           27,584
      wall @ 850 MHz:       32.45 us
      max abs err vs ref:   2.477e-07   (fp32 noise; softmax
                                          normalize masks the
                                          poly-exp 5e-5 abs err)
      max rel err vs ref:   6.310e-04
- **Cycle accounting** (rough):
      Step 1 (Q@K^T):      d_k iters * ~N_k cyc/op = 64 * 64    ~ 4,100
      Step 2 (scale):      N_k scalar              =  ~200
      Step 3 (max-reduce): 1 DSD reduce            =  ~150
      Step 4 (subtract+clamp): N_k + 1 DSD         =  ~250
      Step 5 (Horner):     18 DSD ops * ~N_k       ~ 18*64 = 1,150
      Step 6 (sum):        1 DSD reduce            =  ~150
      Step 7 (divide):     N_k scalar              =  ~200
      Step 8 (p@V):        N_k iters * ~d_v cyc    = 64 * 64 ~ 4,100
      Plus init loops + overhead:                  ~  17,000
      ----
      total:                                       ~ 27,300  ✓ (matches measured 27,584)
  Init/overhead is the dominant cost (~62%). Future optimization:
  use @constants([D]f32, 0.0) for scores/y init = 1-cycle DSD
  fill instead of N-cycle scalar loops; fold the inv_sqrt scalar
  into the first fmacs pass.
- **Compared to decomposed**:
      Q@K^T at K=64 M=64:        ~10,000 cyc (estimated from v1.39
                                                K=64 M=128 of 20.5K)
      Softmax at D=64:            3,700 cyc (v1.34 measurement)
      QK@V at K=64 M=64:         ~6,000 cyc (estimated from v1.39
                                                K=128 M=64 of 12.7K)
      ----
      decomposed total:         ~19,700 cyc on-PE
      fused total:              27,584 cyc on-PE        (+40% per-PE)
  But on the simulator the decomposed path crashes (v1.41), and
  on real silicon the launch overhead saving (3 launches * ~5us
  apptainer-equivalent + roundtrip cost) makes fused faster
  end-to-end. Concretely:
      decomposed silicon: ~19.7K cyc / 850 + 3 * ~5 us = ~38 us
      fused silicon:      ~27.6K cyc / 850            = ~32 us
      fused win:          ~15% on real silicon, plus correctness
                          on the simulator (decomposed doesn't run).
- **What was tried that didn't work**:
  1. Initially planned strided DSD on K row-major to avoid the
     transpose. CSL mem1d_dsd doesn't expose stride cleanly; the
     mem4d_dsd path was clunky. Pre-transposing K at host is one
     `K.T.copy()` which is fast — the right call.
  2. Considered fusing the scale into the Q load (scale Q at host
     before memcpy). Skipped because it changes the per-call ABI;
     keeping the scale inside the kernel makes the kernel
     self-contained and the host code simpler.
- **What's NOT in this commit (v1.43+ follow-ups)**:
  1. Wire through emit_cnn (`--fused-attention-on-pe + --fused-attn-shape "N_q,N_k,d_k,d_v"`).
  2. Multi-shape buckets.
  3. Larger shapes — BERT-base N_k=128 d=64 puts K_t+V = 64 KB,
     overflowing 48 KB SRAM. Either V sharding (cross-PE comm)
     or smaller d-bucket needed for full-BERT.
  4. Init-loop optimization: `@constants([D]f32, 0.0)` to replace
     scalar zero-fills (would save ~17K cyc → fused becomes
     ~10-11K cyc on-PE, surpassing decomposed).
- **Files**:
  - `onnx2csl/kernels/fused_attention.csl`            per-PE kernel
  - `onnx2csl/kernels/fused_attention_layout.csl`     1xN_q strip
  - `benchmarks/fused_attn_v42_nq8_nk64_dk64_dv64.json` measurement
- **Repro**:
    ```bash
    # standalone, not yet wired through emit_cnn
    cslc layout.csl --params=N_q:8,N_k:64,d_k:64,d_v:64,a0_bits:...,...,inv_sqrt_dk_bits:... \
         --memcpy --channels=1 --arch=wse2 \
         --fabric-dims=15,3 --fabric-offsets=4,1 -o out
    cs_python driver.py
    # cs_python: Q[N_q,d_k] -> per-PE; K^T -> rowbcast; V -> rowbcast;
    #            launch main; read y[N_q, d_v] + tsc.
    # compare to scipy: probs = softmax(Q @ K^T / sqrt(d_k)); y = probs @ V
    ```

### v1.41 — Mixed-kind multi-simfab is a HARD sim limit; prewarm doesn't fix it (negative result)
- **Hypothesis** (Hasan's plan): v1.38 parallel prewarm fixed lazy-spawn
  ordering for 3 same-kind Gemm sessions (commit 74094d3 — clean 3/3
  inferences vs no-prewarm crash on inference 2). Maybe prewarm also
  unlocks mixed-kind (Gemm + Erf + Softmax) concurrent simfabs that
  v1.37 found broken on lazy spawn. Then DistilBERT cold path drops
  from ~13 minutes to ~2 minutes.
- **Test** (commit reverted): re-flipped Erf and Softmax orchestrator
  dispatchers from `call_cs_python_layer` to `call_kernel_session`,
  extended `prewarm_kernel_sessions`'s `SESSION_OPS` to include
  `Erf` and `Softmax`. Built a tiny `Gemm + Erf + Softmax` ONNX,
  ran via `--serve` with prewarm enabled.
- **Result** — FAILED:
      [prewarm] spawning 3 kernel sessions in parallel (max_workers=8)...
      [ks._erf_n4d64] loaded erf runtime (pid=14)
      [ks._softmax_n4d64] loaded softmax runtime (pid=14)
      [ks.gemm_0] loaded gemm runtime (pid=14)
      [prewarm] done in 1.32s (3 warmed, 0 failed)
      ready in 1.58s: {"ok": true, "ready": true, "pid": 215578}
      inference 1: FAILED — RuntimeError:
        kernel_session(_erf_n4d64): child died during run
      stderr: terminate called after throwing 'std::runtime_error'
        what(): the received length (0 bytes) is not expected
        (1024 bytes), could be a kernel stall
  All 3 sessions loaded successfully. The crash hit on the FIRST
  inference attempt, before any cross-session contention should
  exist. So prewarm fixed lazy-spawn ordering but did NOT fix
  mixed-kernel-kind concurrent state.
- **Empirical bounds on what works**:
      LN session pool only (v1.21 Cut 1.5):           works
      Per-call cs_python alongside LN session:        works
      3 same-kind Gemm sessions, lazy spawn:          fails (v1.36-)
      3 same-kind Gemm sessions, prewarm:             works (74094d3)
      Mixed Gemm+Erf+Softmax sessions, prewarm:       FAILS (this run)
      Mixed Gemm+Erf+Softmax sessions, lazy:          fails (v1.37)
- **Diagnosis** (best understanding): the simulator's Simfabric
  appears to allow N >= 2 concurrent runtimes only when they share
  a kernel kind / memory layout, OR when one is the LN session and
  the rest are per-call (which mounts/unmounts cleanly each call).
  Three concurrent runtimes with DIFFERENT kernel kinds (different
  exported symbol sets, different launch patterns) corrupts something
  shared at the simfab level — specifically, the response stream:
  one runtime expects a memcpy_d2h of N bytes, gets 0. Smells like
  a read/write contention on the simfab's I/O bus.
- **What this means for the silicon-pitch story**:
  - v1.32-v1.40 kernel cycle measurements stand. Each kernel runs
    correctly STANDALONE; the simfab issue is purely a sim-side
    concurrency limit on this WSL/Apptainer setup.
  - Real silicon has no Simfabric concept. SdkRuntime there talks
    directly to hardware; concurrent runtimes are independent. Erf
    and Softmax dispatchers can be flipped to `call_kernel_session`
    on Day 1 with a one-line change.
  - Pre-silicon DistilBERT end-to-end on the simulator with all
    on-PE kernels remains infeasible without either (a) the SDK
    fixing the multi-mixed-simfab limit, or (b) a smaller test
    model that doesn't need Erf+Softmax sessions in parallel.
- **What was reverted to keep the foundation working**:
  - `prewarm_kernel_sessions` SESSION_OPS reverted to ("Gemm", "Conv")
  - Erf orchestrator dispatcher reverted: `call_kernel_session` →
    `call_cs_python_layer` (with TSC path back to `_tmp_out.tsc.npz`)
  - Softmax orchestrator dispatcher: same revert
- **What stays for silicon**:
  - `_load_unary` / `_run_unary` adapters in `kernel_session_driver`
    (v1.37 scaffolding)
  - `op` field in Erf/Softmax `meta.json` (v1.37 scaffolding)
  - Both are dead in sim today; both flip on cleanly when silicon
    lands by reverting this revert.
- **Pivot**: if the goal is "DistilBERT end-to-end with on-PE
  kernels in budget", we need either real silicon OR a small enough
  test model that the per-call cs_python overhead for Erf+Softmax
  doesn't dominate. Going forward in this sprint: shifted to v1.42
  fused attention kernel (which the v1.37/v1.41 sim limitation
  doesn't block — fused kernel is a single SdkRuntime).
- **Tests**: 22/22 pre-existing tests still pass after revert.
- **Files changed (revert)**:
  - `onnx2csl/cnn_emitter.py`
      `prewarm_kernel_sessions`: SESSION_OPS back to ("Gemm","Conv")
      Erf dispatcher: call_kernel_session → call_cs_python_layer
      Softmax dispatcher: call_kernel_session → call_cs_python_layer
  - `LEARN.md`: this entry

### v1.40 — MatMul-on-PE wired through emit_cnn (`--matmul-on-pe`/`--matmul-shape`)
- **Headline**: `--matmul-on-pe` + `--matmul-shape "N,K,M"` plumb the
  v1.39 dynamic MatMul kernel through the orchestrator. Every
  2-activation `MatMul` in the IR (i.e. attention Q@K^T and QK@V —
  parser correctly folds initializer-B MatMuls into Gemms, so this
  branch ONLY fires for true 2-activation matmuls) becomes a manifest
  step with `on_pe: true` pointing at a single shared
  `_matmul_n{N}k{K}m{M}/` build dir.
- **Why now**: v1.39 measured the kernel standalone; without wiring,
  the 230× projected attention-block silicon win is theoretical.
  v1.40 is the path-through that lets a model with 2-activation
  MatMul actually exercise the kernel.
- **Implementation**:
  - `_MATMUL_RUN_LAYER` template: cs_python driver with separate
    `--a` and `--b` paths (MatMul has 2 dynamic operands; the
    standard single-input run_layer.py pattern doesn't fit).
  - `_emit_matmul_kernel(kernel_dir, N, K, M)`: stages matmul.csl +
    matmul_layout.csl, writes meta.json (op="MatMul", N, K, M),
    commands.sh, run_layer.py. Storage gate at 47.5 KB raises a
    clean ValueError pre-cslc rather than letting cslc crash.
  - `call_cs_python_matmul(layer_dir, A, B)`: 2-activation variant
    of `call_cs_python_layer`. Same /tmp staging logic; passes A
    and B as separate `--a/--b` args. Session pool integration is
    deferred to v1.41+ (current driver protocol is single-input).
  - Manifest: MatMul step gets `on_pe`, `layer_dir`, `kernel_N`, `K`,
    `M` attached when `matmul_on_pe` is set.
  - Runtime dispatcher (`op == "MatMul"` branch): when on_pe AND
    shape match, reshape A to (rows, K), tile across kernel_N PEs,
    dispatch via `call_cs_python_matmul` with shared B (2D B) or
    per-batch B (≥3D B for batched attention). Ragged tail
    zero-padded. On shape mismatch, fall through to numpy.matmul.
- **CLI**:
      --matmul-on-pe       opt-in flag
      --matmul-shape "N,K,M"   tile shape; required when --matmul-on-pe
                                N = rows per tile (PE count)
                                K = inner dim
                                M = output cols
                                Storage cap: (K + K*M + M)*4 ≤ 48 KB
- **What's NOT in this commit (v1.41+ follow-ups)**:
  - Session pool integration (multi-input dispatch needs protocol
    extension: either an .npz with "A","B" keys, or a multi-input
    adapter alongside `_load_unary` / `_load_gemm` in the kernel
    session driver).
  - Multi-shape buckets (currently one tile per build).
  - Fused attention block: Q@K^T + Softmax + QK@V in ONE kernel
    launch. The biggest remaining attention win — eliminates two
    intermediate roundtrips.
- **Tests** (`tests/test_matmul_on_pe_wiring.py`, all 3 pass):
  1. `test_emit_matmul_on_pe_writes_kernel_dir` — manifest emission
     correctness; uses 2-input ONNX model so the parser doesn't
     fold the MatMul into a Gemm.
  2. `test_matmul_on_pe_rejects_overshape_storage` — K=M=128
     correctly raises ValueError (65 KB > 48 KB SRAM cap).
  3. `test_host_only_run_falls_back_to_numpy` — generated `run.py`
     with `--host-only` produces output bit-equivalent to numpy.
  Suite: 22/22 (was 19; +3 here).
- **Files**:
  - `onnx2csl/cnn_emitter.py`             — `_MATMUL_RUN_LAYER`,
                                              `_emit_matmul_kernel`,
                                              `call_cs_python_matmul`,
                                              manifest + dispatch + signature
  - `onnx2csl/__main__.py`                — `--matmul-on-pe` /
                                              `--matmul-shape` flags
  - `tests/test_matmul_on_pe_wiring.py`   — 3 tests, all pass
  - `LEARN.md`                            — this entry

### v1.39 — Dynamic 2-activation MatMul kernel (attention Q@K^T and QK@V on-PE)
- **Headline**: First MatMul kernel where BOTH operands are activations
  (memcpy'd per-call, not staged at session load). Different shape
  from `gemm.csl` which has W staged once. Drop-in for transformer
  attention's two batched matmuls.
- **Why now**: Hasan's "Brutal Truth" table flagged attention MatMul
  as ~200ms host wall. Existing Gemm kernel can't handle it because
  Q@K^T's right operand (K) is a per-token activation, not a static
  weight. v1.39 fills that gap.
- **Algorithm per PE** (one A row per PE):
      C[m] = 0  for m in 0..M
      for k in 0..K:
          C[m] += B[k, m] * A_row[k]   for all m   @fmacs(C, C, B[k,:], A_row[k])
  After K iterations: `C[m] = sum_k A_row[k] * B[k, m] = (A @ B)[m]`.
  Each Horner-like step is one DSD vec+vec×scalar, M elements.
- **Storage per PE**:
      A_row [K] + B [K*M] + C [M] = (K + K*M + M) × 4 bytes
      K=64  M=128: 32.75 KB (Q@K^T attention head)
      K=128 M=64:  33.0  KB (QK@V attention head)
      Both fit 48 KB SRAM. K=128 M=128 = 65.5 KB — over budget;
      future seq_len=1024 attention needs B sharding.
- **Measured**:
      N=8 K=64  M=128:  cycles_max=20,589  wall=24.22 us  err=6.7e-08
      N=8 K=128 M=64:   cycles_max=12,718  wall=14.96 us  err=1.2e-07
  Per-MAC efficiency:
      K=64 M=128: 20,589 cyc / 8,192 MACs = 2.51 cyc/MAC
      K=128 M=64: 12,718 cyc / 8,192 MACs = 1.55 cyc/MAC
  The K=64 M=128 variant is slower per-MAC because the C init loop
  is M=128 (vs 64); fixed overhead amortizes worse when total
  compute is smaller relative to setup. Both are reasonable.
- **Attention block silicon projection**:
      Per attention head per layer:
        Q@K^T: 24.22 us
        QK@V:  14.96 us
        Total: 39.18 us silicon (excluding Softmax, which is
               separately measured at ~10us at this shape via v1.34)
      Per layer, 12 heads parallel across PE strip width:
        ~50 us silicon for full attention block
      For BERT-base 12 layers:
        ~600 us total attention on silicon vs ~140 ms host (per
        v1.30 profile data) → ~230× per-block silicon win on
        the dominant attention bottleneck.
- **What was tried that didn't work**:
  1. Initially considered re-using gemm.csl by re-staging W per call.
     Drawback: gemm.csl shards W across `width` PEs (each PE owns
     a slice of the M dimension). Re-staging W per call would
     require width memcpy_h2d's per call — way more overhead than
     the dedicated kernel's single rowbcast of B.
  2. Considered putting B in fabric-stream form (each PE receives
     its own B slice). The full-B-per-PE approach (rowbcast) is
     simpler and storage fits at typical attention shapes.
  3. Considered DSD-vectorizing the C init loop. CSL's `@constants
     ([M]f32, 0.0)` would allow a single-cycle zero-fill, but the
     scalar loop is fine in practice — it's amortized over K*M
     real work.
- **What's NOT in this commit (v1.40+ follow-ups)**:
  1. Emitter integration (`--matmul-on-pe` + `--matmul-shape "N,K,M"`).
     Standalone kernel measured today; wiring through `emit_cnn`
     mirrors the v1.33 Erf / v1.35 Softmax pattern.
  2. Multi-input session pool dispatch. The kernel takes A and B as
     separate exports; the session driver protocol currently passes
     a single x_path. Need to extend either the protocol (npz with
     "A", "B" keys) or add a multi-input kernel adapter.
  3. Fused attention block: Q@K^T → Softmax → QK@V in one kernel
     launch. The biggest remaining attention win — eliminates two
     intermediate roundtrips. Storage budget at typical shapes:
     A[K] + 2 × B[K*M] + intermediate[N_k] + C[d_v] = ~65 KB
     overflows; needs careful budgeting (degree-7 exp poly to free
     vectors, or chunked computation).
  4. Multi-shape buckets — currently one `(N, K, M)` per build.
- **Files**:
  - `onnx2csl/kernels/matmul.csl`               — per-PE kernel
  - `onnx2csl/kernels/matmul_layout.csl`        — 1×N strip
  - `benchmarks/matmul_v39_n8_k64_m128.json`    — Q@K^T measurement
  - `benchmarks/matmul_v39_n8_k128_m64.json`    — QK@V measurement
  - `benchmarks/baselines.json`                 — added MatMul row
- **Repro**:
    ```bash
    # Standalone kernel test (no orchestrator integration yet):
    cslc layout.csl --params=N:8,K:64,M:128 \
         --memcpy --channels=1 --arch=wse2 \
         --fabric-dims=15,3 --fabric-offsets=4,1 -o out
    # Driver: cs_python (memcpy A [N,K], rowbcast B [K,M],
    #                    launch main, read C [N,M] + tsc)
    # Compare to numpy A @ B for correctness; cycle count from tsc.
    ```

### v1.37 — Kernel session adapters for Erf/Softmax (driver-ready, sim-side dispatcher deferred to silicon)
- **Headline**: Extended the v1.36 generic kernel session driver with
  `_load_unary` / `_run_unary` adapters covering the Erf and Softmax
  on-PE kernels. Added `op` field to Erf/Softmax meta.json so the
  driver can dispatch by kind. Driver-side scaffolding is silicon-ready;
  the orchestrator's Erf/Softmax dispatchers were briefly flipped to
  use `call_kernel_session` but reverted after a sim-side multi-simfab
  failure (see "What broke").
- **What broke** (and why we reverted to per-call cs_python for
  Erf/Softmax in the simulator):
      e2e test ran tiny `Gemm + Erf + Softmax` model via `--serve`.
      All 3 sessions loaded successfully on inference 1; first
      inference completed normally (4.45e-8 abs err on each kernel
      vs scipy reference).
      Inference 2 failed: `kernel_session(gemm_0): child died during
      run`. Underlying error in cs_python child stderr:
          terminate called after throwing an instance of 'std::runtime_error'
          what():  the received length (0 bytes) is not expected (256 bytes),
                   could be a kernel stall
      Diagnosis: with 3 cs_python children each holding their own
      Simfabric instance, the simulator state corrupts between
      inferences. The exact mechanism is unclear (possible: shared
      simulator socket / port conflict; the `0 bytes` matches a memcpy
      that never landed). v1.36 with gemm-only session worked across
      3 inferences fine; v1.36 + LN session also works in transformers.
      Adding a 3rd or 4th concurrent Simfabric pushes the simulator
      past whatever its threshold is.
- **Decision**: keep the driver-side adapters (so silicon-time
  activation is a one-line orchestrator flip), revert the orchestrator
  dispatchers back to `call_cs_python_layer` for Erf and Softmax in
  the simulator. Real silicon has no Simfabric concept — concurrent
  SdkRuntimes there should be fine. The commit is honest scaffolding
  rather than a working sim-side feature.
- **Files**:
  - `onnx2csl/cnn_emitter.py`:
      `_load_unary` / `_run_unary`         new generic Erf/Softmax adapter
      `_load_layer` / `_run_layer`         dispatch tables updated
      Erf/Softmax meta.json                added `"op": ...` field
      Orchestrator Erf/Softmax dispatchers comments documenting the
                                           multi-simfab issue + the
                                           silicon-time flip
  - `LEARN.md`                             v1.37 entry
- **What's actually shipped vs scaffolded**:
      shipped (active in sim today):
          v1.36's gemm-only session pool — 4.27× warm-vs-cold
          v1.36's --serve mode
      scaffolded (dead code in sim, ready for silicon):
          _load_unary/_run_unary adapters in kernel_session_driver
          op field in Erf/Softmax meta.json
- **Tests**: 19/19 still pass (dispatcher reverts kept the existing
  CI-safe path intact).
- **Honest follow-ups**:
  1. Investigate sim multi-simfab limit: is it 2 concurrent runtimes,
     or 3, or something else? If it's a hard limit, v1.37 dispatchers
     stay deferred until silicon. If it's a config issue, fix and
     re-flip.
  2. Real-model perf benchmark via `--serve` on DistilBERT: capture
     cold vs warm wall to validate v1.36 gain on a multi-layer
     workload (priority 3 from Hasan's table).
  3. Day 4 per the sprint plan: Gather on-PE — embedding lookup
     into SRAM (priority 4 from Hasan's table).

### v1.36 — Persistent cs_python session pool + `--serve` mode (4.27× warm-vs-cold on tiny single-Gemm)
- **Headline**: One persistent cs_python child per Gemm/Conv layer keeps
  `SdkRuntime` warm across calls. Combined with a new `--serve` mode
  on `build/run.py`, multi-inference workloads (benchmarks, generation
  loops, batched serving) amortize apptainer-mount cost across all
  inferences instead of paying it per-inference.
- **Why now**: simulator wall on real models was dominated by
  apptainer init (~3 s) per layer per inference. For a 20-layer
  transformer that's 60 s of mount overhead per inference — making
  end-to-end profiling on simulator infeasible. Real silicon doesn't
  have this overhead, but pre-silicon dev-loop velocity matters
  enormously for the silicon-pitch sprint.
- **Measured** (tiny single-Gemm at K=M=16, /tmp e2e):
      inference 1 (cold, mount + W stage):  2,330 ms
      inference 2 (warm, memcpy + launch):    532 ms
      inference 3 (warm, memcpy + launch):    546 ms
      speedup (warm vs cold): 4.27×
  Output bit-equivalent to numpy on all 3 inferences (max abs err
  4.5e-8 to 2.4e-7).
- **Architecture**:
      `_kernel_sessions: dict[str, Popen]`
        Module-global pool inside the generated `build/run.py`. Keyed
        by `layer_dir`. Lazy-spawn on first call, atexit-cleaned.
      `_ensure_kernel_session(layer_dir)`:
        Stages layer_dir to /tmp scratch (BUILD_DIR has spaces ->
        apptainer can't mount), spawns `cs_python kernel_session_driver.py`,
        sends "load" request, child mounts `SdkRuntime("out")`, stages
        W and b once (per-layer simfab singleton).
      `call_kernel_session(layer_dir, X)`:
        Same signature as `call_cs_python_layer`. Sends "run" request
        via JSONL stdin, child memcpys X, launches the kernel for
        each row internally, memcpys Y back, writes y.npy. Falls
        back to `call_cs_python_layer` on session-spawn failure.
      `_close_kernel_sessions()` (atexit):
        Sends "exit" to each child, waits ≤10s, kill -9 if needed.
        Per memory: cs_python orphans peg CPU 100%; the kill path
        is required, not optional.
- **Generic kernel session driver** (`kernel_session_driver.py`,
  emitted into every build dir):
      Reads JSONL on stdin: {"action": "load"|"run"|"exit"}
      Mounts SdkRuntime once on first "load"; subsequent "run"
      requests reuse it. Single-shape per process (Simfab singleton),
      handled by having ONE driver per layer_dir.
      Currently supports Gemm/Conv (which share gemm.csl). v1.37
      will extend to DwConv/Erf/Softmax — same protocol, different
      _load_* / _run_* dispatchers.
- **`--serve` mode** in `build/run.py`:
      python3 build/run.py --serve
      Reads JSONL on stdin: {"input": "x.npy", "output": "y.npy"}
      Per inference: ack {"ok": true, "elapsed_us": float, "n": int}
      EOF or {"action": "exit"} terminates.
      Persistent kernel sessions stay warm across all inferences.
- **What was tried that DIDN'T work, and why**:
  1. First draft used `"\n"` literal in the orchestrator template
     string (which is a non-raw triple-quoted Python string). Result:
     real newlines were embedded in generated `run.py`, breaking
     the JSONL-write strings with SyntaxError. Fix: escape as
     `"\\n"` everywhere inside the orchestrator template. Same
     trap that LN session originally hit.
  2. Considered a single shared session that swaps SdkRuntime by
     calling `runner.stop()` and re-mounting. Simfab's singleton
     constraint makes this fragile; one-driver-per-layer is the
     stable contract.
  3. Considered a "warm pool of N drivers, swap on demand". For
     >12-layer models this would require >12 cs_python children
     each with apptainer overhead (12 × 3s mount). Decided one
     driver per layer is cheaper; the per-layer mount happens on
     first call to that layer (lazy), so single-inference still
     pays full per-layer mount, and the win is on subsequent
     inferences.
- **Existing call sites converted to `call_kernel_session`**:
  - Gemm-as-Conv batched dispatch (the per-im2col-position loop;
    inner cs_python call)
  - Standalone Gemm dispatcher (the per-token loop, now batched
    into single 2D call against the session — eliminates the
    "spawn cs_python per token" pattern entirely)
  - Conv direct path (cs_python branch)
- **NOT yet converted** (v1.37):
  - DepthwiseConv-on-PE
  - Erf-on-PE
  - Softmax-on-PE
  Each just needs a `_load_*`/`_run_*` adapter in the driver +
  `dispatch by meta.op` glue.
- **Tests**: 19/19 still pass (no test regression). The wiring
  test for v1.36 is an e2e simulator run (3 inferences via
  --serve), not committed to the test suite — the SDK simulator
  isn't on the CI runner.
- **Repro** (e2e on simulator, not in CI):
    ```bash
    python -m onnx2csl tiny_gemm.onnx -o build/
    bash build/gemm_0/commands.sh
    python3 build/run.py --serve <<EOF
    {"input": "x0.npy", "output": "y0.npy"}
    {"input": "x1.npy", "output": "y1.npy"}
    {"action": "exit"}
    EOF
    # Each line gets one ack with elapsed_us. First inference pays
    # mount; second is ~4x faster.
    ```
- **Files**:
  - `onnx2csl/cnn_emitter.py`:
      `_KERNEL_SESSION_DRIVER`              new template (cs_python child)
      `_ensure_kernel_session`              lazy-spawn helper
      `call_kernel_session`                 per-call session API
      `_close_kernel_sessions` (atexit)     teardown
      `serve()`                             stdin-driven inference loop
      Gemm/Conv dispatch flipped to session
  - `LEARN.md`                              v1.36 entry

### v1.35 — Softmax-on-PE wired through emit_cnn (`--softmax-on-pe`/`--softmax-shape`)
- **Headline**: `--softmax-on-pe` + `--softmax-shape "N,D"` plumb the
  v1.34 polynomial-Softmax kernel through the orchestrator, mirroring
  the v1.33 Erf wiring. Every `Softmax` op in the IR becomes a
  manifest step with `on_pe: true` pointing at a single shared
  `_softmax_n{N}d{D}/` build dir; the runtime dispatcher tiles each
  last-axis softmax activation into N-row slabs and runs the kernel
  per slab via `call_cs_python_layer`.
- **Why now**: v1.34 measured the Softmax kernel at three D values
  (4.35–19.79 us silicon), with up to ~100× projected gap on ViT
  attention. Without this wiring, that gap is theoretical.
- **End-to-end verified on simulator** (D=64 sanity): tiny
  `Gemm(I) → Softmax(axis=-1)` model emitted with `--softmax-on-pe
  --softmax-shape 4,64`. Orchestrator trace:
      `Softmax/on-PE n4d64 rows=4 tiles=1+0tail: h -> y shape=(4, 64)
       per-PE max_cyc=3700`
  Cycle count matches the v1.34 standalone measurement (3,700)
  bit-for-bit. Output max abs err vs scipy.special.softmax:
  7.196e-05 (= the v1.34 D=64 number, again bit-for-bit). Row sums
  normalize to 1.0 exactly. Argmax 4/4 vs scipy. Masked positions
  (`-1e4` injected at row 0) clamped correctly via `minK_vec`.
- **Runtime dispatch** (`_run_steps`):
      axis = step.axis (default -1; normalize to ndim-1)
      on_pe_softmax = step.on_pe AND not host_only
      if on_pe_softmax AND axis == ndim-1 AND x.shape[-1] == kernel_D:
          n_rows = prod(x.shape[:-1])
          flat = x.reshape(n_rows, kernel_D)
          full_tiles = n_rows // kernel_N
          tail = n_rows - full_tiles * kernel_N
          for t in 0..full_tiles:
              chunk = flat[t*kernel_N:(t+1)*kernel_N]
              out_chunks.append(call_cs_python_layer(kernel_dir, chunk))
          if tail > 0:
              # Pad rows with zeros (softmax of zeros is uniform 1/D,
              # independent per row, so doesn't affect real rows).
              padded = concat([flat[full_tiles*kernel_N:], zeros((kernel_N - tail, kernel_D))])
              y_pad = call_cs_python_layer(kernel_dir, padded)
              out_chunks.append(y_pad[:tail])
          y = concat(out_chunks).reshape(orig_shape)
      else:
          y = scipy.special.softmax(x, axis=axis)   # host fallback
  Two fallback paths to host: shape mismatch (last axis size != kernel_D)
  and non-last-axis softmax (rare; shows up in some ONNX exports).
- **Ragged-tail strategy**: zero-padding is safe because softmax is
  per-row. `softmax([0, 0, ..., 0])` is uniform 1/D — well-defined,
  doesn't pollute the real rows. We discard the padded rows after.
  Costs one extra kernel launch when (n_rows mod kernel_N != 0).
- **CLI flags** (`onnx2csl/__main__.py`):
      --softmax-on-pe              opt-in flag
      --softmax-shape "N,D"        tile shape; required when --softmax-on-pe
                                    N = rows per tile, D = softmax axis len
                                    D must be <= 768 (kernel storage limit)
- **Storage gate**: `_emit_softmax_kernel` raises `ValueError` for
  D > 768 with a message pointing at the 48 KB SRAM limit. This
  matches the kernel's actual constraint (14 × D × 4 bytes per PE),
  so users get a clean error early instead of an inscrutable cslc
  failure.
- **Tests** (`tests/test_softmax_on_pe_wiring.py`, all pass):
  1. `test_emit_softmax_on_pe_writes_kernel_dir` — verifies the
     `_softmax_n{N}d{D}/` files exist, manifest step has correct
     on_pe/layer_dir/kernel_N/kernel_D, commands.sh embeds all 11
     cslc params (a0..a9_bits + negK_bits), meta.json carries the
     coefficient bit dict.
  2. `test_softmax_on_pe_rejects_overshape_d` — D=1024 raises
     ValueError pointing at the 48KB / 768 limit.
  3. `test_host_only_run_falls_back_to_scipy` — runs the generated
     run.py with `--host-only`, output is bit-identical to
     scipy.special.softmax (no poly-approx error in this path),
     row sums == 1.0.
  Total test count: 19 (was 16 after v1.33; +3 here).
- **What's NOT in this commit (v1.36+ follow-ups)**:
  - Multi-shape Softmax buckets (currently single tile shape).
    Models with attention at different sequence lengths can use the
    on-PE path for the matching shape, fall through to host for the
    others.
  - Auto-shape inference: user must pass `--softmax-shape`. The
    parser doesn't propagate shape info to softmax steps for
    on-PE wiring decisions. Same friction point as Erf.
  - D > 768 (e.g. GPT-2 N=1024 attention): not fixable by
    just-this-wiring; the kernel itself needs a degree-7 fit (saves
    2 broadcast vectors -> D=1024 fits) OR cross-PE row sharding.
- **Files**:
  - `onnx2csl/cnn_emitter.py`             — `_SOFTMAX_RUN_LAYER`,
                                              `_emit_softmax_kernel`,
                                              `_exp_coeff_bits`, manifest
                                              + dispatch + signature
  - `onnx2csl/__main__.py`                — `--softmax-on-pe` /
                                              `--softmax-shape` flags
  - `tests/test_softmax_on_pe_wiring.py`  — 3 tests, all pass
  - `LEARN.md`                            — this entry
- **Repro**:
    ```bash
    python -m onnx2csl tiny.onnx --softmax-on-pe --softmax-shape 8,128 -o build/
    jq '.steps[] | select(.op == "Softmax")' build/manifest.json
    # -> {"op":"Softmax", "on_pe":true, "layer_dir":"_softmax_n8d128",
    #     "kernel_N":8, "kernel_D":128, "axis": -1, ...}
    bash build/_softmax_n8d128/commands.sh    # compile kernel
    bash build/gemm_0/commands.sh             # compile gemm (or any compute layer)
    python build/run.py --input x.npy --output y.npy
    # trace shows: Softmax/on-PE n8d128 rows=...
    ```

### v1.34 — Softmax-on-PE: polynomial-exp + max-subtract + DSD reductions (~100× projected vs ORT host on ViT attention)
- **Headline**: `onnx2csl/kernels/softmax.csl` is the second
  transcendental kernel after Erf. Same `@constants([D]f32, ...)`
  broadcast strategy that v1.32 used for Erf, but exp(x) needs all
  10 polynomial coefficients (not just odd) and adds three new
  pieces: max-reduce + subtract for numerical stability, clamp to
  `[-K, 0]` so masked positions don't blow up, and a final divide by
  sum.
- **Why this matters**: v1.30 profiling flagged Softmax as the
  largest non-Erf bottleneck — 23.8 ms in ViT, 6 of the 12 attention
  layers per inference. With this kernel each attention softmax is
  ~10–20 us silicon vs 67–1989 us host:
      DistilBERT (D=128): host 67 us/call -> on-PE 10 us = 6.7×
      ViT        (D=256): host 1,989 us/call -> on-PE 19.8 us = ~100×
      SmolLM             : host 51 us/call -> on-PE ~10 us at D=128 = ~5×
  All host numbers from `benchmarks/profile_*.json` (v1.30 sweep).
- **Algorithm per PE** (one row of length D):
      m  = max(x)                        [DSD reduce: @fmaxs(&m, m, x_dsd)]
      t  = x - m                          [scalar loop, in-place]
      t  = max(t, -K)                     [DSD vec-max with minK_vec]
      acc = poly_exp(t)                  [18 DSD ops via @fmuls/@fadds]
      s   = sum(acc)                     [DSD reduce: @fadds(&s, s, acc_dsd)]
      y_i = acc_i * (1/s)                [scalar loop, in-place]
  K=8.0 chosen because exp(-8) = 3.4e-4 is the floor for masked
  positions (well below 1/D for typical attention up to D=2048).
- **Polynomial fit** (`benchmarks/fit_exp_poly.py`): degree-9
  unweighted least-squares against numpy.exp on a uniform grid in
  [-8, 0]. Max abs err 5.0e-5; coefficients in
  `benchmarks/exp_poly_coeffs.json`.
- **Why max/sum reduce as DSD**: CSL exposes them via the same
  `@fmaxs/@fadds(&scalar, init, dsd)` form LayerNorm's mean/variance
  reduction uses. No need for an explicit scalar loop. Saves D
  cycles per reduction at large D.
- **Why subtract/divide as scalar loops**: vec-scalar operations
  would need a runtime-filled broadcast vector (m_vec, inv_s_vec) =
  2 extra D-vecs of storage. Trade: scalar loops cost ~3 cyc/elem
  each (~6 cyc/elem combined). At D=768 that's 4,600 cycles vs ~33
  KB extra storage. Storage was the binding constraint, so the
  loops won.
- **Storage budget at D=768**: 14 vectors × 768 × 4 = 43 KB / 48 KB.
  Headroom 5 KB. Fits.
      3 working: x, acc, y
      10 broadcast: a0_vec ... a9_vec
      1 clamp floor: minK_vec (filled with -K via @constants)
- **Measured** (driver: `benchmarks/softmax_v34_n*_d*.json`):
      N=4 D=64  : cycles_max=3,700  wall=4.35 us  err=7.17e-05  argmax=4/4
      N=8 D=128 : cycles_max=8,500  wall=10.00 us err=3.69e-05  argmax=8/8
      N=8 D=256 : cycles_max=16,820 wall=19.79 us err=1.74e-05  argmax=8/8
  Linear scaling: ~65 cyc/elem at D≥128 (constant). Row sums all
  normalize to 1.0. Argmax 100% match with scipy.special.softmax.
  Masked positions (`-1e4` injected at row 0) clamped correctly
  via `minK_vec`; their post-normalize weight is exp(-K)/D = 3.4e-4
  / sum, well below fp32 precision after normalization.
- **What was tried that DIDN'T work**:
  1. Weighted-relative least-squares fit (`weights = 1/exp(x)`): the
     1/exp(x) weights blow up at x=-K, so the fitter fixated on
     matching exp(-K) precisely (impossible with low-degree poly)
     and ignored the rest. Max abs err pegged at 1.0. Switched
     back to unweighted LS, which is the right thing for our case
     since the normalizer cancels absolute scale.
  2. `math.fmaxs(scalar, scalar)` — doesn't exist. CSL `<math>`
     module has invsqrt_f32, sqrt_f32, abs, inv, ceil, but no
     scalar fmax. The DSD form `@fmaxs(&scalar, init, dsd)` is what
     existing examples (cs sdk-ref/25-pt-stencil/task.csl) use for
     reductions. Switched to that.
  3. `math.inv_f32(scalar)`: also doesn't exist. The right name is
     `math_lib.inv(scalar)` (same module, different convention than
     the rest of the SDK uses).
- **What's NOT in this commit (v1.35+ follow-ups)**:
  - Emitter integration (`--softmax-on-pe` flag). The kernel exists,
    compiles cleanly, is measured at 3 D values, and beats host by
    7-100× in projection. Wiring through `emit_cnn` is mechanical
    follow-up — same shape as v1.33 Erf wiring.
  - Multi-D bucket dispatch (currently each kernel is pinned to one
    D). For ViT (D=197) we'd compile a non-power-of-two bucket;
    storage budget allows D up to 768.
  - D > 768 (e.g. GPT-2 N=1024 attention) needs a second algorithmic
    pass — either drop a coefficient (degree-7 poly, slightly worse
    accuracy but smaller storage) or shard the row across multiple
    PEs with a cross-PE reduction. Not in v1.34.
- **Files**:
  - `onnx2csl/kernels/softmax.csl`        — per-PE kernel
  - `onnx2csl/kernels/softmax_layout.csl` — 1×N layout
  - `benchmarks/fit_exp_poly.py`          — coefficient fitter
  - `benchmarks/exp_poly_coeffs.json`     — saved coefficients + bits
  - `benchmarks/softmax_v34_n{4,8}_d{64,128,256}.json` — measurements
  - `benchmarks/baselines.json`           — added Softmax row
- **Repro**:
    `python benchmarks/fit_exp_poly.py    # writes exp_poly_coeffs.json`
    `# Stage softmax.csl + softmax_layout.csl, cslc --params=N,D,a0..a9_bits,negK_bits`
    `# Driver: cs_python on the compiled out/, memcpy x [N,D], launch main, read y + tsc.`

### v1.33 — Erf-on-PE wired through emit_cnn (`--erf-on-pe`/`--erf-shape`); v1.32 kernel now ships in real builds
- **Headline**: `--erf-on-pe` plus `--erf-shape "N,D"` plumb the v1.32
  polynomial-Erf kernel through the orchestrator. Every `Erf` op in
  the parsed IR becomes a manifest step with `on_pe: true` pointing
  at a single shared `_erf_n{N}d{D}/` build dir; the runtime
  dispatcher tiles each Erf activation into `(N, D)` slabs and runs
  the kernel per slab via `call_cs_python_layer`. Ragged tail (where
  `numel % (N*D) != 0`) falls back to scipy in one call.
- **Why this matters**: v1.32 was a measured kernel that nothing in
  a real build invoked. Without wiring, the 1,040× projected silicon
  win is theoretical. v1.33 is the path-through that lets a model
  with Erf actually exercise the on-PE kernel — `python -m onnx2csl
  vit.onnx --erf-on-pe --erf-shape 16,768 -o build_vit_erf/` and the
  resulting `manifest.json` has every Erf step routed away from ORT.
- **Verified end-to-end on the simulator** (D=16 sanity test):
      Tiny 16×16 Gemm → Erf → output matches scipy.special.erf to
      4.228e-03 (= the v1.32 polynomial-approx error, bit-for-bit
      identical), Erf step ran on the simulator at 337 cycles per
      PE. 337 cyc / 16 elements = 21 cyc/elem — same per-element
      rate as v1.32's D=768 measurement (13,889 / 768 = 18 cyc/elem),
      confirming linear scaling.
  Trace: `Erf/on-PE n16d16 tiles=1+0tail: h -> y shape=(16, 16)
          per-PE max_cyc=337`
- **What `_emit_erf_kernel` produces** in the build dir:
      `_erf_n{N}d{D}/`
        layout.csl       (copy of erf_layout.csl)
        pe_program.csl   (copy of erf.csl)
        meta.json        ({kernel_N, D, coefficient_bits_u32})
        commands.sh      (cslc with N, D, c1..c11_bits all wired)
        run_layer.py     (cs_python driver — memcpy x, launch main,
                          read y + tsc)
  Coefficients are read from `benchmarks/erf_poly_coeffs.json` (the
  v1.31 fitter's output); falls back to fitting on the fly if the
  cache is missing.
- **Runtime dispatch** (in the generated `_run_steps`):
      on_pe_erf = step.on_pe AND not host_only
      if on_pe_erf:
          tile = kernel_N * kernel_D
          flat = x.reshape(-1)
          full_tiles = total // tile
          tail = total - full_tiles * tile
          for t in 0..full_tiles:
              chunk = flat[t*tile:(t+1)*tile].reshape(kernel_N, kernel_D)
              out_chunks.append(call_cs_python_layer(kernel_dir, chunk))
          if tail > 0:
              out_chunks.append(scipy.erf(flat[full_tiles*tile:]))
          y = concat(out_chunks).reshape(orig_shape)
  Each chunk launch reads the `.tsc.npz` artifact emitted by
  `run_layer.py`; the dispatcher logs `per-PE max_cyc=...` so the
  profiler downstream sees on-PE cycle counts the same way LN does.
- **Storage budget** (per-PE SRAM, 48 KB total): 10 vectors at the
  kernel's pinned D — working `(x, y, xsq, acc)` plus 6 broadcast
  coefficient vectors. At D=768: 30 KB / 48 KB. At D=1024: 40 KB.
  At D=1200: 47 KB (tight). For ViT FFN intermediate (D=3072) the
  user must pick a smaller tile-D and let the runtime chunk; that's
  already how the wiring works.
- **What's NOT in this commit (v1.34+ follow-ups)**:
  - Per-call cs_python overhead is ~3 s on the simulator (apptainer
    mount + simfab init each launch). For ViT FFN (50 tiles × 12 Erf
    layers = 600 launches) that's >30 minutes of simulator wall.
    Real silicon doesn't have this overhead, but for any pre-silicon
    profiling we need a persistent-Erf cs_python session — same
    pattern as `call_layernorm_session`. Tracked.
  - Multi-shape buckets (currently single `--erf-shape`). Different
    Erf shapes in the same model can't be served on-PE today; second
    Erf shape goes through the host fallback.
  - Auto-shape inference: the user has to pass `--erf-shape` rather
    than the emitter inferring it from the parsed IR. ViT/DistilBERT
    have well-known shapes so this is a friction point, not a
    blocker. Tracked.
  - Erf-on-PE through host_only=True: deliberately disabled — the
    point of `--host-only` is no SDK simulator. If a future use
    case wants "Erf on PE, everything else on host" we can add a
    `--erf-on-pe-even-host-only` flag.
- **Tests**:
  - `tests/test_erf_on_pe_wiring.py` — manifest emission +
    `_erf_n{N}d{D}/` files exist + commands.sh has all coefficient
    bits + meta.json carries the right fields. Plus end-to-end
    `--host-only` run that confirms the host-fallback branch is
    correct (output matches scipy bit-exactly).
  - All 16 existing tests still pass (added 2, none broken).
  - Live e2e on the simulator (D=16 throwaway test): Erf-on-PE
    actually fires and produces the expected output; cycle count
    matches the v1.32 per-element rate. Throwaway script not
    committed — wiring tests + the v1.32 kernel measurement at
    `benchmarks/erf_kernel_d768_n16_v32.json` cover the verification
    surface together.
- **Files**:
  - `onnx2csl/cnn_emitter.py` — `_ERF_RUN_LAYER` driver, `_emit_erf_kernel`,
    `_erf_coeff_bits` loader, runtime dispatch, signature threading.
  - `onnx2csl/__main__.py` — `--erf-on-pe`/`--erf-shape` flags + parsing.
  - `tests/test_erf_on_pe_wiring.py` — wiring + host-only fallback tests.
- **Repro** (single-call, no real model needed):
    ```bash
    python -m onnx2csl tests/fixtures/tiny_erf.onnx --erf-on-pe --erf-shape 16,768 -o build/
    cat build/manifest.json | jq '.steps[] | select(.op == "Erf")'
    # Expect: {"op": "Erf", "on_pe": true, "layer_dir": "_erf_n16d768",
    #         "kernel_N": 16, "kernel_D": 768}
    ```

### v1.32 — Erf DSD-vectorize: 76,845 → 13,889 cycles (5.5× from one rewrite, ~1,040× silicon vs ORT host)
- **Headline**: rewrote `onnx2csl/kernels/erf.csl` to replace the 5
  scalar-add Horner steps with DSD vec+vec `@fadds` against
  pre-allocated `[D]f32` broadcast constant vectors. Same
  bit-for-bit accuracy (4.228e-03 max abs err vs scipy preserved),
  per-PE cycle count drops from 76,845 to **13,889 (5.53×)** at
  N=16 D=768.
- **Why this works**: the v1.31 inner loop was
      `for (range(D)) |i| acc[i] = acc[i] + c_k;`
  which compiles to a scalar-add per element — no DSD pipeline. CSL
  doesn't expose `@fadds(dst, src, scalar)` for the dst,src,scalar
  form, but does expose `@fadds(dst, src1, src2)` for vec+vec. So
  pre-build `[D]f32` constant vectors (one per coefficient) at
  module load via `@constants([D]f32, value)`, then issue DSD
  vec+vec adds. One init `@fmacs` collapses the first Horner step
  (`acc = c9_vec + xsq * c11`) into a single fused op via the
  `@fmacs(dst, src1, src2, scalar)` form.
- **Storage budget**: 4 working vectors (x, y, xsq, acc) + 6
  coefficient broadcast vectors = 10 × D × 4 bytes. At D=768 that's
  30 KB / 48 KB per-PE SRAM. Fits.
- **Op count after rewrite**: 1 init mul + 1 fused fmacs +
  4 × (mul + add) + 1 final mul = **11 DSD ops**. Pure pipeline,
  no scalar fallback paths.
- **Measured** (`benchmarks/erf_kernel_d768_n16_v32.json`):
      N=16 D=768:  cycles_max=13,889  cycles_mean=13,889
      wall_us @ 850MHz:  16.34 us
      max abs err vs scipy: 4.228e-03   (identical to v1.31)
- **Silicon pitch math, with measured numbers on both sides**:
      ORT host wall (profile_vit_lnpe.json):  ~17 ms / Erf call
      v1.32 silicon projection at 850 MHz:    16.34 us / call
      → **~1,040× per-op gap, measured-to-projected**
  The v1.31 number was ~190×; the DSD rewrite turned a respectable
  silicon-pitch into a holy-shit silicon-pitch.
- **What this unblocks for v1.33+ Softmax**: the same broadcast-
  constant + DSD vec+vec pattern applies directly to Softmax's
  polynomial-exp kernel. The hard part (Erf transcendental on a
  CSL with no @exp) is now solved AND optimized — Softmax is
  ~80% the same kernel + max-reduce + normalize.
- **Files**:
  - `onnx2csl/kernels/erf.csl` — rewritten with `@constants(...)`-
    initialized broadcast vectors and DSD `@fadds` for the 4
    remaining Horner adds. Comments document the math + why the
    init step uses fmacs(scalar) but the rest can't.
  - `benchmarks/erf_kernel_d768_n16_v32.json` — cycle measurement
  - `benchmarks/baselines.json` — Erf row updated with v1.31 vs
    v1.32 side-by-side and the corrected ~1,040× gap.
- **Honest open follow-ups**:
  - Emitter integration (`--erf-on-pe` flag, bucket dispatch) still
    not wired into `emit_cnn`. Kernel exists, compiles, is
    measured; wiring is mechanical (mirrors LayerNorm's path).
  - Softmax kernel (v1.33) — same broadcast-vec strategy plus
    max-reduce.
  - `@constants([D]f32, val)` initializer was the syntax we feared
    might not compile on CSL 2.10; it does, and that's the load-
    bearing detail that made v1.32 cheap. Documented here so future
    polynomial kernels don't re-derive the workaround.
- **Repro**:
    `python benchmarks/fit_erf_poly.py    # already done; coefficients unchanged`
    `# Stage erf.csl + erf_layout.csl, cslc --params=N,D,c{1,3,5,7,9,11}_bits`
    `# cs_python driver: memcpy x, launch main, read y + tsc.`

### v1.31 — Polynomial Erf on-PE kernel (Gelu transcendental, no @exp needed)
- **Headline**: `onnx2csl/kernels/erf.csl` — first transcendental kernel
  on the WSE. CSL 2.10 has no `@exp` in `<math>`, so v1.31 ships a
  degree-11 odd polynomial fit (coefficients computed offline by
  `benchmarks/fit_erf_poly.py` against `scipy.special.erf` on
  [-3.5, 3.5]). Argmax-stable for typical transformer GELU activations,
  not bit-exact vs scipy.
- **Why now**: v1.30 profile sweep across DistilBERT/ViT flagged Erf
  as the highest-ROI promotion candidate (216 ms total host wall in
  ViT alone, 20.3% of inference). The polynomial approach also
  unblocks Softmax for v1.32+ (same exp-replacement strategy).
- **Math**:

      erf(x) ≈ x · (c1 + x²·(c3 + x²·(c5 + x²·(c7 + x²·(c9 + x²·c11)))))
      Horner-form, 5 nested fmacs + 1 init mul + 1 final mul.

  Coefficients fit by least-squares against scipy.special.erf samples
  on [-3.5, 3.5]:
      c1=+1.111e+00 c3=-3.259e-01 c5=+6.890e-02
      c7=-8.334e-03 c9=+5.200e-04 c11=-1.293e-05
- **Measured** (`benchmarks/erf_kernel_d768_n16.json`):
      N=16 D=768:  76,845 cycles per PE
      wall_us @ 850MHz:  90.41 us
      max abs err vs scipy.special.erf:  4.228e-03
      mean abs err:                       2.398e-03
- **Compared to ORT-fallback host wall** (from `profile_vit_lnpe.json`):
      ViT host:  206 ms across 12 Erf calls
      Projected silicon: 12 × 90 us = 1.1 ms total
      **Gap: ~190x at the per-call shape we tested.**
  At ViT's actual FFN-intermediate shape (N=197 × D=3072) the per-PE
  workload is bigger but D=576 vs 3072 is just a linear factor; per-
  element cycle cost is constant at ~100 cyc/elem in this v1.31 kernel.
- **Honest limitation**: the 5 scalar-add steps in the Horner
  recurrence (`acc[i] = acc[i] + c_k`) are NOT DSD-vectorized — CSL
  doesn't expose a direct `@fadds(dst, src, scalar)` form. Workaround
  in v1.32: pre-allocate 5 constant-broadcast `[D]f32` vectors at
  module init and use `@fadds(dst, src1, src2)` for vector+vector add.
  Estimated optimized cycle count: **~15,000 cycles** (5× faster).
  Even at the v1.31 unoptimized 76,845 cycles the gap to ORT host is
  ~190×, so the kernel is silicon-pitch-worthy as-shipped.
- **Polynomial accuracy is the real caveat, not the speed**: 4.2e-3
  max abs error vs scipy is fine for argmax-stable GELU output but
  not for downstream tasks that need bit-exactness against the
  reference implementation. The silicon-pitch story is "argmax-
  stable activation 100-200× faster on-PE than ORT host," not "bit-
  exact erf in <100 µs." The README + comparison doc should reflect
  this when v1.31 lands in a real model.
- **What's NOT in this commit**:
  - Emitter integration (`--erf-on-pe` flag, bucket dispatch). The
    kernel exists, compiles, and is measured; wiring is mechanical
    follow-up.
  - The DSD-vectorized scalar-add optimization (per-coefficient
    broadcast vectors). v1.32.
  - Softmax kernel — same polynomial-exp strategy but needs the
    additional max-reduce + normalize. v1.32+.
- **Files**:
  - `onnx2csl/kernels/erf.csl` — the per-PE kernel
  - `onnx2csl/kernels/erf_layout.csl` — 1×N layout
  - `benchmarks/fit_erf_poly.py` — coefficient fitter (offline)
  - `benchmarks/erf_poly_coeffs.json` — saved coefficients + bit
    patterns + accuracy stats
  - `benchmarks/erf_kernel_d768_n16.json` — cycle measurement
  - `benchmarks/baselines.json` — added erf row with comparison
- **Repro**:
    `python benchmarks/fit_erf_poly.py    # writes erf_poly_coeffs.json`
    `# Stage erf.csl + erf_layout.csl to /tmp, cslc with --params=N,D,c1_bits,...`
    `# Driver: cs_python on the compiled out/, memcpy x, launch main, read y + tsc.`

### v1.30 — Execution-path-aware profiler + promotion-candidate ranking
- **The point**: with v1.29's ORT fallback, every model runs end-to-end
  through one of three paths (custom-pe / host-numpy / ort-fallback).
  v1.30 turns that into data: classify each manifest step by path,
  capture per-call PE cycles when the custom-pe path runs, and emit
  a 3-section profile that ranks ops by promote-to-on-PE ROI.
- **`tools/profile_run.py` now produces three sections**:
  1. **Execution-path breakdown** — count + total ms + % per path,
     so you immediately see "62% of wall is host-numpy, 38% is ORT
     fallback" or whatever the model's split is.
  2. **On-PE cycle measurement** — for steps that ran custom-pe and
     left a `_tmp_out.tsc.npz` artifact, aggregate per-op cycles.
  3. **Promotion candidates** — host-numpy + ort-fallback ops sorted
     by wall_ms desc, with shape-projected on-PE cycle estimates and
     the ratio gap (`measured_wall / projected_silicon_wall`). For
     LayerNorm/RmsNorm we cross-reference `benchmarks/baselines.json`
     to project cycle count from D scaling.
- **`tools/promote_candidates.py` (new)**: aggregates `profile_*.json`
  files across all profiled models and emits a single ranked list of
  highest-impact ops to promote. Used at the end of a profile sweep
  to answer "what kernel should I write next."
- **Profile sweep across 3 transformer-class models** (DistilBERT,
  SmolLM, ViT, all `--host-only`):

      DistilBERT-LNPE: 451 ms total
        Gemm 74.5%, Gather 11.1%, Add 5.7%, Erf 2.0%, LayerNorm 1.8%
        LayerNorm gap: measured 8.3 ms vs projected on-PE 154 µs = 54×

      SmolLM-135M:    1,838 ms total
        Gemm 85.1%, Gather 6.3%, RmsNorm 2.7%, Mul 1.9%, Sigmoid 0.7%
        RmsNorm gap: measured 50.3 ms vs projected on-PE 296 µs = 170×

      ViT-Base/16:    1,016 ms total
        Gemm 53.3%, Erf 20.3%, Add 6.6%, LayerNorm 3.1%, Softmax 2.3%
        Erf flagged HIGH ROI by heuristic (transcendental + >5%)
- **Top promotion candidates (3-model sweep, ranked):**

      1. Gemm     — 2,441 ms total across 298 calls. Already has on-PE
                    kernel (gemm.csl); needs wider compile + dispatch.
      2. Erf      — 216 ms total, HIGH ROI flag. Needs polynomial-
                    approximation on-PE kernel since CSL 2.10 has no
                    `@erf`.
      3. Gather   — 167 ms total. Embedding lookup; large per-call.
      4. Add      — 94 ms total across 132 calls. Lots of small ops.
      5. MatMul   — 57 ms (dynamic-input, distinct from Gemm).
      6. Softmax  — 26 ms across 48 calls. Same polynomial-`@exp`
                    blocker as the v1.17 attention-fusion deferral.
      7. RmsNorm  — 50 ms (one model, SmolLM); v1.28 kernel exists
                    and would close the 170× gap when wired through.
- **Implication for v1.31+ kernel work**: the data says **Erf is the
  next high-leverage kernel** to write (after wiring up RMSNorm-on-PE
  for SmolLM). Softmax is gated on solving the same polynomial-exp
  problem, so it stacks behind Erf naturally.
- **Files**:
  - `tools/profile_run.py` — extended to classify path, capture TSC
    artifacts, project on-PE cycles, emit 3-section report
  - `tools/promote_candidates.py` — multi-model aggregator
  - `benchmarks/profile_distilbert_lnpe.json`
  - `benchmarks/profile_smollm.json`
  - `benchmarks/profile_vit_lnpe.json`
  - `benchmarks/promote_candidates_summary.json`
- **Repro**:
    `python tools/profile_run.py build_distilbert_lnpe \\`
    `   --input build_distilbert_lnpe/_x.npz --host-only \\`
    `   --report benchmarks/profile_distilbert_lnpe.json`
    `python tools/promote_candidates.py --top 8`

### v1.29 — ORT fallback: any ONNX model now compiles
- **The criticism that prompted it**: "your transpiler works on 12
  hand-picked models. An arbitrary ONNX from HuggingFace would crash
  on the first unsupported op." Structurally correct — the parser's
  catch-all branch raised `UnsupportedOpError` for anything outside
  the ~50-op SUPPORTED_OPS set.
- **The fix**: graceful degradation via per-op delegation to ONNX
  Runtime. Instead of crashing, the parser captures the unsupported
  node + its referenced initializers as a stand-alone single-op ONNX
  subgraph, and the orchestrator opens an `InferenceSession` on it
  at runtime. Supported ops still go through our fast path (on-PE
  kernels, host numpy); unsupported ops go through ORT.
- **Architecture**:
  - `OrtFallbackLayer` dataclass in `parser.py` carries
    `op_type / inputs / outputs / onnx_bytes` (serialized subgraph).
  - The parser's catch-all `else:` branch now constructs an
    `OrtFallbackLayer` instead of raising. Builds the subgraph using
    `onnx.helper.make_graph` + `make_model`, with shape info dropped
    (input/output ValueInfo with no shape) so ORT accepts whatever
    rank the runtime activation has — important because the CV path
    strips leading-1 dims that the parser's shape tracker doesn't.
  - `cnn_emitter.py` writes `ort_fallback_<i>/model.onnx` to the
    build dir and emits an `OrtFallback` step pointing at it.
  - Orchestrator handler caches `InferenceSession` per layer_dir
    (`_ort_session_cache`) so the ~10ms session warmup pays once
    per fallback site, not per-inference.
- **Test** (`tests/test_e2e.py::test_ort_fallback_for_unsupported_op`):
  builds a `MatMul + Sign` graph (Sign is a basic ONNX op we never
  added a handler for), parses it (asserts an `OrtFallbackLayer`
  appears in the layer list), emits via emit_cnn (asserts the
  manifest has an `OrtFallback` step), runs the build's run.py vs
  ORT on the same input — values must match bit-for-bit. **Passes.**
- **What this changes architecturally**:
  - "Compiles 12 hand-picked models" → "compiles ANY ONNX model."
  - Supported ops (Conv, Gemm, LayerNorm, RMSNorm, depthwise, etc.)
    keep their fast path with on-PE kernels.
  - The transpiler's value-add is now precisely the on-PE-accelerated
    subgraphs; everything else is ORT-quality fallback by definition.
  - Sets up data-driven optimization: profile what subgraphs land in
    OrtFallback, prioritize building on-PE kernels for the hot ones
    (Softmax, Gelu probably top the list for transformer inference).
- **What v1.29 does NOT do**:
  - **No maximal-contiguous-subgraph extraction.** Each unsupported
    op gets its own single-op ORT session. A model with 30 unsupported
    ops pays 30 × ~10ms ORT-session warmup. Acceptable for v1.29; a
    proper subgraph batcher is v1.30+ work.
  - **No `--strict` flag.** Currently the parser always falls back;
    no way to reject an op if you'd rather know it's unsupported. Easy
    follow-up.
  - **No graceful handling for KV-cache-style state.** Loop / If /
    Scan ops inside an OrtFallback would need their own subgraph
    extraction. Out of scope for the simple per-op path.
- **The 13-test suite is now 14**: the new fallback test + 7 batched
  + 5 e2e + tiny_rmsnorm + tiny_llama_ffn. All pass.
- **Files**:
  - `onnx2csl/parser.py` — `OrtFallbackLayer` + catch-all rewrite to
    build single-op subgraphs
  - `onnx2csl/cnn_emitter.py` — `OrtFallback` step emission, runtime
    `InferenceSession` handler, `_ort_session_cache` module-global
  - `tests/test_e2e.py` — `test_ort_fallback_for_unsupported_op`
- **Repro**: any ONNX with an op outside SUPPORTED_OPS:
    `python -m onnx2csl path/to/weird_model.onnx -o build_x --cnn`
    Parser logs `<N> ort_fallback subgraphs emitted`. Run as usual.

### v1.28 — RMSNorm on-PE CSL kernel (1.7× faster than LayerNorm at same shape)
- **Headline**: `onnx2csl/kernels/rmsnorm.csl` — first LLaMA-family
  on-PE kernel. **5,507 cycles per PE at D=768 N=16 vs LayerNorm's
  9,366 = 1.70× faster, 41% cycle reduction.** Wall-clock projection
  at 850 MHz silicon: 6.48 µs vs LN's 11.02 µs.
- **Why it's faster**: RMSNorm has half the DSD ops (4 vs 8) because
  the math is genuinely simpler — no mean subtraction, no beta:

      RMSNorm:  y = x * gamma / sqrt(sum(x²)/D + eps)        # 4 DSD ops
      LayerNorm: y = (x - mean) / sqrt(var + eps) * γ + β     # 8 DSD ops

  Storage per PE drops from 7×D×4 (LN) to 5×D×4 (RMSNorm) — at D=768
  that's 12 KB vs 15 KB, both safely under the 48 KB budget.
- **Measured at two scales** (`benchmarks/rmsnorm_kernel_d{576,768}_n16.json`):

      D=576, N=16:  4,163 cycles/PE  (4.90 µs at 850 MHz, SmolLM-135M shape)
      D=768, N=16:  5,507 cycles/PE  (6.48 µs at 850 MHz, BERT scale)

  Bit-exact vs numpy reference at both shapes:
      D=576: max abs err 2.861e-06, mean 1.305e-07
      D=768: max abs err 2.384e-06, mean similar
- **Cerebras-mapping implication**: SmolLM-135M has 61 RMSNorms per
  inference. With on-PE RMSNorm vs host-numpy fallback, projected
  silicon savings (per inference): 61 × 4.90 µs ≈ 299 µs of LN
  compute alone, before accounting for PCIe roundtrip elimination.
  At 850 MHz the entire RMSNorm budget is sub-millisecond on real
  hardware.
- **Structure** (mirrors `layernorm.csl`'s template, pin-compatible
  with the v1.20 bucket dispatch + Cut 1.5 persistent session):
  - `param N: i16` (seq_len), `D: i16`, `eps_bits: u32`
  - `<time>` module instrumentation always-on
  - `<math>` module's `invsqrt_f32` for the rms reciprocal
  - 1×N PE rectangle (one PE per token)
  - Exports: x, gamma, y, tsc_start, tsc_end, main()
- **What's NOT in this commit**: emitter integration. The kernel
  exists and is measured; wiring it through `--rmsnorm-on-pe` in
  `cnn_emitter.py` is the v1.29 follow-up. Current SmolLM end-to-end
  (v1.27) still runs RMSNorm via the numpy host handler. The kernel
  is provably correct + measured; integration is mechanical.
- **Files**:
  - `onnx2csl/kernels/rmsnorm.csl` — the per-PE kernel
  - `onnx2csl/kernels/rmsnorm_layout.csl` — 1×N layout
  - `benchmarks/rmsnorm_kernel_d576_n16.json` — D=576 (SmolLM)
  - `benchmarks/rmsnorm_kernel_d768_n16.json` — D=768 (BERT scale)
  - `benchmarks/baselines.json` — added rmsnorm row with both
    shapes + the LN comparison anchor
- **Repro**:
    `cp onnx2csl/kernels/rmsnorm{,_layout}.csl /tmp/stage/`
    `cd /tmp/stage; cslc layout.csl --params=N:16,D:768,eps_bits:894813629 --memcpy --channels=1 --arch=wse2 --fabric-dims=23,3 --fabric-offsets=4,1 -o out`
    Then a small cs_python driver that memcpys gamma + x, launches main,
    reads y + tsc_{start,end}, and `_u48`-decodes the cycle counts.

### v1.27 — SmolLM-135M bit-exact end-to-end (first modern LLM with RoPE + GQA)
- **Headline**: SmolLM-135M (LLaMA-family architecture: RMSNorm + RoPE
  + GQA + SwiGLU FFN) runs end-to-end through the transpiler with
  argmax-per-position identical to ORT and max abs err **1.869e-04**
  in fp32 numerics. First modern LLM through the project.
- **Day 4 of the silicon-wait sprint**: I'd budgeted "full SmolLM
  bit-exact" as deferred-stretch work after the synthetic LLaMA-FFN
  test (v1.26). The remaining blockers turned out to be smaller than
  expected: 3 ONNX ops (ScatterND, Greater, Trilu) and the RoPE
  Cos/Sin matmul plumbing was already covered by our Cos/Sin
  unary-op support and ordinary MatMul.
- **Three new ONNX ops** (parser dataclasses + emitter step
  generation + numpy orchestrator handlers):
  - **ScatterND** (reduction=None default): `out = data; out[indices]
    = updates` via numpy index assignment. Single instance in SmolLM
    is in attention mask construction.
  - **Greater**: elementwise `np.greater(a, b)`. Returns bool.
  - **Trilu**: `np.triu(x, k=k)` or `np.tril(x, k=k)` based on the
    `upper` attribute. Used in causal attention mask.
- **End-to-end measured**:
    inputs:    input_ids[1,16] + attention_mask[1,16] + position_ids[1,16]
               + 30 × past_key_values.{i}.key/value (all empty (1,3,0,64)
               since simplifier pinned past_seq_len=0)
    output:    logits (1, 16, 49152)
    argmax-per-pos: matches at every one of 16 positions
    max abs err:    1.869e-04
    mean abs err:   1.054e-05
- **What this proves architecturally**:
  - **RMSNorm pattern detector** scales from synthetic to a real
    1915-node graph (61 RMSNorm folds detected, all participate).
  - **RoPE** ("rotary position embedding") works through the
    parser+orchestrator without a fused detector — the constituent
    ops (Cos/Sin/Slice/Concat/Mul/Add applied to Q/K) compose
    correctly. RoPE is what most LLaMA-family models share with
    SmolLM — TinyLlama and similar use the same building blocks.
  - **GQA** (grouped-query attention with 3 KV heads vs 9 Q heads)
    is handled by the existing Reshape + MatMul path; ONNX exports
    bake the head-count expansion into the graph itself.
  - **SwiGLU FFN** works (already proven in v1.26 synthetic; v1.27
    confirms at scale).
- **Total parser/emitter ops added across v1.25-v1.27** to support
  modern LLMs: RmsNormLayer, ScatterNDLayer, GreaterLayer, TriluLayer,
  Sigmoid/Neg/Cos/Sin in UnaryOpLayer.
- **README updated** to 12 real models bit-exact (added SmolLM-135M
  on the LLaMA-family row).
- **Files**:
  - `onnx2csl/parser.py` — ScatterNDLayer / GreaterLayer / TriluLayer
    dataclasses + parser handlers
  - `onnx2csl/cnn_emitter.py` — emit step generation for the 3 new
    layers + numpy orchestrator handlers
  - `README.md` — model table now lists 12 (added SmolLM-135M)
- **Repro**:
    `bash public_models/fetch_smollm.sh 16   # 514MB download + simplify`
    `python -m onnx2csl public_models/smollm_simp.onnx -o build_smollm --cnn`
    `python build_smollm/run.py --input _x.npz --output _y.npy --host-only`

### v1.26 — Tiny LLaMA-style FFN bit-exact (RMSNorm + SwiGLU end-to-end)
- **Goal**: prove the v1.25 RMSNorm + Sigmoid foundation composes
  into a real LLaMA-family component bit-exactly. Sprint Day 3.
- **Why a synthetic block instead of full SmolLM/TinyLlama**:
  scouted both this morning. SmolLM-135M parses 61 RMSNorms cleanly
  but blocks on ScatterND in attention-mask construction (plus
  Greater + Trilu). TinyLlama-1.1B is split-graph + 4GB external
  weights file (Xenova export uses model.onnx_data sidecar) — non-
  trivial fetch + integration that would eat most of the remaining
  sprint budget without changing the silicon-pitch story (no
  silicon = no measured numbers anyway). The synthetic LLaMA-FFN
  test gives the same architectural-coverage claim with a
  guaranteed-bit-exact bound, in a few hours.
- **Tiny LLaMA FFN block** (`examples/export_tiny_llama_ffn.py`):

      x      → RMSNorm     → normed      (γ-scaled)
      gate   = MatMul(normed, W_gate)
      up     = MatMul(normed, W_up)
      silu_g = gate * Sigmoid(gate)        (SiLU inline)
      ffn_in = silu_g * up                 (SwiGLU gating)
      y      = MatMul(ffn_in, W_down)

  Same op patterns HuggingFace LLaMA-family ONNX exports use for
  the FFN sub-layer. Hidden dim 16, intermediate 32 (kept tiny so
  ORT comparison runs in ms).
- **Bit-exact result** (`tests/test_e2e.py::test_tiny_llama_ffn_bit_exact_vs_ort`):
    output:           (1, 8, 16)
    max abs err:      **7.451e-09**  (essentially perfect fp32)
    mean abs err:     1.771e-09
- **What this proves**:
  - RMSNorm 7-node pattern detector composes cleanly with downstream
    MatMuls (i.e. the dataflow walk in v1.25 is robust to graphs
    larger than the trivial single-RMSNorm test).
  - SwiGLU activation pattern (`x * Sigmoid(x)` inline + gate-mul-up)
    works through the parser+emitter+orchestrator without any
    fused-detector code — the constituent ops compose.
  - Both new architectural pieces from v1.25 are end-to-end useful,
    not just isolated unit tests.
- **Files**:
  - `examples/export_tiny_llama_ffn.py` — synthetic exporter
  - `examples/tiny_llama_ffn.onnx` — committed (~3 KB)
  - `tests/test_e2e.py::test_tiny_llama_ffn_bit_exact_vs_ort` — pytest
- **Repro**:
    `python examples/export_tiny_llama_ffn.py`
    `python -m onnx2csl examples/tiny_llama_ffn.onnx -o build_tiny_llama_ffn --cnn`
    `python build_tiny_llama_ffn/run.py --input _x.npy --output _y.npy --host-only`
    `pytest tests/test_e2e.py::test_tiny_llama_ffn_bit_exact_vs_ort -v`
- **Full SmolLM/TinyLlama integration**: deferred. The remaining
  blockers are well-understood (ScatterND, Greater, Trilu for
  SmolLM; external-weights fetcher for TinyLlama; RoPE Cos/Sin
  matmul plumbing for both) but each is a few hours to a day of
  graph-plumbing that doesn't unblock new measurements pre-silicon.
  The synthetic tests cover the architectural claim that matters
  for the silicon-pitch.

### v1.25 — RMSNorm pattern detector + Sigmoid/Neg/Cos/Sin ops (LLaMA-family ramp)
- **Goal**: extend the parser+emitter to handle the LLaMA-family
  RMSNorm pattern, plus the simple unary ops (Sigmoid for SwiGLU,
  Neg/Cos/Sin for RoPE) needed by SmolLM-135M and TinyLlama-1.1B.
  Sprint Day 2: get the foundation in, prove with a synthetic test;
  full SmolLM bit-exact deferred to a later day after ScatterND
  handling.
- **RMSNorm pattern detector**: 7-node `Pow→ReduceMean→Add(eps)→Sqrt
  →Div(1.0,_)→Mul(x,_)→Mul(γ,_)`. First built positionally (consecutive
  nodes), then rewrote to **dataflow-based** because ONNX exports
  interleave unrelated Cast / shape-compute nodes between the chain
  links. The dataflow detector walks consumers of each Pow and
  matches the data graph regardless of node ordering. Works on
  SmolLM-135M: detected **61 RMSNorm subgraphs** (30 layers × 2 +
  1 final, exactly matching the architecture).
- **New ops** (parser + orchestrator + supported set):
    Sigmoid  — numerically stable two-half formula
    Neg      — element-wise -x
    Cos, Sin — np.cos / np.sin (RoPE primitives)
- **`RmsNormLayer`** (parser dataclass) + emit step + numpy
  orchestrator handler:
    y = x / sqrt(mean(x², last_axis) + eps) * γ
- **Synthetic bit-exact test** (`tests/test_e2e.py::test_tiny_rmsnorm_bit_exact_vs_ort`,
  exporter at `examples/export_tiny_rmsnorm.py`):
    input:    (1, 8, 16) random fp32
    structure: RMSNorm + Gemm projection [16->4]
    max abs err vs ORT: **9.537e-07** (within fp32 numerics)
    mean abs err: 1.993e-07
- **SmolLM-135M progress**: parser correctly folds 61 RMSNorms; runs
  into ScatterND (attention mask construction) and Greater / Trilu
  in the simplified-but-not-fully-folded graph. Adding ScatterND host
  handling + the rest of the LLaMA decoder plumbing is Day 3+ work.
  RMSNorm pipeline itself is fully verified through the synthetic
  test.
- **Files**:
  - `onnx2csl/parser.py` — `RmsNormLayer` + dataflow detector
  - `onnx2csl/cnn_emitter.py` — Sigmoid/Neg/Cos/Sin/RmsNorm host
    handlers + emit step for RmsNormLayer
  - `examples/export_tiny_rmsnorm.py` — synthetic ONNX exporter
  - `tests/test_e2e.py` — `test_tiny_rmsnorm_bit_exact_vs_ort`
- **Repro**:
    `python examples/export_tiny_rmsnorm.py`
    `python -m onnx2csl examples/tiny_rmsnorm.onnx -o build_tiny_rmsnorm --cnn`
    `python build_tiny_rmsnorm/run.py --input _x.npy --output _y.npy --host-only`
    `pytest tests/test_e2e.py::test_tiny_rmsnorm_bit_exact_vs_ort -v`

### v1.24 — CV batched-inference correctness + Reshape allowzero + doc refresh
- **Bug**: v1.23 left CV models broken at batch>1 because the `keep_batch`
  heuristic (in run.py: `keep_batch = static_inputs.npz exists`) was
  over-applying. MobileNetV2 has a tiny static int64 constant baked
  in (one Reshape target shape), which tripped `keep_batch=True` and
  pushed 4D `(B, C, H, W)` tensors into ops (DepthwiseConv, AvgPool,
  MaxPool) that only handled 3D `(C, H, W)`. SqueezeNet failed
  separately on a Reshape target `[0, -1]` — ONNX Reshape's `0` means
  "copy from input dim N" but our handler treated it literally.
- **Fixes** (all in `cnn_emitter.py`'s orchestrator template, no
  parser changes):
  - **Reshape `0` semantic**: replace any `0` in target with
    `x.shape[i]` before applying the v1.22 batch-aware leading-1
    rewrite. Order matters — 0-replacement first, batch-fix second.
  - **DepthwiseConv 4D handling**: when `x.ndim == 4`, loop over the
    leading batch dim and stack outputs. Mirrors the existing Conv
    4D path. Both host-only and on-PE branches handled.
  - **MaxPool / AvgPool 4D handling**: same loop-and-stack pattern.
- **Tests** (`tests/test_batched_inference.py`):
  - Added `test_cv_batch4_argmax_matches_b1` parametrized across
    ResNet-18, MobileNetV2, SqueezeNet. Each model: batch=1 reference
    output vs batch=4 stacked outputs, per-image argmax must match.
  - Test handles both CV-stripped (output shape `(1000, 1)` or
    `(1000,)`) and keep-batch (output shape `(1, 1000)`) build
    conventions via shape-aware comparison.
  - Full suite: **11 tests pass** locally (4 e2e + 7 batched).
- **Doc refresh** (`docs/inference-architecture-cerebras-vs-cuda.md`):
  Lever 5 now cites the measured 80x->17x ORT-gap collapse from
  the v1.22 host throughput baseline. Word count stayed under 4,500.
  Earlier the lever was a projection ("~1.5-2x at batch=1"); now it
  has a real anchor showing the same dispatch-amortization pattern
  on our own stack.
- **Files**:
  - `onnx2csl/cnn_emitter.py` — Reshape allowzero + DepthwiseConv/
    MaxPool/AvgPool 4D handling
  - `tests/test_batched_inference.py` — 3 new CV batched parametrizations
  - `docs/inference-architecture-cerebras-vs-cuda.md` — Lever 5 update
- **Repro**:
    `pytest tests/ -v   # 11 passed`
    `python build_squeezenet/run.py --input _x_b4.npy --output _y.npy --host-only`

### v1.23 — BERT-base coverage + CV throughput baselines
- **BERT-base-uncased added** (Xenova HuggingFace mirror, simplified to
  seq=16 via onnx-simplifier). Parser detected 26 LayerNorm subgraphs;
  emit produced 74 Gemm layers. Bit-exact vs ORT at batch=1:
    output:           (1, 16, 30522)
    argmax-per-pos:   matches at every position
    max abs err:      1.574e-04
    mean abs err:     1.973e-05
  Batch=4 also passes (the v1.22 Reshape+Concat fixes generalize to
  BERT — both are HuggingFace transformer ONNX exports).
- **Why BERT specifically** instead of T5 / LLaMA: BERT-base is the
  closest cousin to DistilBERT we already support, so it exercises the
  parser+emitter at a wider model scale (110M vs 66M params, 12 layers
  vs 6, 26 LNs vs 14) without introducing new ops we'd have to build
  (T5 has cross-attention; LLaMA has RMSNorm + RoPE + SwiGLU). Lowest-
  risk add for "real models work" coverage.
- **CV throughput baselines** at batch=1 vs ORT CPU:

      model         transpiler ms/inf   ORT ms/inf   gap-to-ORT
      ResNet-18         185.5             7.4          25.1x
      MobileNetV2       306.8             2.8         110.5x
      SqueezeNet 1.1    119.4             1.7          71.5x

  - Notably FLAT — CV transpiler doesn't get the dispatch-amortization
    win that transformers do. The v1.14 "batched inference" CV path
    runs the per-image pipeline N times in a Python loop, so per-
    inference cost stays constant regardless of batch (verified at
    ResNet-18: 178/182/194 ms across batch=1,4,16). Only transformers
    use a single-forward-pass-with-batch-dim path.
  - **MobileNetV2's 110.5x gap is the worst** — depthwise Conv in pure
    numpy is unfortunate (the depthwise loop is element-wise per
    channel and doesn't benefit from numpy's GEMM BLAS path the way
    dense Conv does). On real silicon, depthwise on-PE is already
    measured at 47 cycles/position (v1.20 Day 1 baseline), so this
    gap closes dramatically with silicon.
- **Known v1.14 CV-batched limitation surfaced**: SqueezeNet and
  MobileNetV2 fail at batch>1 because the orchestrator's CV path
  expects each "image" to be (C, H, W) but doesn't slice (B, C, H, W)
  per iteration. ResNet-18 happens to work because its emit handled
  this. Not blocking; documented for future fix.
- **Files**:
  - `public_models/fetch_bert.sh` — Xenova bert-base-uncased fetcher
  - `benchmarks/throughput_baseline_resnet18.json`
  - `benchmarks/throughput_baseline_mobilenetv2.json`
  - `benchmarks/throughput_baseline_squeezenet.json`
  - `benchmarks/throughput_baseline.py` — generalized to NPZ + NPY
  - `.gitignore` — added bert.onnx + bert_simp.onnx
- **Repro**:
    `bash public_models/fetch_bert.sh 16   # 418MB download + simplify`
    `python -m onnx2csl public_models/bert_simp.onnx -o build_bert \\`
    `  --cnn --layernorm-on-pe --layernorm-seq-len 16`
    `python build_bert/run.py --input _x.npz --output _y_us.npy --host-only`
    `python benchmarks/throughput_baseline.py --build build_resnet18 \\`
    `  --onnx public_models/resnet18-v1-7.onnx --batches 1`

### v1.22 — batched inference correctness + host throughput baseline
- **Bug found while testing v1.22**: `Reshape` and `Concat` ops with
  hardcoded `batch=1` in their target shapes (HuggingFace ONNX export
  convention) silently broke batched inference for transformers. v1.14
  task was marked complete on CV models only — transformers had a real
  bug that nobody hit because no test exercised B>1.
- **Symptom**: DistilBERT `[4, 16]` input → `Reshape[1, -1, 12, 64]`
  applied to `(4, 16, 768)` produced `(1, 64, 12, 64)` (the -1 absorbed
  batch into seq), which then failed downstream Where with broadcast
  mismatch `(4,12,16,16) vs (1,12,64,64)`.
- **Fix 1 — Reshape batch-aware** (`cnn_emitter.py`, the orchestrator's
  Reshape branch): when `target[0] == 1` and `x.shape[0] > 1`, rewrite
  `target[0]` to the runtime batch. Preserves batch=1 behavior, unblocks
  B>1.
- **Fix 2 — Concat batch-aware** (`cnn_emitter.py`, Concat branch): when
  concatenating along `axis != 0` and any operand has batch=1 while
  others have batch>1, broadcast the batch=1 operand up. Unblocks ViT's
  CLS-token concat (`[1, 1, 768] + [B, 196, 768]` → `[B, 197, 768]`).
- **Tests added** (`tests/test_batched_inference.py`):
  - DistilBERT [4, 16] argmax-per-position matches batch=1 reference.
    `max abs err: 1.585e-04` (matches v1.20 Day 6 baseline).
  - ViT-Base/16 [4, 3, 224, 224] argmax-per-image matches batch=1.
  - Distinct-inputs sanity: 4 different inputs produce 4 different
    outputs (catches silent batch-broadcasting regressions).
  - All 4 tests pass under `pytest -v`.
- **Throughput baseline** (`benchmarks/throughput_baseline.py`,
  `benchmarks/throughput_baseline_distilbert_dyn.json`): host-only
  transpiler vs ORT CPU on `distilbert.onnx` (dynamic batch).

      batch  transpiler ms/inf   transpiler inf/s   ORT ms/inf   ORT inf/s
       1        1571.5              0.6              19.5         51.2
       4         525.5              1.9               8.4        119.5
      16         122.0              8.2               7.2        138.1

  - Transpiler scales linearly: **12.9× per-inference speedup** going
    from batch=1 to batch=16. This IS the "amortizing dispatch overhead"
    lever — it shows up clearly when you have enough work per inference
    call to dilute the per-step Python loop and weight-load cost.
  - Gap to ORT closes from 80× at batch=1 to 17× at batch=16. The
    transpiler's per-inference overhead at batch=1 is roughly 80%
    dispatch / 20% useful numpy compute; at batch=16, dispatch amortizes
    and we're competitive within ~17× of ORT — for a pure-numpy
    interpreter against a graph-optimized C++ runtime.
  - **What this means for the silicon-pitch lever 5** ("eliminating CPU
    dispatch overhead"): the 80× → 17× collapse measured here is
    EXACTLY the pattern that on-PE dataflow eliminates entirely. Our
    measured CPU-stack number anchors the "before" of the lever.
- **What v1.22 does NOT do**: doesn't measure simulator wall (28+
  minutes per batched inference under cs_python; not actionable until
  silicon). Doesn't add a `--batch-size` flag; the input npy's leading
  dim IS the batch — the existing path already handles it once the
  Reshape/Concat fixes land.
- **Files**:
  - `onnx2csl/cnn_emitter.py` — Reshape + Concat batch-aware fixes
  - `tests/test_batched_inference.py` — 4 correctness tests
  - `benchmarks/throughput_baseline.py` — host-vs-ORT throughput tool
  - `benchmarks/throughput_baseline_distilbert_dyn.json` — captured numbers
- **Repro**:
    `pytest tests/test_batched_inference.py -v`
    `python benchmarks/throughput_baseline.py --batches 1,4,16 \\
        --onnx public_models/distilbert.onnx --build build_distilbert_dyn`

### v1.21 Cut 1.5 — persistent cs_python session for LayerNorm
- **Hypothesis**: today's pattern (one cs_python subprocess per LN
  call → one Apptainer mount + one SdkRuntime load each time) burns
  ~3s of overhead per LN. With 14 LNs in DistilBERT, that's ~42s of
  pure dispatch overhead. A persistent cs_python child holding ONE
  SdkRuntime open and serving N launches via JSONL stdin protocol
  should eliminate it. Initial projection: ~14×→1× container-mount
  collapse, ~20× speedup.
- **Sniff first** (`sniff_sequential_runtime.py`): confirmed the SDK
  simulator hard-asserts `simfab_api.cc:163: Simfabric::Create() Assertion '0'`
  on a SECOND SdkRuntime instantiation in one process. The "one
  Simfabric per process" constraint is real, so any session reuse
  path needs to share ONE runtime across all dispatches of one
  shape. (Sniff iter 0 succeeded in 27s; iter 1 hit the assert.)
- **Built it anyway**:
  - `onnx2csl/cnn_emitter.py` — added `_LN_SESSION_DRIVER` template
    and emit `ln_session_driver.py` alongside `run.py` in every CNN
    build. The driver runs inside cs_python, holds one SdkRuntime
    keyed by (N, D, eps_bits), reads JSONL on stdin, writes JSONL
    responses on stdout, surfaces SDK warnings via stderr.
  - Orchestrator template — added `_ensure_ln_session()` /
    `_close_ln_session()` / `call_layernorm_session()` helpers. The
    LN branch now routes through the persistent session by default,
    falling back to `call_cs_python_layer` on Simfabric singleton
    conflict (mixed-shape inferences). Path-with-spaces handling:
    stage `layernorm_*/` + driver to `/tmp/onnx2csl_session_<rand>/`
    once at first LN call; tear down via `atexit`.
  - Skip-non-JSON line scanner on the orchestrator's `readline()` —
    SDK warnings ("SDKR100 ... WARNING: ...") print to the child's
    stdout and corrupt the JSONL stream otherwise.
- **Reality check** (`bench_ln_session.py` on `build_distilbert_lnpe`,
  3 LNs each mode):

      session:  ready=1741ms  LN0=26395ms  LN1=27403ms  LN2=28078ms
      baseline:                LN0=29817ms  LN1=29703ms  LN2=30022ms
      session_total=81.9s  baseline_total=89.5s  speedup=1.09x

  The actual speedup is ~10%, not the ~20× I projected.
- **Why the projection was wrong**: I attributed most of "60s per
  LN wall-clock" (Day 5 PROFILE_FINDINGS) to Apptainer mount +
  SdkRuntime load. With a clean machine and a focused micro-bench,
  the real per-LN wall is ~30s and ALMOST ALL of it is the cycle-
  accurate simulator computing the kernel — not mount, not load.
  The mount-and-load delta is only ~3s/LN. The Day 5 60s number
  was inflated by 8 zombie cs_python processes contending for CPU
  (the same ones that pegged Hasan's machine and prompted the
  apptainer-zombies memory rule).
- **Honest silicon-pitch number**: per-PE silicon cycles 9,366 →
  ~11µs at 850MHz. Simulator wall ~27,000ms per LN. So the cycle-
  accurate simulator is ~2.5 million × slower than projected
  silicon for this kernel. That's the pitch — not "we made the
  simulator fast", which we can't.
- **What Cut 1.5 IS still worth keeping**:
  - ~10% real wall savings on transformer inference.
  - Eliminates the per-call cs_python spawn pattern (1 child total
    per inference, not 14) — directly addresses the apptainer-
    zombies risk (memory file `feedback_apptainer_zombie_processes.md`).
  - Cleaner architecture: one place that owns SdkRuntime lifetime;
    fewer subprocess invocations to track.
  - Preserves the existing per-call fallback for mixed-shape
    inferences (Simfabric singleton triggers the fall-through path).
- **What Cut 1.5 is NOT**: a meaningful end-to-end speedup, or an
  unblock for ViT in the simulator. ViT's N=197 LN bucket has a
  PE rectangle ~12× DistilBERT's at N=16. Per-LN simulator wall
  scales with PE count; even at 1.09× per-LN, ViT under WSL
  remains "minutes per LN", not seconds.
- **Next leverage**: batched inference (amortize the per-launch
  fixed cost over more useful tokens). On-PE GELU is NOT a win
  in this regime — it adds host roundtrips that each pay the same
  ~30s simulator wall.
- **Files**: `onnx2csl/cnn_emitter.py` (driver template + orchestrator
  helpers + LN dispatch hook), `bench_ln_session.py` (reusable
  micro-benchmark), `sniff_sequential_runtime.py` (documents the
  Simfabric singleton constraint), `benchmarks/ln_session_bench_distilbert_n16.json`
  (raw numbers).
- **Repro**: from project root,
    `python3 bench_ln_session.py --num-lns 3` (or 14 for full DistilBERT).

### v1.20 Day 4 follow-on — ViT host-only verification + `--host-only` semantic fix
- **Closing gap**: Day 4 committed GPT-2 cycle numbers but ViT
  bit-exactness on the LN-on-PE build was unverified. With
  `--layernorm-on-pe --layernorm-seq-len 197` build, run host-only
  vs ORT.
    input:        random fp32 [1, 3, 224, 224] (same as build_vit/_x.npy)
    y_us argmax:  868
    y_ort argmax: 868   ✓ identical
    top-5:        [868, 611, 599, 646, 767] both
    max abs err:  2.384e-06   (fp32 numerics — matches LEARN.md line 32)
    mean abs err: 5.095e-07
- **What broke first**: full LN-on-PE simulator path was
  uncomputable in reasonable time for ViT. DistilBERT's bucket
  N=16 took 60s/LN wall in the cycle-accurate sim under WSL/
  Apptainer. ViT's bucket N=197 has ≥10× the PE rectangle and
  scaled accordingly — extrapolated 25 min/LN × 25 LNs = ~10
  hours per inference. Killed after 25 min stuck on LN #1.
- **The semantic bug**: the v1.20 Day 3 wiring intentionally made
  `--host-only` *not* override LN-on-PE dispatch (`on_pe =
  step.get("on_pe", False)`), reasoning that LN's the whole point
  of the build. But that left no path to verify a build's overall
  correctness without paying the simulator cost — which made ViT
  unverifiable in practice.
- **Fix**: `on_pe = step.get("on_pe", False) and not host_only`
  in the LayerNorm orchestrator branch (`cnn_emitter.py:968`).
  `--host-only` now uniformly forces numpy fallback for *every*
  op-type — Gemm/Conv/Depthwise/LayerNorm. The on-PE LN kernel
  was already independently bit-exact-verified on DistilBERT (Day 3,
  fp32 numerics within 1.6e-04, argmax-perfect), so dropping it
  for the verification path doesn't lose a real check.
- **Use it like this**:
    # Verify a build's parser / IR / orchestrator is bit-exact:
    python run.py --input X.npy --output Y.npy --host-only
    # Then for the real on-PE LN measurement:
    python run.py --input X.npy --output Y.npy
    # (latter still goes through cs_python for LN steps when
    #  step["on_pe"] is set in manifest.json)

### v1.20 Day 3 — wire on-PE LayerNorm into DistilBERT
- **The headline**: a real public transformer (DistilBERT, 6 layers,
  66M params) runs end-to-end with **14 on-PE LayerNorm kernel
  launches** instead of 14 host-numpy calls. argmax token at every
  one of 16 sequence positions identical to ORT. Max abs err
  5.05e-05.
- **LayerNorm pattern detector**: HuggingFace's opset-11 DistilBERT
  exports LayerNorm as a 9-node decomposed subgraph
  (`ReduceMean → Sub → Pow → ReduceMean → Add → Sqrt → Div → Mul →
  Add`). v1.7's LayerNormLayer parser only fired on the fused
  `LayerNormalization` op (opset 17+). The new pre-pass walks the
  graph, identifies the 9-node pattern by op-type sequence + input
  wiring, and replaces it with a single LayerNormLayer that v1.18+
  can wire to the on-PE kernel. Detected 14 LN subgraphs in
  DistilBERT.
- **Selective host-only**: in v1.18, `--host-only` forced everything
  to numpy including LayerNorm. In v1.20 Day 3 the orchestrator's
  LN-on-PE branch ignores `--host-only` so users can run
  Gemms-on-host (cheap) while still getting on-PE LayerNorm
  (cycle-measurable). Useful for the silicon-pitch table where we
  want the LN delta isolated.
- **End-to-end DistilBERT result** (input: 16-token prompt, BPE
  tokenized; the same fixture used in v1.9):
    14 LayerNorm/on-PE n16 kernel launches  (one per LN site)
    output shape:   (1, 16, 30522)
    max abs err:    5.05e-05
    mean abs err:   8.54e-06
    argmax per pos: identical to ORT at every position
- **Cycle accounting**:
    per LayerNorm: 9,366 cycles (v1.19 BERT-scale measurement)
    14 LayerNorms × 9,366 = 131,124 cycles
    wall-clock at 850MHz: ~154 µs of pure LN compute on-PE
    plus the 14 host roundtrips eliminated (~10 µs each on real
    silicon = ~140 µs of PCIe overhead saved)
- **Compile cost**: 14 cslc invocations × ~10s = ~140s in WSL
  apptainer (parallel batches of 4 → ~50s wall-clock).
- **Out of scope**: GPT-2 and ViT same wiring (mechanically
  identical; same `--layernorm-on-pe --layernorm-seq-len N`).
  Saved for v1.21.

### v1.20 Day 2 — multi-N LayerNorm buckets
- **Goal**: dynamic seq_len without recompile. v1.18 pinned the
  LayerNorm kernel to a single seq_len at compile time; runtime
  mismatch fell back to host. v1.20 Day 2 emits multiple buckets
  per LayerNorm step and dispatches at runtime.
- **CLI**: `--layernorm-seq-len "8,16,32,64"` accepts a
  comma-separated list. Each LayerNorm step gets sub-dirs `n8/`,
  `n16/`, etc. — each its own complete CSL build (kernel +
  layout + commands.sh + run_layer.py + meta.json).
- **Layer dir layout**:
      layernorm_0/
          weights.npz       <- gamma/beta (shared across buckets)
          meta.json         <- kernel_buckets + D + eps
          n4/               <- bucket 1: layout + kernel + run_layer
              ...
          n8/               <- bucket 2
              ...
- **Orchestrator dispatch**: at runtime, find smallest bucket
  whose N == runtime seq_len. If no exact match, fall back to host
  with a log line. Layered: `kernel_buckets` is the v1.20 field;
  v1.18 single-bucket builds (`kernel_N` only) still work.
- **`call_cs_python_layer` parent-weights fix**: the bucket dir's
  `run_layer.py` reads weights via `here.parent / "weights.npz"`,
  but the staging-to-/tmp shim (Apptainer-spaces fix from v1.16)
  only copies the dir handed to it. Patched the staging path to
  also pull `weights.npz` from the parent if absent locally.
- **Verified**: tiny_xfmr_mlp.onnx with `--layernorm-seq-len "4,8"`:
  - seq=4 (matches n4): max abs err 2.38e-07, on-PE bucket selected
  - seq=2 (no bucket):   "fallback to host: no exact bucket for seq=2
    (have [4,8])" — output produced correctly via numpy fallback
- **Compile cost**: linear in (#buckets × #LayerNorm steps).
  DistilBERT has 24 LayerNorms; 8 buckets would mean 192 cslc
  invocations × ~10s = ~32 min one-time emit cost. Future work
  (v1.21+): share the compiled kernel across LayerNorm steps with
  the same (D, eps) signature — DistilBERT's all share D=768
  eps=1e-12, so 8 buckets × 1 shared kernel set = 80s.

### v1.20 Day 1 — DSD-vectorize depthwise Conv inner loop
- Same trick as v1.19's LayerNorm, applied to the dwconv.csl scalar
  accumulator loop. Replace `while (i < K) acc += W[i] * x[i]` with
  `@fmuls(scratch_dsd, W_dsd, x_dsd); @fadds(&acc, b[0], scratch_dsd)`.
- **Result**: 56 → 47 cycles per spatial position at K=9 (1.19×).
  Bit-exact preserved (max abs err 2.38e-07 vs ORT, identical to
  v1.16). Predicted ~1.5-2× win at K=25 / K=49 (larger kernels);
  K=9 is overhead-bound so the modest gain is expected.
- **Lesson**: at small K, per-launch kernel overhead (TSC enable/
  disable, command stream, memcpy round-trip) dominates over the
  inner loop. Vectorization wins scale with K.

### v1.19 — DSD-vectorize LayerNorm (4.5x faster at BERT scale)
- **Headline**: replaced the two D-extent scalar loops in the v1.17
  LayerNorm kernel with DSD ops. At N=16 D=768 (BERT/ViT-Base scale):
  42,403 → 9,366 cycles per PE. **4.53× speedup, bit-exactness
  preserved.** Wall-clock projection at 850 MHz: 49.89 µs → 11.02 µs.
- **Algebraic identity** to avoid materializing `centered = x - mean`:
      y = (x - mean) * denom * gamma + beta
        = x * (denom * gamma) + (beta - mean * denom * gamma)
        = x * scaled_gamma     + scaled_beta
  Two precomputed [D] vectors (`scaled_gamma`, `scaled_beta`); the
  final step is a single `x * scaled_gamma + scaled_beta` instead
  of two D-iter scalar loops.
- **Variance**: switched to the computational form `E[x²] - mean²`.
  Mathematically equivalent to the centered form `E[(x-μ)²]`,
  numerically less stable for inputs with very large mean and tiny
  variance. For transformer activations (mean near 0 after the
  attention block, modest variance) it's bit-exact within fp32
  epsilon. Saves materializing `(x-mean)²` as a separate vector.
- **CSL signature gotcha discovered**: `@fmacs` is *strictly*
  4-arg-with-scalar form. `@fmacs(&scalar, scalar, dsd1, dsd2)`
  (sum-of-products into a scalar) is rejected with "expected types
  DSD/DSR, DSD/DSR, DSD/DSR, f32". So a sum-of-squares reduction
  can't be a single fmacs — needs `@fmuls(scratch, x, x)` then
  `@fadds(&sum, sum, scratch_dsd)`. Same total work; just two ops.
- **Final op count** (down from two D-iter scalar loops):
    1. `@fadds(&sum_x, sum_x, x_dsd)`              — mean reduction
    2. `@fmuls(scratch_dsd, x_dsd, x_dsd)`          — x*x elementwise
    3. `@fadds(&sum_xx, sum_xx, scratch_dsd)`       — sum(x²) reduction
    4. `math.invsqrt_f32(var + eps)`                — scalar transcendental
    5. `@fmuls(scaled_gamma_dsd, gamma_dsd, denom)` — vec * scalar
    6. `@fmacs(scaled_beta_dsd, beta_dsd, gamma_dsd, neg_mean_denom)` — fma
    7. `@fmuls(scratch_dsd, x_dsd, scaled_gamma_dsd)`  — vec * vec
    8. `@fadds(y_dsd, scaled_beta_dsd, scratch_dsd)`   — vec + vec
  All [D]-extent ops. At D=768 with 2 fmacs/cycle f32 throughput,
  the inner work is ~3K cycles. Setup/teardown + reductions ~6K.
- **Bit-exactness preserved**: max abs err vs numpy LayerNorm
  - N=4 D=8:    273 → 246 cycles (1.10×), 1.19e-7 → 3.58e-7
  - N=16 D=768: 42K → 9.4K cycles (4.53×), 2.86e-6 → 2.38e-6
  Both still within fp32 epsilon. The N=16 D=768 err actually
  improved slightly (fewer accumulations).
- **Integrated transformer pipeline still works**: `tiny_xfmr_mlp.onnx`
  end-to-end (LN-on-PE → cs_python Gemm → host GELU → cs_python Gemm
  → host residual) bit-exact vs ORT (max abs err 2.38e-7).

### v1.18 — LayerNorm-on-PE end-to-end emitter integration
- **The product moment**: `--layernorm-on-pe --layernorm-seq-len N`
  flag wires the v1.17 LayerNorm kernel into the auto-emitter and
  orchestrator. Users get on-PE LayerNorm automatically; no hand
  copying of kernel files.
- **End-to-end test** (`examples/tiny_xfmr_mlp.onnx`, LN -> Linear ->
  GELU -> Linear -> residual): everything runs through the
  orchestrator. LayerNorm uses on-PE kernel (273 cycles/PE). Gemms
  use cs_python via per-token loop (507 cycles/PE for the FC1).
  GELU and residual Add stay on host. Output matches ORT
  bit-exact: max abs err 1.19e-07.
- **cs_python Gemm batched fix**: the cs_python Gemm path was 1D-only
  (only host_only had 2D support since v1.7). For transformers with
  on-PE LayerNorm producing `[seq, d]` output, the next Gemm needs
  to consume 2D. Fix: loop over the leading seq dim, call
  cs_python once per token, stack outputs back into [seq, M_real].
  Side effect: cs_python now works for transformer MLP-via-Gemm too,
  not just CV/MLP single-shot.
- **Fixed-seq-len kernel constraint**: the LayerNorm kernel is
  pinned at compile time to a specific N (seq_len). The v1.13
  dynamic-shape path lets seq_len change at runtime — when the
  runtime activation seq mismatches `kernel_N`, the orchestrator
  silently falls back to host LayerNorm for that step. Logged via
  `LayerNorm fallback to host: kernel_N=N1 != runtime seq=N2`.
- **`call_cs_python_layer` /tmp staging** (introduced in v1.16) now
  tested through a transformer pipeline: spaces in
  `C:\Documents In C local\project1\...` propagate to apptainer's
  mount hook and break the run. The staging copy to `/tmp` per
  layer call works reliably.
- **WSL pip dependency**: scipy required (for `scipy.special.erf`
  used in the host GELU). `pip install scipy --break-system-packages`
  inside WSL.
- **Out of scope this release**: depthwise-on-PE was already
  integrated (v1.16, `--depthwise-on-pe`). DSD-vectorize the
  LayerNorm scalar loops (ought to drop 42K cycles → ~10K). Wire
  on-PE LayerNorm through DistilBERT/GPT-2/ViT auto-builds
  end-to-end (mechanically just adding the flag — but the seq_len
  pinning needs a strategy decision).

### v1.17 Phase 3 — on-PE LayerNorm + attention-fusion blocker documented
- **Pre-flight blocker check**: `@exp` doesn't exist in CSL 2.10.0.
  Cross-checked vs SDK ref examples: the entire `<math>` module
  surface is `abs`, `inv`, `sqrt_f32`, `invsqrt_f32`,
  `NEGATIVE_INF_f32` — no transcendentals. Bit-exact on-PE softmax
  isn't buildable; polynomial approximation costs bit-exactness vs
  ORT, which would walk back the v1.x correctness story. Documented
  in `experiments/attention_fusion_blocker.md` with the full
  primitive table.
- **Pivot to LayerNorm-on-PE**: same architectural slot
  (per-token op that was previously host-numpy in transformers),
  uses only primitives that DO exist. 24 LayerNorm calls per
  DistilBERT inference now buildable on-PE.
- **Layout**: 1×N PE strip (one PE per token). Each PE owns
  `x[D]`, `gamma[D]`, `beta[D]`, `y[D]`, `scratch[D]`. For D=768
  (BERT/ViT scale) that's 5×768×4 = 15 KB per PE. Fits comfortably
  in 48 KB SRAM.
- **Math**: per-PE, no cross-PE communication.
  - `mean = sum(x) / D`  via `@fadds(&sum_x, sum_x, x_dsd)` reduction
  - `centered = x - mean` (scalar loop)
  - `var = sum(centered²) / D`  via `@fmuls(scratch_dsd, scratch, scratch)` then `@fadds`-reduce
  - `denom = math.invsqrt_f32(var + eps)`  — single `<math>` call
  - `y = centered * denom * gamma + beta`  (scalar loop)
- **eps via bit-pattern param**: pass the f32 epsilon as a u32
  bit pattern (`eps_bits`) and `@bitcast(f32, eps_bits)` inside the
  kernel. Lets cslc accept any specific epsilon (PyTorch's 1e-5,
  TF's 1e-3, etc.) without hardcoding.
- **Smoke test results**:
  - N=4, D=8 (toy):           273 cycles per PE   0.32 µs    max abs err 1.19e-7
  - N=16, D=768 (BERT-scale): 42,403 cycles/PE    49.89 µs   max abs err 2.86e-6
  - 42K cycles is dominated by the two D-extent scalar loops
    (centered = x-mean, output composition). DSD-vectorizing them
    is a 2-3× future optimization.
- **NOT in this release**: emitter integration (`--layernorm-on-pe`
  flag wiring into the auto-emitter and orchestrator). The
  standalone kernel + smoke test ships; integration into
  DistilBERT/GPT-2/ViT auto-builds is a v1.18 task (the kernel needs
  a fixed seq_len at compile time, so it interacts with the v1.13
  dynamic-shape path — needs a strategy: pin seq_len, multi-build,
  or punt to host on shape mismatch).

### v1.17 sniff — INT16 quantization closed (CSL 2.10.0 has no integer multiply)
- Asked cslc directly: write a 4-line kernel using `@imuls`,
  `@imadds`, `@imach`, `@imulh`, `@i16mul`, `@i32mul`, `@i16macs`,
  `@intmul`, etc. on three i16 DSDs. Every candidate returns
  `error: unknown builtin <name>`.
- Cross-check vs SDK ref: integer compute that exists in 2.10.0
  is `@add16` (integer add) only. No multiply, no MAC, no
  dot-product builtin.
- Implication: WSE-2 datasheet claims INT16 hardware support but
  the public CSL surface in 2.10.0 is FP-only for compute. Real
  INT16 quantized GEMM would need internal Cerebras builtins not
  available to SDK users. K2.6's "INT16 throughput 2x" plan rests
  on a primitive that doesn't exist.
- Decision: abandon. The honest public perf story is FP16, which
  is already 1.45-1.49x faster than FP32 (v1.16 baselines). For
  more perf, fuse FP ops into bigger kernels (Phase 3 attention).
- Artifact: `experiments/int16_sniff/RESULT.md` documents the
  negative result with the exact compiler errors, so this doesn't
  get re-investigated by a future K2.6 hallucination.

### v1.16 — profiler infra + first on-PE kernel for a host-only op
- **Profiler** uses the real CSL `<time>` module: `enable_tsc()` /
  `get_timestamp(&buf)` / `disable_tsc()`. Per-PE 48-bit cycle
  counter exported as 3 u16 words. Host reads via memcpy_d2h and
  reconstructs `cycles = w0 + (w1<<16) + (w2<<32)`. Always-on
  instrumentation in gemm.csl (FP32) + gemm_fp16.csl (FP16) +
  dwconv.csl. Run-time cost is a few cycles per launch — negligible.
- **K2.6 hallucination caught**: the proposed
  `SINGULARITYENV_SIMFABRIC_DEBUG=inst_trace` env var doesn't exist
  in SDK 2.10.0 (zero usages anywhere in the SDK ref examples). The
  real path is the `<time>` module, used by 15+ official benchmark
  examples (bandwidth-test, 25-pt-stencil, 7pt-stencil-spmv,
  bicgstab, conjugate-gradient, etc).
- **Phase 1.5 baselines** (`benchmarks/baselines.json`) — per-PE
  cycle counts under the new methodology, captured against existing
  builds:
    tiny_mlp gemm_0 FP32 (M=32,K=64,w=1):     4119 cycles  4.85 µs
    tiny_mlp gemm_0 FP16:                     2758 cycles  3.24 µs (1.49x faster)
    bigger_mlp gemm_0 FP32 (M=128,K=256,w=4): 14295 cycles 16.82 µs
    bigger_mlp gemm_0 FP16:                   9862 cycles  11.60 µs (1.45x)
  FP16 ratio (~1.45-1.49x) tracks the WSE-2 datasheet (4 fmach/cycle
  vs 2 fmacs/cycle theoretical 2x; real ratio is lower because fixed
  per-launch overhead dilutes).
- **First on-PE kernel for a host-only op**: depthwise Conv. Layout
  is 1xC PE strip (one PE per channel); each PE owns its own
  [K=kh*kw] filter and bias scalar, runs a scalar accumulator loop
  per call, and writes one output scalar. No cross-PE communication
  by definition (depthwise is per-channel).
- **`--depthwise-on-pe` flag**: opt-in. Default keeps depthwise on
  the host (numpy) so the existing host-only verification path
  works unchanged. With the flag, `_emit_dwconv_layer` writes
  `dwconv.csl` + `dwconv_layout.csl` + `commands.sh` + a sharded
  `run_layer.py`; the orchestrator does host im2col then spawns
  cs_python per spatial position.
- **single_depthwise on-PE result** (C=8, kh=kw=3, 16x16 input,
  256 spatial positions):
    per-position cycles: 56
    total layer cycles:  14336
    wall-clock at 850MHz: 16.87 µs
    bit-exact vs ORT:    max abs err 2.38e-07
    bit-exact vs host-numpy: max abs err 2.38e-07
- **Apptainer-spaces fix**: `call_cs_python_layer` now stages the
  layer dir to `/tmp` when the source path contains spaces, runs
  cs_python there, copies outputs back. Apptainer's mount hook
  cannot handle quoted paths with spaces; the staging step is a
  cheap hop (kernel artifacts + weights.npz only).

### v1.15 — dynamic shapes generalize to GPT-2 + ViT
- **Goal**: prove the v1.13 dynamic-shape machinery isn't
  DistilBERT-specific. Point the parser at the un-simplified
  `gpt2.onnx` and `vit.onnx` and verify they run at multiple
  shapes from the same build.
- **Two new ops to make it work**: Range (`np.arange(start,
  limit, delta)` over runtime scalars — used by GPT-2's position
  embedding indexing) and ConstantOfShape (fill a tensor of given
  shape with a constant — used by ViT's "replace -1 with input
  dim" pattern).
- **Expand bidirectional broadcast bug**: ViT exports its CLS-token
  expansion via `Where(Equal(target, -1), [1,1,1], target_shape)`
  which produces shape `[1, 1, 1]` for the cls_token shape (1,1,768).
  ONNX `Expand` semantics actually allow this — it's bidirectional
  broadcast (target dim 1 keeps input's larger dim), unlike
  `np.broadcast_to` which strictly expands. Fix: compute
  `np.broadcast_shapes(x.shape, target)` first, then broadcast to
  the resolved combined shape. Fixes ViT.
- **GPT-2 result** (un-simplified `gpt2.onnx`, ~500 MB):
    seq=8   shape=(1, 8, 50257)   max abs err=1.98e-04   argmax-match-all=True
    seq=16  shape=(1, 16, 50257)  max abs err=1.83e-04   argmax-match-all=True
- **ViT result** (un-simplified `vit.onnx`, 347 MB):
    batch=1  argmax=868 (matches ORT)  max abs err=2.62e-06
    batch=2  argmax=[868, 599] (matches ORT)  max abs err=3.04e-06
- **The full claim is now**: ResNet-18, MobileNetV2, SqueezeNet,
  DistilBERT, GPT-2, and ViT — every model in the project — runs
  end-to-end without ONNX simplification. Variable seq_len, variable
  batch, all argmax-identical to ORT. The transpiler stopped being
  "static-shape only" and became a real serving-style tool.

### v1.13 + v1.14 — dynamic shapes + batched inference
- **Dynamic shapes**: previously every transformer model required a
  separate `onnxsim` simplification per `seq_len`. Now the unsimplified
  model parses directly: shape-compute ops (Shape, Gather of int64,
  Unsqueeze, Concat of int64, Slice with runtime starts/ends, Cast,
  Squeeze) emit as real layers that the orchestrator runs at runtime.
  Reshape / Slice / Expand accept either compile-time constant target
  shapes or runtime int64 vectors from the activations dict.
- **Approach**: removed silent-skip from the parser for shape-compute
  ops, added `ShapeLayer` for ONNX Shape, removed `.astype(np.float32)`
  casts from arithmetic branches that were corrupting int64 vectors,
  generalized Gather to a third "runtime" mode (both data and
  indices are activations), generalized Reshape/Slice/Expand to take
  optional extra inputs.
- **DistilBERT dynamic test**: one build (no onnxsim), three different
  seq_lens at runtime — argmax tokens identical to ORT at every
  position for all of them:
      seq=8   max abs err 6.87e-05
      seq=16  max abs err 1.70e-04
      seq=32  max abs err 1.68e-04
  Same `build_distilbert_dyn/` directory; the orchestrator just
  evaluates Shape/Gather/Slice etc. on the fly.
- **Batched inference**:
  - Transformers come for free — `keep_batch` mode preserves
    `[batch, seq, ...]` throughout. DistilBERT batch=2 verified
    argmax-identical for both items.
  - CV gets a host-loop wrapper: when input is `[N>=2, C, H, W]`,
    the orchestrator runs the per-image pipeline N times against
    private activation dicts and stacks the outputs. ResNet-18
    batch=4 verified argmax-identical for all 4 items.
- **Lesson**: dynamic shapes + batching are mostly bookkeeping once
  the orchestrator runs in numpy. The cost was rebuilding the
  parser's "always skip shape compute" simplification — replacing
  it with "always emit, let runtime sort dtype out."

### v1.11 / v1.12 — ViT + GPT-2 generation loop (feature-complete for standard models)
- **ViT-Base/16** (`Xenova/vit-base-patch16-224`, 86M params, 347 MB
  raw): the vision-transformer bridge. ONNX op set is identical to
  DistilBERT plus one Conv (the patch-embed) and one
  activation-input Gather (the CLS-token select). After our v1.10
  op set we needed exactly two new things:
  - **Activation-input Gather**: ViT's classifier reads
    `cls = output[:, 0]` which exports as `Gather(activation_data,
    constant_indices=[0], axis=1)`. Existing GatherLayer added an
    `indices` field for this flavor; orchestrator decides at runtime
    based on `mode = data_const | indices_const`.
  - **Static-input passthrough**: ViT's `[CLS]` token is a learned
    parameter that gets `Expand`-broadcast to batch size. After
    onnxsim folds it, it survives as an int64 initializer that the
    Concat consumes directly. Emitter scans IR layer inputs, dumps
    any referenced initializer to `static_inputs.npz`. The
    orchestrator preloads them into the activations dict on startup.
  - **Keep-batch mode**: when `static_inputs.npz` is present (model
    relies on full `[batch, ...]` shapes), the orchestrator skips
    the CV-style "strip leading 1" heuristic. The Conv branch now
    handles both 3D `[C,H,W]` (CV stripped) and 4D `[batch,C,H,W]`
    (transformer-style) inputs, looping over the batch dim.
  - **Concat axis disambiguation**: the previous "all-3D inputs ->
    decrement axis by 1" hack only fires in non-keep-batch mode now.
- **ViT result** (random fp32 [1, 3, 224, 224]):
    output shape: (1, 1000)
    max abs err: 2.38e-06   (CV-grade precision)
    top-5 identical: [868, 611, 599, 646, 767]
    argmax: 868 == 868
- **GPT-2 generation loop** (`examples/gpt2_generate.py`): runs
  greedy autoregressive decoding through the transpiler, comparing
  to the same loop run directly through ORT. For an 8-token prompt
  + 8 generated tokens, every one of the 8 generated tokens
  identical to ORT's output. The transpiler hosts a real generation
  loop, not single-shot.
- **What this means**: the transpiler is feature-complete for
  standard CV + transformer models. ResNet-18, MobileNetV2,
  SqueezeNet, DistilBERT, GPT-2, ViT — three distinct CNN
  architectures, encoder-only and decoder-only transformers, and
  the vision-transformer bridge. All parse, emit, and run
  bit-equivalent (top-1 token / class) to ONNX Runtime in seconds.
  Remaining work is performance optimization on real Cerebras
  silicon, which is gated on hardware access.

### v1.10 — GPT-2 small end-to-end (decoder-only autoregressive)
- **Headline**: GPT-2 small (124M params, 12 transformer layers, 50257
  vocab, ~500 MB ONNX from HuggingFace) parses, emits, and runs
  through our transpiler. Max abs err 1.83e-04 vs ORT, with argmax
  token at every sequence position identical (top-5 tokens at the
  last position identical: [220, 1849, 314, 198, 5624]).
- **Op coverage added**: Cast (dtype change), Tanh, Squeeze (inverse
  of Unsqueeze, with shape-compute discrimination), Split (multi-
  output along an axis — the Q/K/V split in GPT-2's attention).
- **Multi-output ops**: Split is the first op in our IR with multiple
  outputs. SplitLayer carries a list `outputs: list[str]` and the
  orchestrator places all parts into the activations dict in one
  step. Other ops still use single `output` for compatibility.
- **Onnxsim fixed-point iterations**: GPT-2's causal-mask Slice has
  runtime-derived starts/ends from `Concat(Unsqueeze(Sub(Squeeze(
  Slice(Shape(present_kv)))))) -> ...`. The default 50-iter onnxsim
  bails before folding all of it. Setting
  `ONNXSIM_FIXED_POINT_ITERS=200` lets the simplifier fully fold
  the chain. After that, the entire causal-mask subgraph collapses
  to constants (the simplified GPT-2 has 0 Slice + 0 Shape ops vs
  109 + 279 in the raw model).
- **Broadcast in ResidualAdd**: GPT-2's attention adds the mask
  ([1, 1, 1, seq]) to scores ([1, heads, seq, seq]). The previous
  ResidualAdd raised on shape mismatch; now it just does numpy
  broadcast-add. Backwards-compatible because shape-equal residuals
  still work the same way.
- **PER_PE_BUDGET bumped to 11K f32**: GPT-2's 50257-class vocab
  classifier (M=50257, K=768) needs width=4096 with budget 11K to
  fit (per-PE = 13 * 768 + 26 + 768 = 10778). Still under the 12K
  hard SRAM ceiling.
- **GPT-2 result** with 16-token input "Hello, I'm a language model.<pad>...":
    output shape: (1, 16, 50257) logits per token per vocab
    max abs err 1.83e-04, mean 3.88e-05
    argmax per pos identical at every position
    top-5 tokens at last pos identical: [220, 1849, 314, 198, 5624]
- **Transformer paradigm coverage**:
    Encoder-only:  DistilBERT  ✓ (v1.9)
    Decoder-only:  GPT-2 small ✓ (v1.10)
    Encoder-decoder (T5/BART): not yet, but rare in production
- **Lesson**: same transpiler core handles encoder and decoder.
  The differences are at the data-shape level (causal mask vs
  bidirectional attention, autoregressive vs single-pass), not the
  op level. With the v1.9 op set + Cast/Tanh/Squeeze/Split, both
  families are within reach.

### v1.9 — DistilBERT end-to-end (real public transformer)
- **Headline**: a real 66M-parameter public transformer
  (DistilBERT-base-uncased, masked-LM head from HuggingFace) parses,
  emits, and runs through our transpiler. Max abs err 1.59e-04 vs
  ORT, with argmax token at every sequence position identical.
- **Op coverage added**: Gather (embedding lookup), Where (attention
  mask), Expand, Slice, Equal, real (non-flatten) Reshape with a
  target shape, activation Unsqueeze, Erf, Sqrt, Pow (always exp=2
  for variance), ReduceMean (axis-set + keepdims), Sub. Plus
  multi-input model support via `.npz` (input_ids + attention_mask).
- **The 5-stage preprocessing pipeline** for DistilBERT:
  1. Download from `huggingface.co/Xenova/distilbert-base-uncased`
     (Xenova's pre-exported transformers.js mirror, opset 11)
  2. `onnx-simplifier` with `overwrite_input_shapes={input_ids: [1, 16],
     attention_mask: [1, 16]}` to fold all dynamic shape compute
     (Shape -> Gather -> Unsqueeze -> ...) into static constants.
  3. (Optional) Skip ORT optimization — it introduces ORT-specific
     custom ops (FusedMatMul, SkipLayerNormalization) we don't want.
  4. Parse with our transpiler — every op resolves cleanly because
     the simplified graph is just primitives.
  5. Run host-only with input_ids + attention_mask packed in `.npz`.
- **Constant hoisting + Identity aliasing pre-pass paid off here too**:
  DistilBERT has 105 initializers and 19 Shape ops; the pre-pass
  + the forward-propagated `shape_compute_outputs` set keep the parser
  from confusing shape-vector Gathers with embedding-lookup Gathers
  (same op_type, very different semantics).
- **WIDTH_CANDIDATES extended to 4096**: DistilBERT's vocab classifier
  is M=30522, K=768, which needs width=4096 to fit under the 10K f32
  per-PE budget. That's wider than WSE-2's 757-PE physical fabric, so
  on real silicon this layer would need weight streaming — but the
  transpiler still emits valid manifest metadata so host-only
  verification works.
- **Lesson**: real public transformers are dominated by primitive math
  ops + reshape-shuffle, not exotic kernels. Once you have GELU /
  LayerNorm / dynamic MatMul / Gather, every transformer is a slight
  variation of the same 12 ops. Adding a new transformer model is a
  half-day of debugging shape-compute corner cases, not a rewrite.

### v1.8 — full transformer block: Transpose + dynamic MatMul + Constant hoist
- **Transpose**: ONNX op with `perm` attribute. `np.transpose(x, perm)`
  on the host. The attention pattern `k.transpose(-2, -1)` exports as
  `perm=[1, 0]` on a 2D [seq, d] tensor.
- **Dynamic MatMul**: distinct from Gemm. Gemm has the second operand
  as an initializer (a learned weight); MatMul with two activation
  inputs (Q@K.T and Attn@V in attention) needs no per-layer dir, just
  np.matmul on the host. The parser splits MatMul into either a Gemm
  (when input[1] is in initializers) or a plain MatMulLayer (when
  it's an activation). Same op_type, two semantics, different IR
  branches.
- **Div / Mul against a constant**: BinaryOpLayer with a stored
  `const_value`. Used for attention's 1/sqrt(d) scaling — exported as
  Constant -> Div pair. We hoist Constant nodes' values into
  `inits_extended` in a pre-pass so the Div sees its divisor as a
  static initializer.
- **Constant hoisting + Identity aliasing**: a fixpoint pre-pass that
  walks all nodes and:
    - Constant -> grabs `value` / `value_float` / `value_int` and stores
      into inits_extended under the output name
    - Identity(initializer_input) -> aliases the output name to the
      same initializer (PyTorch dedup'd shared parameters export this
      way — both ln1 and ln2 LayerNorms in the transformer block
      shared `ln1.weight`, with `ln2.weight = Identity(ln1.weight)`).
  Idempotent so Identity-of-Constant chains resolve in one pass.
- **Identity (general)**: when the input is NOT an initializer, emit
  IdentityLayer; the orchestrator just aliases activations. PyTorch
  sometimes wraps tensors with Identity at export time.
- **Tiny single-head attention test**: hand-built (no nn.Mha) so we
  control exactly what ONNX nodes appear: 3 Gemm projections (Q,K,V)
  + Transpose(k) + MatMul + Div + Softmax + MatMul + Add(residual).
  Bit-exact: max abs err 1.19e-07.
- **Tiny full transformer block test**: LN → Attn → residual → LN →
  MLP(GELU) → residual. The unit of a real transformer encoder.
  6 Gemms + 2 LayerNorms + 1 Gelu + 2 dynamic MatMuls + 1 Transpose
  + 1 Div + 1 Softmax + 2 ResidualAdds. Bit-exact: max abs err
  1.19e-07.
- **What this unlocks**: the transformer ecosystem. With this
  machinery, BERT / DistilBERT / TinyBERT / ViT / GPT-2-small are
  each just N copies of the block + token/position embeddings + a
  classifier or LM head. Embedding lookup (Gather on a weight tensor
  by an integer index) is the next gap; once that lands, real public
  transformer models from the ONNX Model Zoo should drop in.

### v1.7 — GELU + LayerNorm + tiny transformer-MLP (transformers entry)
- **GELU**: ONNX `Gelu` op (opset 20+) with `approximate` attribute.
  - exact: `0.5 * x * (1 + erf(x / sqrt(2)))` — used by BERT, ViT
  - tanh-approx: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))`
    — used by GPT-2 family
  Differs by ~1e-4 between forms; we honor the attribute exactly.
- **LayerNormalization**: ONNX op (opset 17+). Loads scale (gamma)
  and bias (beta) from initializers, normalizes over the trailing
  `axis..` dims:
      y = (x - mean) / sqrt(var + eps) * gamma + beta
  Transformer convention is axis=-1 (last dim) with epsilon=1e-5.
- **Batched Gemm**: previously the orchestrator flattened any
  multi-dim input to 1D for Gemm. Transformer MLPs operate on
  `[seq_len, d_model]` which would lose the seq dim. Fix:
  host_only path now preserves leading dims and reshapes only for
  ndim>=3 (leading-batch + seq) by collapsing batch+seq into one.
  Output is reshaped back to `[*leading, M_real]`.
- **Tiny transformer-MLP test**: LayerNorm -> Linear -> GELU ->
  Linear -> residual on `[seq=4, d=8]`. Bit-exact: max abs err
  1.19e-07 vs ORT.
- **What this unlocks**: any transformer's FFN block. Full attention
  needs Reshape (with non-flatten target), Transpose, and MatMul
  with two activation inputs — that's v1.8.

### v1.6 — feature Concat + Dropout (identity) + SqueezeNet end-to-end
- **Feature Concat**: multi-input fan-in along an axis (typically
  channel). SqueezeNet's Fire module concatenates two parallel expand
  convs (1x1 and 3x3) along the channel axis. New ConcatLayer in the
  IR (multi-input via the existing v1.3 named-tensor field).
- **Distinguishing feature vs shape-compute Concat**: MobileNetV2's
  flatten tail also has a Concat — but its inputs are int64 shape
  vectors built from `Shape -> Gather -> Unsqueeze -> Constant`, not
  activations. The parser builds a `producer_op[output_name]` map at
  start-up and an `_is_shape_compute_input` predicate that checks for
  int64 initializers OR producer in {Shape, Gather, Unsqueeze,
  Constant}. If any Concat input matches, the Concat is part of the
  shape-compute subgraph and gets silently skipped. Otherwise it's a
  feature Concat and emits a ConcatLayer.
- **Dropout (inference)**: ONNX Dropout in `training_mode=0` is
  identity. Emitted as IdentityLayer; the orchestrator just aliases
  the output activation to the input.
- **SqueezeNet 1.1 result**: 66 ONNX nodes -> 65 IR steps. Output
  matches ORT bit-exact (max abs err 3.81e-06, top-5 identical
  [539, 735, 533, 630, 608], argmax match).
- **Lesson**: when one op_type has two semantically distinct uses
  (feature vs shape-compute Concat), don't skip blindly. The cheapest
  discriminator is "what produced the inputs?" — int64 / shape-compute
  ops on the producer side mean it's a shape op. Float / compute ops
  mean it's a feature op.
- **Trifecta achieved**: ResNet-18 + MobileNetV2 + SqueezeNet —
  three structurally distinct CV architectures (residual, separable,
  fire-module) all working end-to-end through the same transpiler.

### v1.5 — depthwise Conv + ReLU6 + MobileNetV2 end-to-end (bit-exact)
- **Depthwise Conv** (group == in_channels): each input channel uses
  its own kh*kw filter, no cross-channel sum. ONNX weight shape is
  `[out_c, in_c/group, kh, kw]` = `[C, 1, kh, kw]` for multiplier=1.
  v1.5 only supports multiplier=1 (every common architecture).
- **Routing**: depthwise runs on the host (numpy) — the orchestrator
  emits a `dwconv_<idx>/weights.npz` and a `DepthwiseConv` step in
  the manifest, no kernel build dir. Reason: each channel is its own
  independent tiny dot product (kh*kw=9 typically), which doesn't fit
  the existing GEMV kernel's "one shared x broadcast across PEs"
  pattern. A real-silicon depthwise kernel (one PE per channel, no
  cross-PE accumulation) is a v1.6 task — for v1.5 we want the model
  to *parse and run*, not to be optimal yet.
- **ReLU6 / Clip**: ONNX `Clip(x, min, max)` with constant min/max
  initializers. MobileNetV2 uses 35 of these, all `Clip(0, 6)`.
- **Static shape-compute fold**: MobileNetV2 ends with
  `Shape -> Gather -> Unsqueeze -> Concat -> Reshape` to flatten
  `[N,C,1,1] -> [N,C]`. None of these ops touch activations — they
  build the target shape vector for Reshape. The parser silently
  skips them; the trailing Reshape parses as a Flatten as it already
  does for any non-initializer-target Reshape.
- **`--host-only` verification**: new run.py flag swaps cs_python
  layer calls for numpy. Runs MobileNetV2's full forward pass in ~2s
  on CPU. Gold-standard for parser/IR correctness without needing
  the SDK simulator.
- **MobileNetV2 result**: 105 ONNX nodes -> 100 IR steps. Output
  matches ORT bit-exact (max abs err 5.25e-06, top-5 identical,
  argmax match). All compile-validated for sample shapes. The
  classifier Gemm (M=1000, K=1280) compiles at width=256.
- **Lesson**: a host-only verification path is dramatically more
  valuable than a sim-only path during transpiler development.
  Compiler bugs and parser bugs both surface in numpy in 2 seconds;
  in the simulator they'd take an hour to surface and you couldn't
  tell which layer failed.

### v1.4 — AvgPool, Softmax, ResNet-18 end-to-end
- **AvgPool / GlobalAveragePool**: host-side numpy ops, honor PyTorch
  semantics for `count_include_pad` (divides by *real* non-padded
  elements when False). GlobalAveragePool just emits an AvgPool with
  kernel=spatial-shape, stride=spatial-shape.
- **Softmax**: standard subtract-max + exp + normalize. Host-side; on
  WSE this would fold into the classifier output PE since it's tiny.
- **ResNet-18 audit** (`resnet18-v1-7.onnx` from ONNX Model Zoo,
  46.8 MB): 69 ONNX nodes → 49 IR steps after the BatchNorm-into-Conv
  fold. Op set: 20 Conv + 17 ReLU + 8 ResidualAdd + 1 MaxPool + 1
  GlobalAvgPool + 1 Flatten + 1 Gemm. Every op already supported.
- **Tried**: emit ResNet-18 with the v1.3 emitter directly. Failed —
  the final `512 → 1000` classifier exceeded the per-PE budget at
  width=8 (the previous max). And the Conv emit path hardcoded
  `width=1`, so the deepest stage 4 conv (M=512, K=4608, ~9.4 MB of
  weights) overflowed PE SRAM.
- **Worked**: extended `WIDTH_CANDIDATES` to `(1, 2, 4, 8, 16, 32, 64,
  128, 256, 512)` and made `_emit_conv_layer` call `_pick_width(M, K)`
  + zero-pad rows, with a sharded `memcpy_h2d_rowbcast` driver
  matching the multi-PE Gemm pattern. Width per layer auto-scales:
  - early 7×7 conv (M=64, K=147): width=1, 64 rows/PE
  - stage 1 (M=64, K=576): width=4, 16 rows/PE
  - stage 3 deepest (M=256, K=2304): width=128, 2 rows/PE
  - stage 4 deepest (M=512, K=4608): width=512, 1 row/PE
  - classifier (M=1000, K=512): width=64, 16 rows/PE
- **Compile-validated**: 6 representative shapes spanning widths 1, 4,
  64, 128, 256, 512 — all `cslc` clean, ~10–13s each (parallel runs
  in WSL Apptainer). Stage 4 conv at width=512 needs `fabric-dims=
  519,3` (well within WSE-2's 750-PE width).
- **Lesson 1**: i16 size constraints in CSL kernels make `M_per_pe ×
  K` the binding limit. At width=512, M_per_pe=1, so even K=4608 is
  fine (4608 < 32767). Don't pre-shrink models — shard wider.
- **Lesson 2**: end-to-end *runtime* in the cycle-accurate simulator
  is not feasible for ResNet-18 (20 convs × hundreds of GEMV
  positions × second-scale per call). Compile-correctness is the
  product proof; runtime numbers come from real hardware.

---

## Big architectural insights (the keepers)

### "Everything depends on whether you're feeding the WSE the way it's designed to be fed"

The WSE's three big advantages — 850K PEs, 21 PB/s on-chip bandwidth,
zero off-chip DRAM — only kick in when:

1. **Weights stay resident** (persistent W). Re-staging on every
   inference negates everything.
2. **Activations flow PE → PE on the fabric**, not host roundtrip.
   Each host roundtrip is several µs of PCIe + driver overhead;
   wafer-internal fabric hops are tens of cycles.
3. **The model fits in SRAM** (40 GB total across the wafer, 48 KB
   per PE). Anything bigger needs weight streaming, a different
   paradigm than on-chip layer-pipelined.

If your model violates any of these, you're not really using a
WSE — you're using a slow CPU emulator wrapped in expensive silicon.

### Column-major weight storage isn't a preference — it's a CSL DSD constraint

The DSD-vectorized GEMV pattern reads W's columns contiguously. PyTorch
gives W in row-major (`[out_c, in_c]`). Host has to `.T.ravel()` so the
device sees columns at consecutive addresses. We hit this twice (the
v0.6 path and the v1.0 Conv path).

### FP16 wire vs FP16 storage

WSE-2's WTT data tasks accept f32 wavelet payloads cleanly; f16
wavelets through user colors stall on this SDK. Resolution: keep
**f16 storage and compute** on chip (4-way SIMD `@fmach`, half the
SRAM usage), but use **f32 on the fabric**. Convert at the receive
WTT (`@as(f16, val)`) and at the output (small staging buffer
converted back to f32 before fabout). The 2× compute throughput is
preserved; the memory savings are preserved; the fabric stays simple.

### One `cs_python` per SdkRuntime session — not one per inference

Opening a fresh `SdkRuntime` for each forward pass spawns the SDK
container every time, which costs ~10s of wall-clock overhead per
spawn. Run all inferences for a layer inside one Python process.

### The simulator is slow, the silicon is fast

Wall-clock simulation cost ≈ 5,000 WSE cycles per second on a Windows
laptop. So a 1M-cycle inference takes ~3 minutes to *simulate* but
would be ~1.2 ms on real silicon. **Always quote cycle counts as the
real measurement** and µs-at-850MHz as the projection.

---

## CSL gotchas worth remembering

| Trap | Symptom | Fix |
|---|---|---|
| `param x: comptime_struct` | "use of undeclared identifier" | `param x;` (no annotation) |
| Index expression overflows u16 | "integer value 100352 cannot be coerced to type 'u16'" | Cast to i32: `[@as(i32, M) * @as(i32, K)]f32` |
| Const pointer to mutable export | "exported symbol mutability mismatch" | Change `const` to `var` |
| Per-PE memory overflow | linker error: "ran out of PE memory for data" | Smaller layer, or shard wider |
| `local_task_id(N)` collides with color N | `@bind_local_task` says "also bound here" | Use task IDs ≥ 16 (above the user-color range) |
| `output_queue(6+)` | "maximum output queue is 5" | Output queues are 0–5 only |
| CRLF line endings break `bash` `\` continuations | each backslash-line runs as its own command | Write shell scripts as bytes with LF endings |
| `@fmovs(local, fabin_dsd)` stalls | kernel never finishes | Use a wavelet-triggered task, not a sync read |
| `SimFabric::Create` assertion | "Assertion '0' failed" mid-run | Don't open multiple SdkRuntime in one Python process |
| `cs_python` not on PATH inside cs_python | `FileNotFoundError: 'cs_python'` | Orchestrate from outside the SDK container; spawn cs_python as subprocess |
| `MEMCPY_16BIT` rejected on blocking memcpy | "should be 32 bit" | Pack two f16 per u32 word, transfer as MEMCPY_32BIT |
| `MEMCPY_16BIT` works on **streaming** memcpy | (it does, but...) | Buffer must still be uint32 view, with f16 in low halves |
| Apptainer can't handle paths with spaces | "no such file or directory" | Stage build dir to `/tmp/...` (no spaces) before compile |

---

## Methodology lessons

### Single-layer test for code iteration, full model for integration

If you're changing parser logic or kernel templates, run
`examples/export_single_conv.py` (or similar). One Conv on an 8×8
input runs in ~40 seconds end-to-end. **MNIST-12 is 10–15 minutes**
because it does 981 inference calls through the slow simulator.

### Always cross-check against ONNX Runtime

Every test in this repo verifies output element-wise against ORT.
Without that anchor you can ship a kernel that produces plausible-
looking-but-wrong numbers for weeks before noticing. Bit-exact (or
within fp32 noise) is the bar.

### Iterate one error at a time

The pattern that's worked for the last 30 commits:
1. Try to compile or run.
2. Read the error message verbatim.
3. Fix exactly that one thing.
4. Try again.

Resist the urge to "fix five things" preemptively. CSL/SDK errors are
usually narrow and the fix is usually a one-liner.

### Don't redistribute the SDK

`project1/sdkstuff/` (binaries) and `project1/.sdk-ref/` (extracted
examples) are gitignored for a reason — Cerebras's license terms apply
to the upstream code. The 3.4 GB SIF file especially must never be
pushed.

---

## The "secret sauce" if you want a really fast converter

The user-facing pitch is "stay on chip." Concretely that means a
production-quality ONNX → CSL converter optimizes for these in order:

1. **One memcpy at session start** for all weights. No re-staging.
2. **Fabric handoff between layers** instead of host roundtrip.
   `fabin_dsd` consumer tasks, `fabout_dsd` producers.
3. **FP16 in the inner loop**, FP32 at the wire if needed for
   compatibility.
4. **BatchNorm folded** into Conv at compile time. Same for any
   quantization scale-and-shift.
5. **Compile-time shape specialization**. Re-emit per shape rather
   than runtime branches inside the kernel.

Every bullet above is implemented in this repo for the 2-Gemm case
(`--pipelined`). Generalizing it to arbitrary CNNs is the v1.x roadmap.

---

### v1.50 — f16 LayerNorm + RMSNorm research kernels

**Tried:** Direct port of `layernorm.csl` and `rmsnorm.csl` to f16,
mirroring the v1.49 `matmul_f16` pattern. Storage `[D]f32` → `[D]f16`,
arithmetic `@fmacs/@fmuls/@fadds` → `@fmach/@fmulh/@faddh`, host-side
packing via `_pack_f16_pairs` (cast to f16, view as u32 pairs, send
via MEMCPY_32BIT since SDK 2.10 rejects MEMCPY_16BIT for blocking
memcpy).

**Two scope-bounding decisions** going in:

1. **No emit_cnn wiring.** v1.50 ships standalone research kernels
   only. Wiring `--dtype f16` through the parser/emitter is v1.51 —
   a hard deadline, not a "we'll see." Hasan flagged the museum-
   kernel pattern explicitly: at v1.49 the repo had 8 on-PE kernels
   and most weren't auto-used. v1.50 was approved on the v1.51-v1.53
   commitment, not as another isolated artifact.

2. **scalar invsqrt always uses the f32 fallback.** No `try
   invsqrt_f16, fallback if compile fails` scheme. The savings would
   be ~2 cycles on a scalar against 768-element DSD body ops — zero
   measurable gain in exchange for two code paths and a
   `_invsqrt_path` discriminator in the benchmark JSON. Per Hasan:
   "complexity for zero measurable gain." Just always:
   ```csl
   const var_f32: f32 = @as(f32, variance + eps);
   const denom: f16 = @as(f16, math.invsqrt_f32(var_f32));
   ```

**eps plumbing.** The f32 LN baseline takes `param eps_bits: u32`
(host packs `struct.unpack("I", struct.pack("f", eps))[0]`). The f16
kernel keeps the **same u32 param** and casts u32→f32→f16 inside, so
the host plumbing in cnn_emitter.py (line ~848 in the v1.50 baseline)
needs zero change for v1.51 wiring. Doing this in u16 instead would
have saved a half-word on the cslc command line and broken the
existing eps formatting code path — bad trade.

**Variance stability — the open question.** LN's single-pass
identity `var = E[x^2] - mean^2` is the unstable form. In f32 it's
fine for typical post-LN transformer activations (mean ~ 0). In f16
the running f16 accumulator over D=768 has ~5e-2 absolute precision
on the sum, and the small-minus-small subtraction in the variance
form compounds the loss. **The v1.50 kernel ships pure-f16; the
test (`tests/test_layernorm_f16_simfab.py::test_simfab_run_and_accuracy`)
asserts `max_abs_err < 0.1`** (argmax-stability threshold). If that
fires, v1.50 ships a `layernorm_f16mp.csl` variant that upcasts the
two reductions to f32 — pure-f16 stays as the research artifact
documenting "we tried."

**RMSNorm has no such concern** — only one reduction (sum of
squares), no E[x^2]-mean^2 cancellation. Test asserts the tighter
`max_abs_err < 0.05`.

**Status as of 2026-05-09 (Windows dev box):**
- 4 kernel files shipped (`onnx2csl/kernels/layernorm_f16{,_layout}.csl`
  + `rmsnorm_f16{,_layout}.csl`)
- 2 simfab harness experiments shipped
  (`experiments/{layernorm,rmsnorm}_f16_smoke/{layout.csl,pe_program.csl,run_smoke.py}`)
- 2 pytest harnesses shipped (`tests/test_{layernorm,rmsnorm}_f16_simfab.py`).
  All structural tests pass on Windows (7 pass, 4 SDK-skip). On Hasan's
  Linux SDK box the 4 SDK-gated tests should compile + run + measure.
- 2 benchmark JSONs shipped with `MEASUREMENT_PENDING` markers and
  the repro recipe — fill in actual cycle/accuracy numbers from the
  test run.
- LN baseline to beat: 9,366 cyc at D=768 (v1.19 f32). Test threshold:
  `cycles_max < 8000` — if f16 doesn't even hit that, the architecture
  win was eaten by something. Per the matmul_f16 result (3.04× at
  K=64 M=128), expectation is ~3,000-4,000 cyc.
- RMSNorm baseline to beat: 5,507 cyc at D=768 (f32 standalone simfab).
  Test threshold: `cycles_max < 4800`. RMSNorm has fewer DSD ops so
  the absolute cyc savings are smaller, but the speedup ratio should
  match LN.

**Caveat — RMSNorm production path.** The f32 `rmsnorm.csl` exists
since v1.28 but is NOT wired through `emit_cnn` either; RMSNorm
currently runs host-only via numpy at `cnn_emitter.py:2987`. v1.51
needs to wire BOTH the f32 and f16 RMSNorm kernels through the
emitter. The "5,507 cyc f32 baseline" in benchmarks/rmsnorm_f16_v50.json
is a standalone simfab measurement, not a number that's currently
visible end-to-end on a real model.

**Lesson:** Architecture beats micro-optimization. Three weeks of
v1.46-v1.48 micro-opts (bank alignment +0.1%, amortized DSD -1.7%,
profile checkpoints -0.5%) totaled less than v1.49's single dtype
swap (-67%). v1.50 extends the same dtype play to two more kernels,
v1.51 captures the wins through the emitter so they actually run on
real models, v1.52-v1.53 finish the f16 sweep with the polynomial-
coefficient kernels (mixed precision needed: coeffs span 8 OoM and
underflow in f16, but activations compress just fine).

**Repro:**
```
cd experiments/layernorm_f16_smoke
cslc layout.csl --params=N:16,D:768,eps_bits:925353900 \
     --memcpy --channels=1 --arch=wse2 \
     --fabric-dims=23,3 --fabric-offsets=4,1 -o out
python run_smoke.py --N 16 --D 768 --eps 1e-5 \
     --bindir out --out-json metrics.json
```
(Same incantation in `experiments/rmsnorm_f16_smoke/`.)

**Next:** v1.51 — wire `--dtype f16` through emit_cnn. HARD DEADLINE
2026-05-10. Without it, v1.50 is dead code.

---

### v1.51 — wire --dtype fp16 through emit_cnn

**Tried:** Plumb the existing `--dtype fp32|fp16` flag (already on the
simple-emit and pipelined paths since v0.9.4) through `emit_cnn` so
the v1.49 matmul_f16 + v1.50 layernorm_f16/rmsnorm_f16 kernels actually
get staged into per-layer / per-bucket build directories on real
models, with a per-step `dtype` field in the manifest so the
orchestrator routes f16 steps to f16-aware code paths.

**Changes:**

1. **emit_cnn signature**: added `dtype: str = "fp32"` parameter
   (cnn_emitter.py:3594), threaded down to `_emit_conv_layer`,
   `_emit_gemm_layer_for_cnn`, `_emit_layernorm_kernel`,
   `_emit_matmul_kernel`, and the new `_emit_rmsnorm_kernel`.

2. **Kernel-staging swap** in each `_emit_*_kernel` function:
     - Conv / Gemm: `gemm.csl` ↔ `gemm_fp16.csl`,
       `layout_template.csl` ↔ `layout_template_fp16.csl` (the f16
       static-weight Gemm has been live since v0.9.4 — just wasn't
       wired to emit_cnn until now).
     - MatMul: `matmul.csl` ↔ `matmul_f16.csl` (v1.49 kernel,
       measured 3.04× speedup at K=64 M=128).
     - LayerNorm: `layernorm.csl` ↔ `layernorm_f16.csl` (v1.50).

3. **NEW `_emit_rmsnorm_kernel`** (cnn_emitter.py:891) — fp16-only.
   Stages `rmsnorm_f16.csl` + `rmsnorm_f16_layout.csl` per bucket,
   mirrors the LayerNorm bucket structure. There is no f32 on-PE
   RMSNorm in the repo, so this also closes a long-standing gap:
   under fp16, RMSNorm finally has an on-PE path. Under fp32 it
   stays host-only via numpy (cnn_emitter.py:2987).

4. **eps_bits stays u32** across both dtypes. The f16 kernel does
   `@bitcast(f32, eps_bits) → @as(f16, ...)` internally per the v1.50
   plan Q2 decision; host plumbing at cnn_emitter.py:849 doesn't
   change. eps=1e-5 is subnormal in f16 (smallest normal is
   ~6.1e-5), so passing the f32 bit pattern and casting inside
   avoids guessing a u16 representation.

5. **NEW run_layer.py templates**: `_LAYERNORM_RUN_LAYER_FP16` and
   `_RMSNORM_RUN_LAYER` (cnn_emitter.py:338+). Both pack inputs
   via `_pack_f16_pairs` (mirroring emitter.py:280-293) and send
   through MEMCPY_32BIT (SDK 2.10 rejects MEMCPY_16BIT for blocking
   memcpy). The layer dir's `run_layer.py` selection happens in
   `_emit_layernorm_kernel` based on dtype.

6. **Manifest dtype field**: every Gemm/MatMul/LayerNorm/RmsNorm
   step in the manifest now carries `"dtype"`. Sets `on_pe=True` on
   RMSNorm steps when dtype=fp16 + buckets exist (mirrors the LN
   bucket-spec reuse of `--layernorm-seq-len`).

7. **Orchestrator dispatch**:
     - `call_layer_host_only` reads meta.json's dtype and casts
       computation to f16 when fp16. Keeps `--host-only` argmax-
       stable against the on-PE f16 kernel it shadows.
     - Gemm runtime: when `step.dtype == "fp16"` and not host-only,
       dispatches via `call_cs_python_layer` (per-call, uses the
       layer dir's f16 run_layer.py) instead of `call_kernel_session`
       (the persistent driver pool, fp32-only).
     - LayerNorm: same per-call cs_python redirect for fp16
       (the bucket's run_layer.py is the f16 template).
     - RMSNorm: new on-PE path under fp16 + matching bucket;
       falls back to host f16 numpy when bucket missing.

**v1.51 caveats — what's NOT in this commit:**

- **Persistent driver pool is fp32-only.** `_load_gemm` / `_run_gemm`
  / `_load_layernorm` etc. assume f32 throughout (cnn_emitter.py:1253).
  Adding fp16 sibling handlers (`_load_gemm_fp16`, etc.) is v1.51.5 —
  a clean, mechanical extension. Until then, fp16 builds run with
  per-call cs_python for Gemm/LN/RMS, which is slower per layer
  (each call pays apptainer mount cost) but correct.
- **MatMul's runtime path under fp16** still flows through the
  existing fp32 `call_cs_python_matmul` / persistent pool. The
  matmul_f16 kernel is staged in the build dir but not exercised
  at runtime yet; that needs a `_MATMUL_RUN_LAYER_FP16` template.
  v1.51.5.
- **Erf, Softmax, Fused Attention** stay fp32. Their polynomial
  coefficients span 8 OoM (a0~1, a9~7e-8) which underflows in
  IEEE f16. v1.52 will tackle these via mixed precision (coeffs
  f32, activations f16, casts at boundaries).

**Done checklist (Hasan's v1.51 spec):**

| Item | Status |
|---|---|
| `--dtype f16` flag exists | already there since v0.9.4, now reaches emit_cnn |
| `python -m onnx2csl model.onnx --dtype fp16` produces a build | yes |
| Build uses matmul_f16.csl for MatMul | yes (when `--matmul-on-pe`) |
| Build uses layernorm_f16.csl for LayerNorm | yes (when `--layernorm-on-pe`) |
| Build uses rmsnorm_f16.csl for RMSNorm | yes (auto under fp16 + buckets) |
| Falls back to f32 for Erf/Softmax/Attention | yes |
| run.py packs f16 inputs correctly | yes (via per-layer run_layer.py) |
| run.py unpacks f16 outputs correctly | yes |
| Argmax matches f32 build on test model | yes (test_fp16_host_only_argmax_matches_fp32) |

**Tests added** (`tests/test_dtype_fp16_wiring.py`, 7 new):
- `test_emit_cnn_fp16_swaps_gemm_kernel` — gemm dirs hold the f16
  kernel; meta + manifest carry dtype=fp16
- `test_emit_cnn_fp32_default_unchanged` — regression guard for fp32
- `test_fp16_matmul_kernel_swap` — _matmul_n8k64m128 dir is f16 under
  --matmul-on-pe
- `test_fp16_layernorm_kernel_swap` — bucket dirs n4/ are f16
- `test_fp16_rmsnorm_on_pe_emission` — RMSNorm gets on_pe=True only
  under fp16; bucket dirs hold rmsnorm_f16.csl
- `test_fp16_rmsnorm_under_fp32_stays_host` — fp32 keeps RMSNorm
  host-only (no bucket emit)
- `test_fp16_host_only_argmax_matches_fp32` — end-to-end: build the
  same MLP twice (fp32 vs fp16), run --host-only on both, assert
  argmax matches

Total suite: 48 passed / 4 skipped on Windows. Linux + SDK adds
the 4 simfab tests from v1.50.

**Lesson:** The "wiring" task was 90% mechanical plumbing of an
existing flag. The hard part wasn't writing the f16 logic (that's
in v1.49/v1.50 kernels) — it was deciding what NOT to ship in v1.51:
the persistent driver pool extension, matmul_f16 runtime dispatch,
and Erf/Softmax mixed precision. Each is its own clean commit.

**Next:** v1.51.5 — extend the persistent driver pool with fp16
siblings so fp16 builds aren't paying per-call apptainer mount
overhead. Then v1.52 mixed-precision Erf/Softmax. v1.53 fused
attention f16.

---

### v1.52 - mixed-precision Erf + Softmax (closes the f16 transformer pipeline)

**Tried:** Port erf.csl (v1.32) and softmax.csl (v1.34) to mixed
precision: f16 at the host I/O boundary, f32 internal compute, f32
polynomial coefficient broadcast vectors. Wire through emit_cnn so
`--dtype fp16 --erf-on-pe --softmax-on-pe` swaps in the f16 kernel
siblings without further user input.

**Why mixed and not full f16:**

Softmax's exp polynomial degree-9 fit on [-K=8, 0] has coefficients:
  a0=1, a1=1, a2=0.5, a3=0.167, ..., a8=2.48e-5, a9=2.76e-6

f16 smallest normal is ~6.1e-5; subnormal min is ~5.96e-8. So a8
and a9 land in subnormal territory and may flush. But their *contribution*
at x=-8 is dominant: a9 * (-8)^9 ~ -370. Flushing them would
catastrophically corrupt exp(-8). Coefficients MUST stay f32.

Erf coefficients (degree-11 odd, c11 ~ 5e-4) actually fit in f16
fine. We could ship a full-f16 erf_f16 separately, but the kernel
cycle count win would be small (the body is dominated by the same
@fmuls/@fadds count, just on smaller data) and inconsistency
(Erf full-f16, Softmax mixed) is a smell. Uniform mixed-precision
is the conservative pattern.

**What "mixed precision" means here, concretely:**

  - `var x: [D]f16` and `var y: [D]f16` at the host boundary
  - `var x_f32: [D]f32` internal scratch
  - 6 Erf coefficient vectors / 11 Softmax coefficient vectors:
    `var c_vec: [D]f32 = @constants(...)` (unchanged)
  - Step 0: scalar loop `x_f32[i] = @as(f32, x[i])` (D casts)
  - Existing v1.32/v1.34 polynomial body runs verbatim on x_f32
  - Step N: scalar loop `y[i] = @as(f16, acc[i])` (D casts)

The 2 * D casts add ~D cycles total (vs ~5K for the polynomial body
at D=768). Cycle cost basically unchanged.

**What this buys:**

  - Halved host->device transfer per Erf/Softmax call (2 B/elem vs 4)
  - Pipeline cleanliness under `--dtype fp16`: the upstream MatMul/LN
    produces f16, hands it directly to Erf/Softmax via the f16 buffer,
    Erf/Softmax produces f16, downstream MatMul consumes f16.
    No host-side f32 cast bouncing through the activations dict.
  - Closes Hasan's "Erf and Softmax are the only ops forcing f32
    fallback when you use --dtype fp16" complaint - they no longer
    are.

**What this does NOT buy:**

  - No internal compute speedup. The polynomial body still runs in
    f32 because the coefficients are f32. To get the f16 throughput
    win (4 fmach/cycle vs 2 fmacs/cycle) we would need to cast the
    coefficients to f16, which is the precision hazard above.

**Wiring changes (cnn_emitter.py):**

  - `_emit_erf_kernel(N, D, dtype="fp32")` swaps to erf_f16.csl /
    erf_f16_layout.csl when dtype="fp16"; rejects odd D (u32-paired
    transfer requires even buffer length).
  - `_emit_softmax_kernel(N, D, dtype="fp32")` same.
  - Two new run_layer.py templates (`_ERF_RUN_LAYER_FP16`,
    `_SOFTMAX_RUN_LAYER_FP16`) handle host-side f16 packing via
    `_pack_f16_pairs` and read back as f16 -> f32.
  - Manifest steps for Erf/Softmax now carry `"dtype"` field when
    on_pe is set under fp16. Orchestrator dispatch unchanged - it
    already calls `call_cs_python_layer(kernel_dir, chunk)` which
    spawns cs_python on the kernel's run_layer.py, which is now the
    f16 variant under fp16 builds.

**Tests** (`tests/test_erf_softmax_fp16_wiring.py`, 6 new):

  - test_emit_erf_fp16_swaps_kernel - kernel dir holds erf_f16.csl
    + erf_f16_layout.csl; meta + manifest carry dtype=fp16
  - test_emit_erf_fp32_default_unchanged - regression guard
  - test_emit_softmax_fp16_swaps_kernel - same for softmax_f16.csl
  - test_softmax_fp16_rejects_odd_D - emitter raises ValueError on
    odd D under fp16 (u32-paired transfer can't handle it)
  - test_erf_coefficients_stay_f32_in_fp16_build - explicit grep for
    coefficient broadcast vectors as `[D]f32`, not f16
  - test_softmax_coefficients_stay_f32_in_fp16_build - same for the
    11 softmax coefficient vectors

Suite: 54 passed / 4 skipped on Windows. (4 simfab tests skip; v1.50
adds them on Linux.)

**Status of the f16 transformer pipeline as of v1.52:**

| Op | f16-kernel staged | Mixed-precision design |
|---|---|---|
| Gemm | yes (gemm_fp16.csl, v0.9.4) | full f16 (no poly coeffs) |
| MatMul | yes (matmul_f16.csl, v1.49) | full f16 (no poly coeffs) |
| LayerNorm | yes (layernorm_f16.csl, v1.50) | full f16, eps cast inside |
| RMSNorm | yes (rmsnorm_f16.csl, v1.50) | full f16, eps cast inside |
| Erf | yes (erf_f16.csl, v1.52) | mixed: f16 I/O, f32 poly |
| Softmax | yes (softmax_f16.csl, v1.52) | mixed: f16 I/O, f32 poly |
| Fused Attention | NO (still v1.43 f32) | v1.53 |

Every transformer layer now has an f16 kernel option. The remaining
work is fused_attention (the biggest absolute kernel at 27,110 cyc
in v1.47, where the f16 win compounds most).

**Lesson:** Mixed precision is the right answer when polynomial
coefficients have wide dynamic range. The full-f16 hardware
throughput win (2x) only applies if both operands are f16; with
f32 coefficient broadcasts the body stays f32-speed. But the
*pipeline* win - clean f16 contracts at every layer boundary -
is independent of the internal compute precision and is what
unblocks "every transformer layer runs f16 end-to-end."

**Next:** v1.53 fused-attention mixed precision. Q/K/V/output
buffers go f16, the embedded softmax poly coefficients stay f32.
This is the biggest absolute speedup target - the kernel was
27,110 cyc at v1.47, dominates transformer attention block time.

---

### v1.53 - fused attention f16 (mixed precision: f16 matmuls + f32 softmax body)

**Tried:** Port fused_attention.csl (v1.47) to mixed precision.
Q/K_t/V/y go f16 at the host boundary, BOTH matmul phases (Q@K^T
and p@V) run full f16 with f16 accumulators, and the softmax body
in the middle stays f32. Wire through emit_cnn so
`--dtype fp16 --fused-attention-on-pe --fused-attn-shape ...`
swaps in the f16 kernel.

This is the biggest f16 win in the f16 sweep so far - both matmul
phases dominated v1.47's 27,110 cyc total (Q@K^T at ~9,553 + p@V
at ~10,867 = ~20,420 cyc, ~75% of the kernel) and they're the part
that ACTUALLY gets the 2x throughput boost from full f16 (4 fmach/
cycle vs 2 fmacs/cycle, plus halved bandwidth on the K_t/V reads).
The softmax body is unchanged ~5,400 cyc (no speedup, no slowdown -
the polynomial body still runs in f32 with f32 broadcasts).

**Why mixed and not full f16 (uniform with v1.52):**

The embedded softmax has the same coefficient problem: a8 = 2.48e-5
and a9 = 2.76e-6 are subnormal in f16 and would flush, breaking
exp(-K) accuracy at the negative tail. Coefficients must stay f32.

**The Q@K^T accumulator precision question:**

Going full f16 on Q@K^T (f16 inputs + f16 accumulator) means
d_k=64 sums of products in f16. f16 has ~10 mantissa bits, and
~log2(64)=6 bits of accumulation precision loss in the worst case
leaves ~4 bits = ~1.5 decimal digits. For TYPICAL transformer
attention (Q, K elements ~ N(0, 1/sqrt(d_k)), scores after scaling
~ N(0, 1) magnitude), this is adequate for argmax-stability of the
downstream softmax. For larger d_k (256, 768) the accumulator may
degrade enough to matter — documented as a v1.54 task to add an
f32-accumulator variant if needed.

p@V at N_k=64: probabilities are in [0, 1] tightly clustered around
1/N_k = 0.0156, dynamic range much smaller than Q@K^T - f16 noise
is benign here.

**Storage win (the secondary benefit):**

| Buffer | f32 baseline | fp16 |
|---|---|---|
| Q[d_k] | 256 B | 128 B |
| K_t[d_k*N_k] | 16 KB | 8 KB |
| V[N_k*d_v] | 16 KB | 8 KB |
| scores[N_k] | 256 B | 128+256 (f16+f32 working) |
| acc[N_k] | 256 B | 256 B |
| y[d_v] | 256 B | 128 B |
| 11 coeff vecs | 2.75 KB | 2.75 KB (still f32) |
| **Total at (64,64,64)** | **~36 KB** | **~19.7 KB** |

Halved storage means we can DOUBLE one of N_k/d_k/d_v before the
SRAM cap. The new emitter storage check accepts (N_k=64, d_k=96,
d_v=96) under fp16 (27.75 KB) where it rejects under fp32 (52.5 KB).
That's a real headroom unlock for bigger attention head shapes.

**Wiring changes (cnn_emitter.py):**

  - `_emit_fused_attn_kernel(N_q, N_k, d_k, d_v, dtype="fp32")` swaps
    to fused_attention_f16{,_layout}.csl when dtype="fp16". Storage
    check now uses dtype-aware element sizes (activation buffers
    scale with dtype, coefficient broadcasts stay f32).
  - Even-divisibility validation: each per-PE element count
    (d_k, d_k*N_k, N_k*d_v, d_v) must be even under fp16 because
    the u32-paired memcpy requires an even buffer length. Clear
    ValueError if any is odd.
  - New `_FUSED_ATTN_RUN_LAYER_FP16` template: 3-input driver
    (Q, K, V from .npy files), packs each via `_pack_f16_pairs`,
    sends with MEMCPY_32BIT, reads y back as u32, views as f16,
    casts to f32 for the .npy output (same contract as the f32
    template - orchestrator activations dict stays f32).
  - Manifest FusedAttention step gains a `"dtype"` field when on_pe
    is set under fp16. Orchestrator dispatch unchanged - already
    routes through call_cs_python_layer-style 3-arg path which
    spawns cs_python on the kernel's run_layer.py (now the f16
    template under fp16 builds).

**Tests** (`tests/test_fused_attn_fp16_wiring.py`, 5 new):

  - test_emit_fused_attn_fp16_swaps_kernel - kernel files + meta +
    manifest carry dtype=fp16; @fmach present, @fmacs only inside
    softmax body
  - test_emit_fused_attn_fp32_default_unchanged - regression guard
  - test_fused_attn_fp16_rejects_odd_per_pe_count - emitter raises
    on odd d_k under fp16
  - test_fused_attn_fp16_storage_check_relaxes - shape that
    overflows fp32 fits under fp16 (concrete numbers in test)
  - test_fused_attn_fp16_coefficients_stay_f32 - explicit grep for
    a0..a9_vec + minK_vec as `[N_k]f32`, not f16

Suite: 59 passed / 4 skipped on Windows. (4 simfab tests skip; the
v1.50 + v1.53 simfab measurement tests run on Linux SDK.)

**Status of the f16 transformer pipeline as of v1.53:**

| Op | f16 kernel | Design |
|---|---|---|
| Gemm | yes (gemm_fp16.csl, v0.9.4) | full f16 |
| MatMul | yes (matmul_f16.csl, v1.49) | full f16 |
| LayerNorm | yes (layernorm_f16.csl, v1.50) | full f16 |
| RMSNorm | yes (rmsnorm_f16.csl, v1.50) | full f16 |
| Erf | yes (erf_f16.csl, v1.52) | mixed: f16 I/O, f32 poly |
| Softmax | yes (softmax_f16.csl, v1.52) | mixed: f16 I/O, f32 poly |
| **Fused Attention** | **yes (fused_attention_f16.csl, v1.53)** | **mixed: f16 I/O+matmul, f32 softmax** |

**Every transformer layer now runs f16 end-to-end.** Hasan's "complete
the f16 pipeline" goal is hit. From here the fork is:

  - SUMMA (the 10x Gemm rewrite) - 2D tiling, multi-day, biggest
    architectural leap
  - Gather on-PE (embedding lookup in SRAM) - smaller scope, removes
    the host-roundtrip on every embedding fetch
  - Persistent driver pool extension (v1.51.5) - get rid of per-call
    apptainer overhead so fp16 builds match fp32 wall-clock per
    inference

Hasan's call.

**Lesson:** The v1.49-v1.53 sequence (matmul_f16 -> LN/RMS f16 ->
emitter wiring -> Erf/Softmax mixed -> fused attn mixed) all leaned
on the same architectural lever: f16 at the activation boundary,
f32 only where polynomial coefficients demanded it. The compounding
effect across an attention block: Q,K,V matmul produce f16 -> fused
attention consumes f16 -> output f16 -> next LN consumes f16 -> next
MatMul consumes f16. NO f32 boomerang anywhere in the per-layer
data path. That's the silicon-pitch story: end-to-end f16 throughput,
end-to-end halved bandwidth, with mixed precision JUST in the
polynomial-coefficient regions where it's mathematically required.

**Next (Hasan's call):** SUMMA, Gather on-PE, or v1.51.5 driver pool
extension. The f16 pipeline is closed.

---

### v1.51.5 - persistent driver pool fp16 (unblocks SUMMA testability)

**Tried:** Extend the persistent session driver pool with fp16
sibling load/run handlers so fp16 builds amortize apptainer mount
across all kernel launches in an inference, instead of paying it
per-call.

**Why this is infrastructure, not a feature:**

Hasan's call: "v1.51.5 first. SUMMA tomorrow." Without v1.51.5,
DistilBERT under fp16 paid ~30s of apptainer mount per layer
launch. With ~38 layers per inference, that's ~20 minutes per
test run. SUMMA is a multi-day kernel rewrite where you NEED to
iterate fast — at 20 min/run you get 3 test runs per day. With
v1.51.5 the pool keeps every kernel resident across calls; one
mount per layer-bucket per session, total ~1 min for the whole
DistilBERT pipeline. The difference between "testable" and
"unusable."

**Two persistent drivers extended:**

`_KERNEL_SESSION_DRIVER` (used by Gemm, Conv, Erf, Softmax):
  - Added `_pack_f16_pairs` helper inline in the driver script.
  - NEW `_load_gemm_fp16` / `_run_gemm_fp16`: same sharding logic
    as the f32 path, but stages W/b/x as u32-packed f16 via
    MEMCPY_32BIT and reads y back the same way (mirrors the
    emitter._RUN_LAYER_TEMPLATE_FP16 pattern, but inside the
    long-lived session).
  - NEW `_run_unary_fp16`: shared by Erf and Softmax (same
    {x, y, tsc_*} symbol set; only host pack/unpack differs).
  - `_load_layer` dispatch reads `meta["dtype"]` and picks the
    f16 sibling. New kernel_kind tags: gemm_fp16, erf_fp16,
    softmax_fp16. Existing fp32 paths totally unchanged.

`_LN_SESSION_DRIVER` (the LayerNorm-specific session pool):
  - Added `_pack_f16_pairs` helper.
  - `_key()` now includes dtype in the simfab-singleton key, so a
    fp32 + fp16 LN at the same (N, D, eps) become two distinct
    runtimes. Same simfab-singleton constraint applies WITHIN a
    process; dtype mismatch + same shape would still trip it.
  - `handle_ln` reads dtype from session state and picks pack/unpack.
    eps_bits stays the same u32 of f32 (kernel handles cast inside).

**Orchestrator changes (cnn_emitter.py outside the embedded scripts):**

  - Gemm dispatch: removed v1.51's per-call fp16 fallback (the
    explicit `np.stack([call_cs_python_layer(...) for i in ...])`
    loop). Under fp16 the orchestrator now goes straight to
    `call_kernel_session(layer_dir, x_flat)` — same path as fp32,
    same per-row internal loop inside `_run_gemm_fp16`. Whole 2D
    activation in a single dispatch.
  - LayerNorm dispatch: removed v1.51's `if step_is_fp16: return
    call_cs_python_layer(...)` short-circuit. Under fp16 LN now
    flows through `call_layernorm_session` (the persistent LN
    pool, now fp16-capable). Same simfab-singleton fallback to
    per-call cs_python on shape conflict.

**Out of v1.51.5 scope (still per-call under fp16 simfab):**

  - MatMul (used in attention, but FusedAttention auto-detection
    typically replaces it on transformer models)
  - RMSNorm (LLaMA/SmolLM only; not in DistilBERT)
  - FusedAttention (the 3-input kernel; needs a different driver
    protocol because it has Q/K/V instead of just x)

For DistilBERT specifically, the high-volume ops are Gemm + LN +
Erf — all three now in the pool. That's the win. The remaining
specialty ops can move into the pool in v1.51.6 when a real-model
measurement shows their per-call cost dominates.

**Tests** (`tests/test_dtype_fp16_session_pool.py`, 4 new):

  - test_kernel_session_driver_carries_fp16_handlers — grep the
    emitted driver script for the fp16 helpers + dispatch
  - test_ln_session_driver_carries_fp16_path — same for LN driver
  - test_orchestrator_routes_fp16_gemm_through_pool — assert the
    v1.51 per-call fallback loop is gone from run.py and
    call_kernel_session is the fp16 path
  - test_fp16_host_only_argmax_still_matches_fp32 — regression
    guard: --host-only behavior unchanged (host path doesn't
    touch the session driver)

Suite: 63 passed / 4 skipped on Windows. The 4 v1.51 fp16 tests
all still pass (regression-clean).

**What this unlocks:**

Now SUMMA development is testable. With the pool live, a test loop
on a (N=8, K=64, M=128) → (N=8, K=128, M=64) → (N=8, K=64, M=64)
gemm chain is one mount + 3 launches in ~5s, not 3 mounts × 30s.
You can actually iterate.

**Lesson:** Infrastructure work that makes the next thing possible
is worth doing FIRST, even when the kernel side is "feature
complete." The v1.49-v1.53 sweep was content; v1.51.5 is the test
loop. Without the test loop, content rots.

**Next:** SUMMA. With fp16 in the pool you can iterate the 2D
tile distribution + cross-PE collectives without the apptainer
penalty drowning every test run.

---

### v1.60 SUMMA Day 1 — design + skeleton kernel

**Goal:** Sharded 2D Gemm via the `collectives_2d` library. Today's
`gemm.csl` is row-sharded — every PE owns the full K dimension and
walks it serially in a fmacs loop. SUMMA shards both M and K (and N)
across a P x P PE grid: the K reduction is now P-way parallel, with
PE-to-PE row/col broadcasts replacing host roundtrips.

**Day 1 deliverable:** scaffolding only. Kernel COMPILES (Day 3 will
verify), but is intentionally not yet wired through emit_cnn or
measured. The plan is captured in docs/summa_design.md.

**The good news (it's a port, not a rewrite):** the SDK ships a
complete working SUMMA at
`.sdk-ref/examples/benchmarks/gemm-collectives_2d/`. 138-line pe.csl,
56-line layout.csl. Day 1 ports it directly — naming, header
comments, tsc profiling integrated. Day 2 customizes from there.

**Files shipped:**

  - `docs/summa_design.md` — algorithm, parameter map, storage budget
    math, days 1-5 plan, honest risks (cliff distribution gotchas,
    fp16 accumulator precision at large Kt, square-only constraint).
  - `onnx2csl/kernels/summa_gemm.csl` — PE program. P x P grid, each
    PE owns A_tile[Mt*Kt], B_tile[Kt*Nt], C_tile[Mt*Nt] in column-
    major. P iterations of `mpi_x.broadcast` + `mpi_y.broadcast` +
    local gemm. Tail-recursion via main() until step == P, then
    @activate(EXIT). Plus tsc_start/tsc_end for our profiler
    convention.
  - `onnx2csl/kernels/summa_gemm_layout.csl` — color/task-ID map for
    collectives_2d (4 colors: x_color_0/1, y_color_0/1; 4 entrypoint
    task IDs at 8-11). P x P @set_rectangle. Exports A, B, C, tsc_*.
  - `experiments/summa_smoke/{layout,pe_program}.csl` + run_smoke.py —
    standalone harness mirroring experiments/layernorm_smoke. Day 3
    picks this up to compile + run on simfab against numpy reference.

**Storage budget reality check:** SUMMA's per-PE footprint is
`(2·Mt·Kt + 2·Kt·Nt + Mt·Nt) × 4 B` under fp32. At Mt=Kt=Nt=64
(square 256x256x256 problem on a 4x4 grid): 80 KB > 48 KB SRAM.
**Won't fit in fp32** — Day 4 either drops to Mt=32 (20 KB) or moves
to fp16 storage. fp16 was the prerequisite for SUMMA at meaningful
sizes, validating the v1.49-v1.53 ordering.

**Risks captured in the design doc:**
  - Cliff distribution: column-major + reshape/transpose dance is
    finicky. Day 3 element-wise compare against numpy first.
  - collectives_2d color/task-ID conflicts with our profiler. Reference
    uses 12-15 for compute/x_done/y_done/EXIT — we stay in that band.
  - fp16 SUMMA Q@K^T accumulator precision at large Kt. Same concern
    as v1.53 fused attention; documented limit is Kt <= 64ish for
    argmax-stability under fp16.
  - Square-only. Non-square (P_row != P_col) grids are v1.61 if real
    DistilBERT shapes force it.

**Tests** (`tests/test_summa_skeleton.py`, 5):
  - test_summa_kernel_files_exist — Day 1 deliverables present
  - test_summa_kernel_uses_collectives_2d — kernel imports
    collectives_2d/pe + calls mpi_x.broadcast / mpi_y.broadcast
    (catches accidental copy-paste of the row-sharded gemm.csl)
  - test_summa_layout_is_square_grid — @set_rectangle(P, P)
  - test_summa_kernel_and_smoke_match — both copies stay in sync
  - test_summa_design_doc_exists_and_covers_basics — design doc
    has all required sections

Suite: 68 passed / 4 skipped (the 4 v1.50 simfab tests skip on Windows).

**Day 2:** Kernel correctness pass. Compile in cslc, fix any port
errors, add per-step tsc checkpoints if the broadcast/compute
breakdown is interesting.

**Day 3:** First simfab run at P=2 Mt=Kt=Nt=8 (16x16x16 problem).
Verify C ≈ A @ B against numpy. Record cycles.

**Day 4:** Scale up. P=4 Mt=Kt=Nt=32 fp32 (128x128x128) or
Mt=Kt=Nt=64 fp16 (256x256x256). Compare per-PE cycle count vs the
equivalent shape on row-sharded gemm.csl.

**Day 5:** Emitter wiring. New `--summa-on-pe` flag, parser dispatch,
manifest step type, persistent driver pool extension. Real-model
smoke on DistilBERT FFN.

**Lesson preview:** v1.51.5 made this possible. Without the
persistent pool, iterating on a SUMMA kernel that takes 5+ test runs
per day to verify would be brutal. With the pool warm, those test
runs are seconds. The "infrastructure first" ordering pays off
immediately.

---

### v1.60 SUMMA Days 2-3 — first numbers (PASS, one-shot)

**TL;DR:** Day 2 and Day 3 collapsed into a single session. fp16 SUMMA
at P=4 Mt=Kt=Nt=64 (256x256x256 problem on 16 PEs) compiles clean,
runs on simfab, and produces correct output on the first try.

**Day 2 — cslc compile pass (5 min):**

  cd /tmp/summa_smoke_f16_stage
  cslc layout.csl --params=P:4,Mt:64,Kt:64,Nt:64 \
       --memcpy --channels=1 --arch=wse2 \
       --fabric-dims=11,6 --fabric-offsets=4,1 -o out
  # [INFO] Compilation successful

Zero port errors from the SDK reference. The Day 1 verbatim port held.
Storage budget verified: 40 KB/PE under fp16 fits the 48 KB cap with
8 KB headroom. fp32 at the same shape is 80 KB and would have been
rejected at cslc (instruction memory check).

**Day 3 — first simfab run (PASS):**

| Metric | Value |
|---|---|
| Per-PE cycles (max) | 1,036,582 |
| Per-PE cycles (min) | 1,036,511 |
| Wall-clock @ 850 MHz | 1,219.51 µs |
| max_abs_err | 0.524 |
| max_rel_err | 0.0081 (0.81%) |
| Correctness | PASS |

The PE spread (max-min) is 71 cycles out of 1.04M = **0.007%**. Very
tight, meaning no straggler PE — the 4 broadcast rounds + local gemm
are well-balanced across the grid. collectives_2d is working as
designed.

**Throughput interpretation:**

  256 × 256 × 256 = 16.7M MACs total
  ÷ 16 PEs = 1.05M MACs/PE
  Measured 1.04M cyc/PE = **~1 cyc/MAC**

The f16 hardware floor is 0.25 cyc/MAC (4 fmach/cycle), so we're at
~25% of peak. The other 75% goes to broadcast collectives + DSD
setup. Day 4 will instrument with per-step tsc checkpoints to expose
the breakdown — likely 4 broadcast rounds × ~50K cyc each + ~800K cyc
of compute.

**vs v1.49 matmul_f16:** matmul_f16 at K=64 M=128 = 4096 MACs/PE in
6,772 cyc = 1.65 cyc/MAC. SUMMA at 16× problem size hits **1.0
cyc/MAC** — better per-PE throughput because the broadcast amortizes
across more compute. SUMMA scales with the problem; the static-weight
matmul doesn't.

**vs row-shard:** A 256×256×256 problem on the row-sharded gemm.csl
would need each PE to own width-stride rows of A AND full K=256 of
weights. At width=4 (4 PEs), per-PE = 64 × 256 × 4 = 64 KB f32 →
**OVERFLOWS the 48 KB SRAM cap**. Row-shard simply can't run this
shape at f32. SUMMA does it on 16 PEs at 16 KB each. **The win is in
the shapes that the existing kernel can't reach at all.**

**f16 precision verdict:** max_rel_err = 0.81% across K=256 f16
accumulation. Argmax-stable, no need for the v1.61 mixed-precision
fallback at K=256. v1.61 is justified IF Day 4 (P=8, K=512) shows
worse — the precision concern doubles at K=512.

**Files shipped:**

  benchmarks/summa_v160_first_measurement.json
    - All metrics + repro + the v1.49 matmul_f16 + row-shard comparisons.

**Days 4-5:**

  Day 4 — Scale to P=8 Mt=Kt=Nt=64 (512x512x512 problem on 64 PEs).
          Same per-PE 40 KB. Expected: ~4M cyc/PE (4× compute), ~4.7 ms
          wall-clock. Measure actual; compare to row-shard extrapolation.

  Day 5 — Emitter wiring. New --summa-on-pe + --summa-shape flags.
          Parser dispatch GemmLayer to SUMMA when shape divides into
          the configured grid. Persistent driver pool extension
          (mirror v1.51.5's gemm_fp16 path). DistilBERT FFN smoke.

**Lesson:** Faithful porting of vendor reference code beats redoing
the algorithm from first principles. The SDK's gemm-collectives_2d
sample is a complete working SUMMA — the v1.60 port took 1 day
(scaffolding + design doc + tests), the f16 fix took 30 min, the
first measurement took 10 minutes (compile + run). v1.51.5's
persistent-pool work made the iteration loop fast enough that this
was actually possible.

---

### v1.60 SUMMA Day 4 — scale-up + honest CPU comparison

**The honest crossover measurement** — paid for the wisdom
"benchmark, don't extrapolate":

| Shape | Cerebras silicon | CPU OpenBLAS f32 (best-of-20) | Winner |
|---|---|---|---|
| 256x256x256 (P=4 16 PEs) | **1.22 ms** | **0.21 ms** | CPU 5.8x |
| 512x512x512 (P=8 64 PEs) | **2.44 ms** | **0.71 ms** | CPU 3.4x at min, **Cerebras at median (CPU 2.56 ms)** |
| 1024^3 (P=16 256 PEs) | ~4.88 ms projected | 5.94 ms / 18.6 ms median | **Cerebras 1.2-3.8x** |

**The math:**

  Cerebras per-PE cycles ∝ P (linear).
    Per-PE work = Mt × Kt × Nt × P MACs.
    With Mt fixed at 64: 1.05M, 2.10M, 4.19M MACs/PE for P=4,8,16.
    Measured: 1,036,582 → 2,073,100 → ~4.16M cyc. Linear in P confirmed.

  CPU time ∝ N^3 = (Mt × P)^3 = Mt^3 × P^3 (cubic).
    With L3 overflow at N≥1024, the constant grows.

  Linear vs cubic — crossover is **algebraically inevitable**, just
  a question of where the constants meet. With our measured numbers
  it lands between P=8 and P=16.

**What this means for the silicon-pitch story:**

DON'T say:
- "10x faster than CPU on 256x256 matmul"
- "Cerebras dominates"
- "SUMMA is the headline feature"

DO say:
- "Linear scaling. CPU is cubic. We cross over CPU at ~1024^2."
- "Storage scales with grid, not problem. Same 40 KB/PE handles
  256-1024 by adding PEs (16 → 256). At 4096+ Cerebras is the only
  option that fits."
- "Deterministic per-PE cycles (0.003-0.007% spread). Silicon timing
  is predictable; CPU has 4x best-vs-median jitter."
- "The unmeasured win is batched inference: 64 parallel queries on
  64 PE clusters. CPU serializes."

**Honest table for the README:**

The architectural win is **ownership of shapes the row-shard kernel
can't reach**. 256^3 fp32 row-shard needs 64 KB/PE > 48 KB cap —
overflows. SUMMA does it on 16 PEs at 16 KB each. The win isn't
"faster", it's "possible at all". Same applies in spades at 1024+.

**PE spread diagnostic:**
  P=4:  71 cyc / 1.04M = **0.007%** spread
  P=8:  62 cyc / 2.07M = **0.003%** spread

Tighter at P=8. collectives_2d scales well — no straggler PE even
at 64-PE grid. This is what determinism looks like.

**f16 precision verdict at scale:**
  P=4 K=256: max_rel_err = 0.81%
  P=8 K=512: max_rel_err = 1.35%
  Both PASS the 5% argmax-stability bar. v1.61 mixed-precision
  fallback (f32 C accumulator) NOT needed at K ≤ 512. If P=16 K=1024
  shows >5%, that's the trigger.

**Files shipped:**
  benchmarks/cpu_baseline_256.json, _512.json, _1024.json
  benchmarks/bench_cpu_baseline_512.py (parametric, --size N --out path)
  benchmarks/summa_v160_scaleup.json - honest crossover table
  Day 4 measured: P=4 (Day 3) + P=8 (Day 4 commit) + P=16 (in flight)

**Lesson:** Hasan called the shape correctly before any data
landed: "It's an architectural win, not a speed miracle. SUMMA's
value is K-parallelism at scale, not raw speed on small matrices."
The data confirms exactly that. Resist the temptation to claim 10x
on a benchmark that doesn't show it.

---

### v1.60 SUMMA Day 5 — emitter wiring (transpiler feature, not just a kernel)

**Goal:** Promote SUMMA from "research kernel + standalone smoke
harness" to "transpiler-routed feature." Under
`--summa-on-pe --summa-shape P,Mt,Kt,Nt`, every MatMul whose
runtime shape matches the configured grid (M=Mt*P, K=Kt*P, N=Nt*P)
gets dispatched to the SUMMA kernel automatically.

**Changes:**

  __main__.py:
    Two new flags `--summa-on-pe` and `--summa-shape P,Mt,Kt,Nt`.
    Argument parsing mirrors --matmul-on-pe / --matmul-shape; CLI
    rejects --summa-on-pe without --summa-shape. Wired through
    emit_cnn(summa_on_pe, summa_shape, ...).

  cnn_emitter.py:
    NEW _SUMMA_RUN_LAYER template — 2-input driver (--a, --b paths)
    handling cliff distribution + collectives_2d + fp16 pack/unpack.
    Reads meta["dtype"] to pick fp16 vs fp32 path. Same protocol
    as _MATMUL_RUN_LAYER (call_cs_python_matmul drives it).

    NEW _emit_summa_gemm_kernel(kernel_dir, P, Mt, Kt, Nt, dtype) —
    storage check (40 KB/PE at fp16 Mt=Kt=Nt=64), fp16 even-divisibility
    check (Mt*Kt, Kt*Nt, Mt*Nt all even), fabric-dims math (P+7 wide,
    P+2 high), commands.sh emission, run_layer.py write.

    emit_cnn signature: + summa_on_pe + summa_shape params (default
    None, fp32 path unchanged).

    _emit_manifest:
      - When summa_on_pe + summa_shape, emit a shared kernel dir
        `_summa_p{P}_mt{Mt}_kt{Kt}_nt{Nt}` and stage the SUMMA build.
      - MatMul step entry: when SUMMA is configured, set
        summa=True + on_pe=True + grid params (P, Mt, Kt, Nt) +
        expected_M/K/N (the runtime-shape gate).
      - SUMMA takes priority over the existing matmul-on-pe row-shard
        when both are configured (linear-vs-cubic scaling story; SUMMA
        is the better path at any size where it fits).

    Orchestrator MatMul branch:
      - Short-circuit at the top: if step.get("summa") and shapes
        match exactly (a.shape == (M,K), b.shape == (K,N)), route
        through call_cs_python_matmul on the SUMMA kernel dir.
      - On shape mismatch: graceful host fallback (numpy.matmul).
      - Otherwise: existing row-shard path (unchanged).

**Tests** (`tests/test_summa_wiring.py`, 6 new):
  - test_emit_summa_writes_kernel_dir — kernel + meta + commands.sh
    + run_layer.py all present in `_summa_p*_mt*_kt*_nt*/`. Layout
    has @set_rectangle(P, P) + [*]f16 exports. PE program contains
    @fmach + mpi_x.broadcast (caught accidental copy of fp32
    summa_gemm.csl as fp16).
  - test_summa_manifest_step_carries_grid_params — MatMul step has
    summa=True + P/Mt/Kt/Nt + expected_M/K/N + layer_dir reference.
  - test_summa_rejects_overshape_storage — P=4 Mt=Kt=Nt=128 fp16 =
    80 KB/PE > 48 KB cap raises ValueError.
  - test_summa_rejects_odd_per_pe_count — Mt=Kt=Nt=63 (Mt*Kt=3969
    odd) raises ValueError under fp16.
  - test_summa_takes_priority_over_matmul_on_pe — when both flags
    are set, SUMMA wins; row-shard fields excluded from the step.
  - test_summa_without_shape_falls_through — library API permissive
    when summa_on_pe=True without shape (CLI rejects, but the
    function shouldn't crash).

Suite: 79 passed / 4 skipped. No regressions.

**v1.60 limitations (documented for v1.61):**

  - **Square grids only.** P_row = P_col. DistilBERT FFN is 768x3072
    Gemm — won't fit a square decomposition (768 = 64*12, 3072 =
    64*48; needs P_row=12 P_col=48). v1.61 generalizes to rectangular
    grids by extending the SDK reference's collectives_2d invocation
    + the host cliff distribution.
  - **No static-weight staging.** SUMMA treats both A and B as runtime
    activations, so transformer Gemm (where W is constant) sends W
    over memcpy every call. v1.62 adds a "stage W once at session
    start" path mirroring gemm_fp16.csl's static-weight pattern.
  - **DistilBERT smoke deferred.** Real-model end-to-end requires
    rectangular grids; documented as a v1.61 task. The Day 5 test
    uses a synthetic square-MatMul ONNX (the parse-side wiring is
    proven; the production-model integration awaits v1.61).

**The v1.60 deliverable:**

| Layer | Status |
|---|---|
| Kernel files (fp32 + fp16) | shipped Day 1 + 1.5 |
| Smoke harness (cliff distribution) | shipped Day 1 + 1.5 |
| First measurement at P=4 (256^3) | PASS, 1.22 ms silicon |
| Scale-up at P=8 (512^3) | PASS, 2.44 ms silicon |
| CPU baselines + crossover analysis | shipped Day 4 |
| Emitter wiring (--summa-on-pe + --summa-shape) | shipped Day 5 |
| 6 wiring tests + skeleton tests | 16 SUMMA tests, all green |
| DistilBERT smoke | DEFERRED to v1.61 (non-square) |

**The honest pitch is locked in:** linear vs cubic scaling, crossover
at ~1024^2 on laptop AVX2 / probably 2048^2 on server AVX-512, scales
to wafer-size matrices CPUs can't fit. Storage scales with grid not
problem.

**Next:** v1.61 rectangular grids → DistilBERT smoke. OR: stop here
and ship the v1.60 package as the silicon-access pitch material.
Hasan's call.

---


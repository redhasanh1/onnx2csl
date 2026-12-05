"""ONNX graph parser → internal IR.

v1.1 supports operators needed for real public CNNs (validated against
the ONNX Model Zoo's MNIST-12):

    Gemm, MatMul, Relu, Conv, MaxPool, Flatten, Reshape, Add

Pre-passes fold common ONNX patterns before IR construction:
  * (Conv, Add(initializer))   -> ConvLayer with bias = initializer
  * (MatMul, Add(initializer)) -> GemmLayer with W = matmul rhs, b = initializer
  * Reshape with initializer shape -> resolved at parse time;
    Reshape applied to an initializer (e.g. weight prep) is folded into
    the consuming op
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import onnx
from onnx import numpy_helper

SUPPORTED_OPS: set[str] = {
    "Gemm", "MatMul", "Relu", "Conv", "MaxPool", "AveragePool", "GlobalAveragePool",
    "Flatten", "Reshape", "Add", "BatchNormalization", "Softmax", "Clip", "Concat",
    "Dropout", "Gelu", "LayerNormalization", "Transpose", "Div", "Mul", "Identity",
    "Where", "Expand", "Slice", "Equal", "Erf", "Pow", "ReduceMean", "Sub", "Sqrt",
    "Cast", "Tanh", "Sigmoid", "Squeeze", "Split", "Range", "ConstantOfShape",
    "RMSNormalization", "Neg", "Cos", "Sin", "ScatterND", "Greater", "Trilu",
    # Op_types that can be EITHER shape-compute (silently skipped) OR
    # activation ops (emitted as real layers). The producer/consumer
    # check in the parse loop decides which.
    "Shape", "Gather", "Unsqueeze", "Constant",
}


class UnsupportedOpError(NotImplementedError):
    """Raised when the ONNX graph contains an op v1 cannot handle."""


class LayerTooLargeError(NotImplementedError):
    """Raised when a layer is too large to shard across the supported PE widths."""


@dataclass
class GemmLayer:
    """A single Gemm op flattened into y = W @ x + b form.

    ONNX Gemm is `Y = alpha * A' * B' + beta * C` with optional transpose
    flags on A and B. v0 expects the canonical PyTorch nn.Linear export
    pattern (alpha=1, beta=1, transB=1) and rejects anything else.
    """

    name: str
    op: Literal["Gemm"] = "Gemm"
    in_dim: int = 0   # K — length of input vector
    out_dim: int = 0  # M — length of output vector
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))  # [M, K]
    bias: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))      # [M]
    inputs: list[str] = field(default_factory=list)   # ONNX tensor names this layer reads
    output: str = ""                                   # ONNX tensor name this layer writes


@dataclass
class ReluLayer:
    name: str
    op: Literal["Relu"] = "Relu"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ConvLayer:
    """A 2D convolution. Lowered to batched GEMV at compile time:
    for each output spatial position, the host gathers a [in_c * k_h * k_w]
    patch via im2col and runs the same single-Gemm kernel on it. The kernel
    weight layout is [out_c, in_c * k_h * k_w] — the reshape happens on
    host so the kernel is identical to the MLP Gemm path.
    """

    name: str
    op: Literal["Conv"] = "Conv"
    in_channels: int = 0
    out_channels: int = 0
    kernel_h: int = 0
    kernel_w: int = 0
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 1
    dilation_w: int = 1
    group: int = 1
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 0), dtype=np.float32))
    bias: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    inputs: list[str] = field(default_factory=list)
    output: str = ""
    # v1.45: post-Conv activation fused into the Conv step at parse time.
    # Set by _fuse_conv_relu when a ReluLayer / ClipLayer (min=0) follows
    # immediately. emit_cnn applies np.maximum(y, 0) and optional
    # np.minimum(y, fused_clip_max) inline in the Conv runtime branch.
    fused_relu: bool = False
    fused_clip_max: float | None = None

    @property
    def gemm_in_dim(self) -> int:
        return self.in_channels * self.kernel_h * self.kernel_w

    @property
    def gemm_out_dim(self) -> int:
        return self.out_channels

    def reshape_weight_to_2d(self) -> np.ndarray:
        """[out_c, in_c, k_h, k_w] -> [out_c, in_c * k_h * k_w]."""
        return self.weight.reshape(self.out_channels, self.gemm_in_dim).astype(np.float32, copy=False)

    def output_spatial(self, in_h: int, in_w: int) -> tuple[int, int]:
        out_h = (in_h + 2 * self.pad_h - self.dilation_h * (self.kernel_h - 1) - 1) // self.stride_h + 1
        out_w = (in_w + 2 * self.pad_w - self.dilation_w * (self.kernel_w - 1) - 1) // self.stride_w + 1
        return out_h, out_w


@dataclass
class FlattenLayer:
    """ONNX Flatten / Reshape — host-side no-op that linearizes a multi-axis
    tensor for downstream Gemm consumption. We don't track the exact reshape
    here; the host driver figures it out from runtime tensor shapes."""

    name: str
    op: Literal["Flatten"] = "Flatten"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class MaxPoolLayer:
    name: str
    op: Literal["MaxPool"] = "MaxPool"
    kernel_h: int = 0
    kernel_w: int = 0
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ResidualAddLayer:
    """Plain ONNX Add op that wasn't fused into a Conv/MatMul as bias —
    i.e. a residual / skip connection that sums two activation tensors.

    Both inputs come from previously-computed activations (no
    initializers). Output shape == inputs[0] shape == inputs[1] shape.
    """

    name: str
    op: Literal["ResidualAdd"] = "ResidualAdd"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class AvgPoolLayer:
    """ONNX AveragePool / GlobalAveragePool. The "global" variant is
    represented as an AvgPool whose kernel covers the entire input
    spatial extent — the parser fills in kernel_h/kernel_w from the
    incoming tensor shape and the orchestrator treats it identically
    to a normal AvgPool."""

    name: str
    op: Literal["AvgPool"] = "AvgPool"
    kernel_h: int = 0
    kernel_w: int = 0
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    count_include_pad: bool = False
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class SoftmaxLayer:
    name: str
    op: Literal["Softmax"] = "Softmax"
    axis: int = -1
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ClipLayer:
    """ONNX Clip op. MobileNetV2 uses Clip(0, 6) as ReLU6. We support
    constant min/max from initializers (opset 11+) or attributes (older
    opsets). Range applies elementwise."""

    name: str
    op: Literal["Clip"] = "Clip"
    min_val: float = float("-inf")
    max_val: float = float("inf")
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ConcatLayer:
    """Feature-tensor Concat along a single axis. SqueezeNet's Fire
    module concatenates two parallel Conv branches along the channel
    axis (axis=1). 2+ inputs allowed."""

    name: str
    op: Literal["Concat"] = "Concat"
    axis: int = 1
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class IdentityLayer:
    """Pass-through. Used for Dropout in inference (always identity) and
    any other op whose only effect is to alias a tensor under a new name."""

    name: str
    op: Literal["Identity"] = "Identity"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class GeluLayer:
    """ONNX Gelu (opset 20+). Two formulations differing by ~1e-7:
    exact:        x * 0.5 * (1 + erf(x / sqrt(2)))
    tanh-approx:  0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    PyTorch's nn.GELU(approximate='tanh') exports as approximate='tanh';
    default exports as approximate='none' (the exact form)."""

    name: str
    op: Literal["Gelu"] = "Gelu"
    approximate: str = "none"  # "none" | "tanh"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ReshapeLayer:
    """ONNX Reshape with a known target shape (from initializer or hoisted
    Constant). FlattenLayer is the special case where target is [-1] or
    [batch, -1]; this is the more general op for attention's multi-head
    [seq, d] -> [seq, h, d/h] reshape.

    target_shape may contain one -1 to mean "infer this dim from the
    others"; the orchestrator resolves it at runtime."""

    name: str
    op: Literal["Reshape"] = "Reshape"
    target_shape: list[int] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class GatherLayer:
    """ONNX Gather. Two flavors:
      - Embedding lookup: data is a stored weight (the embedding table),
        indices is an activation. `weight` holds data; `inputs=[indices]`.
      - Activation slice: data is an activation, indices are constants
        (e.g. ViT's "cls = output[:, 0]"). `weight=empty`, `indices`
        is stored as a small constant array; `inputs=[data]`.
    """

    name: str
    op: Literal["Gather"] = "Gather"
    axis: int = 0
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    indices: np.ndarray | None = None  # set in the activation-slice flavor
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class WhereLayer:
    """ONNX Where. output = condition ? x : y elementwise.
    Used for attention masks: mask out (set to large-negative) the
    positions where attention_mask == 0.
    Up to two of the three inputs may be folded constants."""

    name: str
    op: Literal["Where"] = "Where"
    inputs: list[str] = field(default_factory=list)
    # Folded constants by argument position (None = activation).
    cond_const: np.ndarray | None = None
    x_const: np.ndarray | None = None
    y_const: np.ndarray | None = None
    output: str = ""


@dataclass
class ScatterNDLayer:
    """ONNX ScatterND (reduction=None default). output = data with
    updates scattered at indices.
    Used in LLaMA-family attention mask construction. Each of the 3
    inputs may be a constant initializer."""

    name: str
    op: Literal["ScatterND"] = "ScatterND"
    inputs: list[str] = field(default_factory=list)
    data_const: np.ndarray | None = None
    indices_const: np.ndarray | None = None
    updates_const: np.ndarray | None = None
    output: str = ""


@dataclass
class GreaterLayer:
    """ONNX Greater. Elementwise output = (a > b). Returns bool."""

    name: str
    op: Literal["Greater"] = "Greater"
    inputs: list[str] = field(default_factory=list)
    a_const: np.ndarray | None = None
    b_const: np.ndarray | None = None
    output: str = ""


@dataclass
class TriluLayer:
    """ONNX Trilu. Returns upper or lower triangular part of input
    (along the last 2 dims). `upper=1` keeps upper triangle.
    `k` shifts the diagonal."""

    name: str
    op: Literal["Trilu"] = "Trilu"
    inputs: list[str] = field(default_factory=list)
    upper: int = 1
    k_const: np.ndarray | None = None
    output: str = ""


@dataclass
class OrtFallbackLayer:
    """v1.29 — graceful degradation. Captures a single ONNX node we
    don't have a handler for, plus its referenced initializers, into
    a stand-alone tiny ONNX model. At runtime the orchestrator opens
    an `onnxruntime.InferenceSession` on it and runs the activation(s)
    through. This lets ANY ONNX model parse + run end-to-end —
    supported ops go through our fast path, unsupported ops go
    through ORT.

    The captured ONNX bytes are saved to ``ort_fallback_<i>.onnx`` in
    the build dir at emit time. Activation inputs/outputs use the
    same names as the original ONNX node so the orchestrator's
    activation-name dict just works."""

    name: str
    op: Literal["OrtFallback"] = "OrtFallback"
    op_type: str = ""              # original ONNX op_type (Resize, TopK, ...)
    inputs: list[str] = field(default_factory=list)   # activation input names
    outputs: list[str] = field(default_factory=list)  # all output names
    output: str = ""
    onnx_bytes: bytes = b""        # serialized stand-alone ONNX (1 node + inits)


@dataclass
class ExpandLayer:
    """ONNX Expand. Broadcasts input to a given shape (via numpy
    broadcasting rules). Target shape may be a known constant from
    inits or a runtime-computed tensor (handled if it's hoisted)."""

    name: str
    op: Literal["Expand"] = "Expand"
    target_shape: list[int] | None = None
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class SliceLayer:
    """ONNX Slice (opset 10+). Selects a sub-range along given axes.
    starts/ends/axes/steps may be constants from initializers (static
    case) or runtime activations (dynamic-shape case). When a slot is
    runtime, the corresponding `*_runtime` flag is True and the value
    is read from `inputs[1+]` at orchestration time."""

    name: str
    op: Literal["Slice"] = "Slice"
    starts: list[int] = field(default_factory=list)
    ends: list[int] = field(default_factory=list)
    axes: list[int] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    runtime_slots: tuple[bool, bool, bool, bool] = (False, False, False, False)
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class EqualLayer:
    """ONNX Equal — elementwise a == b producing a bool tensor.
    Either operand may be a folded constant."""

    name: str
    op: Literal["Equal"] = "Equal"
    inputs: list[str] = field(default_factory=list)
    const_value: np.ndarray | None = None
    output: str = ""


@dataclass
class RangeLayer:
    """ONNX Range. output = arange(start, limit, delta). All three inputs
    are scalars — typically constants for static seq_len, or runtime
    scalars derived from Shape for dynamic seq_len."""

    name: str
    op: Literal["Range"] = "Range"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ConstantOfShapeLayer:
    """ONNX ConstantOfShape. Fills a tensor of the given shape with a
    constant scalar value. Shape input is a runtime int64 vector."""

    name: str
    op: Literal["ConstantOfShape"] = "ConstantOfShape"
    fill_value: float = 0.0
    fill_dtype: int = 1  # ONNX TensorProto type
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ShapeLayer:
    """ONNX Shape — output = the dynamic shape of the input as int64.
    Used for runtime shape compute when the input shape isn't fixed at
    compile time (transformers with variable seq_len)."""

    name: str
    op: Literal["Shape"] = "Shape"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class UnaryOpLayer:
    """Elementwise unary op with no parameters: Erf, Sqrt, Tanh."""

    name: str
    op: Literal["Erf", "Sqrt", "Tanh", "Sigmoid", "Neg", "Cos", "Sin"] = "Erf"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class CastLayer:
    """ONNX Cast — change dtype. `to` is the ONNX TensorProto.DataType
    (1=float, 6=int32, 7=int64, 9=bool, 10=float16)."""

    name: str
    op: Literal["Cast"] = "Cast"
    to: int = 1
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class SqueezeLayer:
    """ONNX Squeeze — remove size-1 dim(s). Inverse of Unsqueeze."""

    name: str
    op: Literal["Squeeze"] = "Squeeze"
    axes: list[int] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class SplitLayer:
    """ONNX Split — slice a tensor along `axis` into N output chunks.
    Each output gets an independent name in the IR; the orchestrator
    places all of them into the activations dict in one step."""

    name: str
    op: Literal["Split"] = "Split"
    axis: int = 0
    split_sizes: list[int] = field(default_factory=list)  # empty = equal split
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)  # multi-output
    output: str = ""  # alias to outputs[0] for compat with single-output code paths


@dataclass
class PowLayer:
    """ONNX Pow. Almost always exponent=2 (variance computation)."""

    name: str
    op: Literal["Pow"] = "Pow"
    exponent: float = 2.0
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class ReduceMeanLayer:
    """ONNX ReduceMean over given axes (or all axes if empty).
    keepdims preserves the reduced dims as size 1."""

    name: str
    op: Literal["ReduceMean"] = "ReduceMean"
    axes: list[int] = field(default_factory=list)
    keepdims: bool = True
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class SubLayer:
    """ONNX Sub elementwise. Either operand may be a folded constant."""

    name: str
    op: Literal["Sub"] = "Sub"
    inputs: list[str] = field(default_factory=list)
    const_value: np.ndarray | None = None
    const_on_lhs: bool = False
    output: str = ""


@dataclass
class UnsqueezeLayer:
    """ONNX Unsqueeze — insert size-1 dim(s) into the input shape.
    Used on activations (e.g. expanding attention mask from [batch, seq]
    to [batch, 1, 1, seq]). The shape-compute variant gets silently
    skipped before reaching this layer."""

    name: str
    op: Literal["Unsqueeze"] = "Unsqueeze"
    axes: list[int] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class TransposeLayer:
    """ONNX Transpose op. perm specifies the axis order; e.g. for k.T
    on a [seq, d] tensor, perm=[1, 0]."""

    name: str
    op: Literal["Transpose"] = "Transpose"
    perm: list[int] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class MatMulLayer:
    """Dynamic MatMul — both inputs are activation tensors (no weight
    initializer). Used for Q @ K.T and Attn @ V in attention. Distinct
    from GemmLayer which fuses MatMul + Add(bias) with W as a stored
    initializer."""

    name: str
    op: Literal["MatMul"] = "MatMul"
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class FusedAttentionLayer:
    """Fused attention block: y = softmax(Q @ K^T / sqrt(d_k)) @ V.

    Synthesized post-parse by `_fold_attention_pattern` when it
    detects the canonical MatMul → Softmax → MatMul subgraph (with
    optional intermediate Div by sqrt(d_k)). Replaces three layers
    with a single FusedAttentionLayer step. Maps to fused_attention.csl
    when --fused-attention-on-pe is set; otherwise falls back to host
    via the original MatMul/Softmax/MatMul branches.

    inputs = [Q_name, K_name, V_name]
    output = name of the second MatMul's output
    scale  = 1/sqrt(d_k) if a Div was found between MatMul and
             Softmax, else 1.0 (kernel applies internally)
    """

    name: str
    op: Literal["FusedAttention"] = "FusedAttention"
    inputs: list[str] = field(default_factory=list)
    output: str = ""
    scale: float = 1.0


@dataclass
class FusedMlpLayer:
    """Fused MLP block: y = W2 @ activation(W1 @ x + b1) + b2 in one launch.

    Synthesized post-parse by `_detect_mlp_pattern` when it finds the
    canonical Gemm -> {ReLU|GELU} -> Gemm subgraph (DistilBERT FFN
    block, GPT-2 FFN block, ViT MLP, etc). Replaces three layers
    with a single FusedMlpLayer step.

    Maps to mlp_block_f16.csl (single-PE, v1.65 Day 1) or
    mlp_block_multi_f16.csl (width-sharded with intra-slice allgather,
    v1.65 Day 2) or mlp_block_2d_f16.csl (2D-grid, v1.65 Day 16) when
    --fused-mlp-on-pe is set. Storage budget + width auto-pick happens
    at emit time.

    Falls back to host (sequential Gemm + activation + Gemm) when the
    flag isn't set OR when the shape doesn't fit any feasible width.

    activation : "relu" (default) or "gelu". v1.65 Day 18 #1c extended
                 _detect_mlp_pattern to also catch Gemm-GELU-Gemm
                 (DistilBERT/BERT/GPT FFN), recording activation="gelu".
                 The current kernels only implement "relu" — emit-time
                 routing falls back to legacy if activation != "relu".
                 GELU kernel variant lands in Phase 2.

    in_dim    : x's last dim (= W1's K dim)
    inter_dim : W1.out_dim = W2.in_dim (the intermediate hidden layer)
    out_dim   : W2.out_dim (typically == in_dim for "round-trip" FFN
                blocks, but the detector allows asymmetric out_dim too)
    """

    name: str
    op: Literal["FusedMlp"] = "FusedMlp"
    in_dim: int = 0
    inter_dim: int = 0
    out_dim: int = 0
    activation: Literal["relu", "gelu"] = "relu"
    W1: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    b1: np.ndarray = field(default_factory=lambda: np.zeros((0,),  dtype=np.float32))
    W2: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    b2: np.ndarray = field(default_factory=lambda: np.zeros((0,),  dtype=np.float32))
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class FusedLnAddLayer:
    """Fused (residual Add + LayerNorm) in one launch: v1.65 Day 11.

    y = LayerNorm(x + residual, gamma, beta, eps)

    Synthesized post-parse by `_detect_ln_add_pattern` when it finds a
    ResidualAdd directly feeding a LayerNorm with no other consumer of
    the Add output. The pre-norm / post-norm transformer pattern hits
    this every block (DistilBERT, BERT, GPT-2 post-norm, ViT).

    Maps to ln_add_f16.csl when --ln-add-on-pe is set. Falls back to
    sequential ResidualAdd + LayerNorm when the flag isn't set.

    inputs[0] is x (sublayer output), inputs[1] is residual (skip).
    gamma/beta carry the LN weights; epsilon mirrors LayerNormLayer.
    """

    name: str
    op: Literal["FusedLnAdd"] = "FusedLnAdd"
    epsilon: float = 1e-5
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))  # gamma
    bias:   np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))  # beta
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class BinaryOpLayer:
    """Elementwise binary op (Div, Mul, Add) between an activation and
    either another activation or a known scalar/tensor constant.
    Stored constants live in `const_value` (None means both inputs are
    activations)."""

    name: str
    op: Literal["Div", "Mul", "Add"] = "Div"
    const_value: np.ndarray | None = None  # if set, applied to inputs[0]
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class LayerNormLayer:
    """ONNX LayerNormalization (opset 17+). Normalizes over the trailing
    `axis..` dims, then scales by gamma and shifts by beta:
        y = (x - mean) / sqrt(var + eps) * gamma + beta
    where mean/var are computed over the normalized axes per-element of
    the leading axes. Transformer norm is always axis=-1 (last dim)."""

    name: str
    op: Literal["LayerNorm"] = "LayerNorm"
    axis: int = -1
    epsilon: float = 1e-5
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))  # gamma
    bias: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))    # beta
    inputs: list[str] = field(default_factory=list)
    output: str = ""


@dataclass
class RmsNormLayer:
    """RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * gamma. No mean
    subtraction, no beta — used by LLaMA-family / SmolLM / TinyLlama.
    Detected from the 7-node pattern Pow→ReduceMean→Add→Sqrt→Div(1,_)
    →Mul(x,_)→Mul(gamma,_) at parse time."""

    name: str
    op: Literal["RmsNorm"] = "RmsNorm"
    epsilon: float = 1e-6
    weight: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))  # gamma
    inputs: list[str] = field(default_factory=list)
    output: str = ""


Layer = (
    GemmLayer | ReluLayer | ConvLayer | FlattenLayer
    | MaxPoolLayer | ResidualAddLayer | AvgPoolLayer | SoftmaxLayer
)


@dataclass
class ParsedModel:
    """Internal IR for the transpiler. A linear sequence of layers.

    Branching, residuals, and multi-input ops are not supported in v1.
    """

    layers: list[Layer]
    input_dim: int
    output_dim: int
    # Constants/initializers from the ONNX graph that are referenced as
    # inputs by layers in `layers` (e.g. ViT's CLS-token folded into a
    # constant Concat input). The emitter saves these into a static
    # asset for the orchestrator to load at startup.
    _inits_extended: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_gemms(self) -> int:
        return sum(1 for layer in self.layers if isinstance(layer, GemmLayer))

    @property
    def num_convs(self) -> int:
        return sum(1 for layer in self.layers if isinstance(layer, ConvLayer))

    @property
    def num_maxpools(self) -> int:
        return sum(1 for layer in self.layers if isinstance(layer, MaxPoolLayer))

    @property
    def has_conv(self) -> bool:
        return self.num_convs > 0


def _initializers(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}


def _attr_int(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _attr_float(node: onnx.NodeProto, name: str, default: float = 0.0) -> float:
    for attr in node.attribute:
        if attr.name == name:
            return float(attr.f)
    return default


def _attr_ints(node: onnx.NodeProto, name: str, default: tuple[int, ...] = ()) -> tuple[int, ...]:
    for attr in node.attribute:
        if attr.name == name:
            return tuple(int(x) for x in attr.ints)
    return default


def _attr_string(node: onnx.NodeProto, name: str, default: str = "") -> str:
    for attr in node.attribute:
        if attr.name == name:
            return attr.s.decode("utf-8")
    return default


def _resolve_reshapes(graph: onnx.GraphProto, inits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fold compile-time Reshapes whose data input is an initializer.

    Returns an extended initializer map that includes the reshaped output
    tensors (so downstream nodes can find them as if they were initializers).
    """
    extended = dict(inits)
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        if len(node.input) < 2:
            continue
        data_name, shape_name = node.input[0], node.input[1]
        if data_name not in extended or shape_name not in extended:
            continue  # operates on activation, not initializer — leave for runtime
        data = extended[data_name]
        shape = extended[shape_name].astype(np.int64)
        # ONNX Reshape: 0 means "keep this dim", -1 means "infer".
        target = []
        for i, s in enumerate(shape):
            if s == 0:
                target.append(data.shape[i])
            else:
                target.append(int(s))
        extended[node.output[0]] = np.array(data).reshape(target)
    return extended


def _compute_same_upper_pads(in_size: int, kernel: int, stride: int) -> tuple[int, int]:
    """ONNX SAME_UPPER: pad so out_size = ceil(in_size / stride). When the
    total pad amount is odd, the extra pad goes at the END (upper)."""
    out_size = (in_size + stride - 1) // stride
    total_pad = max(0, (out_size - 1) * stride + kernel - in_size)
    pad_begin = total_pad // 2
    pad_end = total_pad - pad_begin
    return pad_begin, pad_end


def _fold_batchnorm_into_conv(
    conv_W: np.ndarray,         # [out_c, in_c, kh, kw]
    conv_b: np.ndarray,         # [out_c] (zeros if Conv had no bias)
    bn_node: onnx.NodeProto,
    inits: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNormalization (inference mode) into the preceding Conv's
    weights and bias.

    BN(x) = γ * (x - μ) / sqrt(σ² + ε) + β
          = s * x + t   where s = γ / sqrt(σ² + ε), t = β - μ * s

    Conv-then-BN(x) = s * (W @ x + b) + t = (s * W) @ x + (s * b + t)
    so W' = W * s[oc, None, None, None], b' = b * s + t

    BN's 5 inputs (in order): X, scale (γ), B (β), mean (μ), var (σ²).
    """
    if len(bn_node.input) < 5:
        raise UnsupportedOpError(
            f"BatchNormalization '{bn_node.name}' has {len(bn_node.input)} inputs, expected 5"
        )
    scale_n, bias_n, mean_n, var_n = bn_node.input[1:5]
    for n in (scale_n, bias_n, mean_n, var_n):
        if n not in inits:
            raise UnsupportedOpError(
                f"BatchNormalization '{bn_node.name}' input '{n}' not an initializer"
            )

    gamma   = inits[scale_n].astype(np.float32, copy=False)
    beta    = inits[bias_n ].astype(np.float32, copy=False)
    mean    = inits[mean_n ].astype(np.float32, copy=False)
    var     = inits[var_n  ].astype(np.float32, copy=False)
    epsilon = _attr_float(bn_node, "epsilon", 1e-5)

    out_c = conv_W.shape[0]
    if any(arr.shape != (out_c,) for arr in (gamma, beta, mean, var)):
        raise UnsupportedOpError(
            f"BatchNormalization '{bn_node.name}' param shapes "
            f"({gamma.shape}, {beta.shape}, {mean.shape}, {var.shape}) "
            f"don't all match conv out_channels {out_c}"
        )

    s = gamma / np.sqrt(var + epsilon)   # [out_c]
    t = beta - mean * s                  # [out_c]

    W_new = conv_W * s.reshape(-1, 1, 1, 1)
    b_new = conv_b * s + t
    return W_new.astype(np.float32, copy=False), b_new.astype(np.float32, copy=False)


def _parse_conv(
    node: onnx.NodeProto,
    inits: dict[str, np.ndarray],
    shapes: dict[str, tuple[int, ...]],
    bias_override: np.ndarray | None = None,
) -> ConvLayer:
    """Parse an ONNX Conv node. Scope: 2D conv, group=1, dilation=1.

    `bias_override` allows the caller to supply a bias parsed from a
    fused (Conv, Add(initializer)) pair. The bias is squeezed to 1D.
    """
    kernel_shape = _attr_ints(node, "kernel_shape")
    if len(kernel_shape) != 2:
        raise UnsupportedOpError(
            f"Conv '{node.name}' kernel_shape={kernel_shape}; only 2D conv is supported"
        )
    kh, kw = kernel_shape

    strides = _attr_ints(node, "strides", (1, 1))
    sh, sw = strides

    dilations = _attr_ints(node, "dilations", (1, 1))
    if dilations != (1, 1):
        raise UnsupportedOpError(f"Conv '{node.name}' dilations={dilations}; only 1,1 supported")

    group = _attr_int(node, "group", 1)

    auto_pad = _attr_string(node, "auto_pad", "NOTSET")
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        # Compute pad from input H, W.
        in_shape = shapes.get(node.input[0])
        if in_shape is None or len(in_shape) != 4:
            raise UnsupportedOpError(
                f"Conv '{node.name}' auto_pad={auto_pad} but input shape {in_shape} unknown/non-4D"
            )
        in_h, in_w = in_shape[2], in_shape[3]
        ph_begin, ph_end = _compute_same_upper_pads(in_h, kh, sh)
        pw_begin, pw_end = _compute_same_upper_pads(in_w, kw, sw)
        if ph_begin != ph_end or pw_begin != pw_end:
            # Asymmetric pad. Our im2col supports symmetric only; raise to be safe.
            raise UnsupportedOpError(
                f"Conv '{node.name}' SAME_UPPER produces asymmetric pads "
                f"(h={ph_begin},{ph_end} w={pw_begin},{pw_end}); not yet supported"
            )
        pad_h, pad_w = ph_begin, pw_begin
    elif auto_pad == "VALID":
        pad_h = pad_w = 0
    else:
        pads = _attr_ints(node, "pads", (0, 0, 0, 0))
        if len(pads) != 4:
            raise UnsupportedOpError(f"Conv '{node.name}' pads={pads}; need 4 values")
        pad_h_begin, pad_w_begin, pad_h_end, pad_w_end = pads
        if pad_h_begin != pad_h_end or pad_w_begin != pad_w_end:
            raise UnsupportedOpError(
                f"Conv '{node.name}' asymmetric pads={pads}; symmetric only"
            )
        pad_h, pad_w = pad_h_begin, pad_w_begin

    # Weight initializer is required.
    if len(node.input) < 2:
        raise UnsupportedOpError(f"Conv '{node.name}' missing weight input")
    w_name = node.input[1]
    if w_name not in inits:
        raise UnsupportedOpError(
            f"Conv '{node.name}' weight '{w_name}' not a graph initializer"
        )
    weight = inits[w_name]
    if weight.ndim != 4:
        raise UnsupportedOpError(
            f"Conv '{node.name}' weight rank {weight.ndim}; need 4 (out_c, in_c, k_h, k_w)"
        )
    out_c, in_per_group, w_kh, w_kw = weight.shape
    in_c = in_per_group * group
    if (w_kh, w_kw) != (kh, kw):
        raise UnsupportedOpError(
            f"Conv '{node.name}' weight kernel {w_kh}x{w_kw} != kernel_shape {kh}x{kw}"
        )
    if group != 1:
        # Depthwise: group == in_c AND out_c == in_c (channel multiplier 1).
        # MobileNetV1/V2 always use multiplier=1; multiplier>1 is exotic.
        if group != in_c or out_c != in_c:
            raise UnsupportedOpError(
                f"Conv '{node.name}' group={group} in_c={in_c} out_c={out_c}; "
                f"only group=1 (dense) or depthwise with group=in_c=out_c is supported"
            )

    # Bias resolution order:
    #   1. caller-supplied (from a fused Add immediately after Conv) — squeeze to 1D
    #   2. Conv's own 3rd input
    #   3. zeros
    if bias_override is not None:
        b = np.asarray(bias_override).squeeze()
        if b.ndim == 0:
            b = b.reshape(1)
        if b.shape != (out_c,):
            raise UnsupportedOpError(
                f"Conv '{node.name}' fused bias shape {b.shape} != ({out_c},)"
            )
        bias = b
    elif len(node.input) >= 3 and node.input[2] in inits:
        bias = inits[node.input[2]]
        if bias.shape != (out_c,):
            raise UnsupportedOpError(
                f"Conv '{node.name}' bias shape {bias.shape} != ({out_c},)"
            )
    else:
        bias = np.zeros(out_c, dtype=np.float32)

    return ConvLayer(
        name=node.name or f"conv_{node.input[0]}",
        in_channels=int(in_c),
        out_channels=int(out_c),
        kernel_h=int(kh),
        kernel_w=int(kw),
        stride_h=int(sh),
        stride_w=int(sw),
        pad_h=int(pad_h),
        pad_w=int(pad_w),
        group=int(group),
        weight=weight.astype(np.float32, copy=False),
        bias=bias.astype(np.float32, copy=False),
    )


def _parse_maxpool(node: onnx.NodeProto) -> MaxPoolLayer:
    kh, kw = _attr_ints(node, "kernel_shape")
    sh, sw = _attr_ints(node, "strides", (1, 1))
    pads = _attr_ints(node, "pads", (0, 0, 0, 0))
    if len(pads) == 4:
        ph, pw = pads[0], pads[1]
        if pads[0] != pads[2] or pads[1] != pads[3]:
            raise UnsupportedOpError(
                f"MaxPool '{node.name}' asymmetric pads={pads}; symmetric only"
            )
    else:
        ph = pw = 0
    return MaxPoolLayer(
        name=node.name or "maxpool",
        kernel_h=int(kh), kernel_w=int(kw),
        stride_h=int(sh), stride_w=int(sw),
        pad_h=int(ph), pad_w=int(pw),
    )


def _parse_matmul_with_add(
    matmul_node: onnx.NodeProto,
    add_node: onnx.NodeProto | None,
    inits: dict[str, np.ndarray],
) -> GemmLayer:
    """Lower (MatMul, optional Add(initializer)) to a GemmLayer.

    MatMul rhs is expected to be an initializer of shape [K, N]; we
    treat it as the GEMM weight transposed (Gemm's W is [N, K]).
    Add bias is squeezed to 1D.
    """
    if len(matmul_node.input) != 2:
        raise UnsupportedOpError(f"MatMul '{matmul_node.name}' arity {len(matmul_node.input)}")
    rhs_name = matmul_node.input[1]
    if rhs_name not in inits:
        raise UnsupportedOpError(
            f"MatMul '{matmul_node.name}' rhs '{rhs_name}' not an initializer"
        )
    rhs = inits[rhs_name]
    if rhs.ndim != 2:
        raise UnsupportedOpError(
            f"MatMul '{matmul_node.name}' rhs rank {rhs.ndim}; only 2D supported"
        )
    K, N = rhs.shape
    weight = rhs.T  # Gemm wants [N, K]

    if add_node is not None:
        bias_name = add_node.input[1]
        if bias_name not in inits:
            raise UnsupportedOpError(
                f"MatMul+Add '{add_node.name}' bias '{bias_name}' not an initializer"
            )
        b = inits[bias_name].squeeze()
        if b.ndim == 0:
            b = b.reshape(1)
        if b.shape != (N,):
            raise UnsupportedOpError(
                f"MatMul+Add bias shape {b.shape} != ({N},)"
            )
        bias = b
    else:
        bias = np.zeros(N, dtype=np.float32)

    return GemmLayer(
        name=matmul_node.name or f"matmul_{matmul_node.input[0]}",
        in_dim=int(K),
        out_dim=int(N),
        weight=weight.astype(np.float32, copy=False),
        bias=bias.astype(np.float32, copy=False),
    )


def _parse_gemm(node: onnx.NodeProto, inits: dict[str, np.ndarray]) -> GemmLayer:
    alpha = _attr_float(node, "alpha", 1.0)
    beta = _attr_float(node, "beta", 1.0)
    trans_a = _attr_int(node, "transA", 0)
    trans_b = _attr_int(node, "transB", 0)

    if alpha != 1.0 or beta != 1.0:
        raise UnsupportedOpError(
            f"Gemm '{node.name}' has alpha={alpha}, beta={beta}; v0 requires alpha=beta=1"
        )
    if trans_a != 0:
        raise UnsupportedOpError(f"Gemm '{node.name}' has transA=1; v0 only supports transA=0")

    a_name, b_name, c_name = node.input[0], node.input[1], node.input[2]
    if b_name not in inits or c_name not in inits:
        raise UnsupportedOpError(
            f"Gemm '{node.name}' weights/bias are not graph initializers; v0 expects "
            "the standard nn.Linear export pattern"
        )

    weight = inits[b_name]  # PyTorch exports [out_dim, in_dim] with transB=1
    if trans_b == 1:
        # weight is already [out_dim, in_dim] — the canonical layout we want
        pass
    else:
        # weight is [in_dim, out_dim] — transpose to canonical layout
        weight = weight.T

    bias = inits[c_name]
    out_dim, in_dim = weight.shape
    if bias.shape != (out_dim,):
        raise UnsupportedOpError(
            f"Gemm '{node.name}' bias shape {bias.shape} doesn't match out_dim {out_dim}"
        )

    return GemmLayer(
        name=node.name or f"gemm_{a_name}",
        in_dim=int(in_dim),
        out_dim=int(out_dim),
        weight=weight.astype(np.float32, copy=False),
        bias=bias.astype(np.float32, copy=False),
    )


def _fold_constants(layers: list, inits_extended: dict) -> list:
    """v1.45 pass 1: evaluate sub-expressions over only initializers /
    folded constants at parse time, replacing the layer with a new
    entry in `inits_extended`. Mutates `inits_extended` in place.

    Covers BinaryOpLayer (Add/Sub/Mul/Div), UnaryOpLayer (Sqrt, Neg,
    Sigmoid, Cos, Sin, Tanh), and ReshapeLayer when the input is a
    known initializer/constant. Skips ops whose computation isn't
    cheap or whose semantics depend on runtime shape (Pow with
    fractional exponent on tensors, e.g.).
    """
    new_layers: list = []
    def _binop(op_name, a, b):
        if   op_name == "Add": return np.add(a, b)
        elif op_name == "Sub": return np.subtract(a, b)
        elif op_name == "Mul": return np.multiply(a, b)
        elif op_name == "Div": return np.divide(a, b)
        return None
    for layer in layers:
        # BinaryOpLayer fold: activation is always at inputs[0]; the
        # constant is either inputs[1] (rare 2-activation case where both
        # happen to be initializers) or carried in const_value (the
        # parser's typical path: see parser.py:2511-2526).
        if isinstance(layer, BinaryOpLayer):
            ins = list(layer.inputs)
            try:
                if len(ins) == 1 and layer.const_value is not None and ins[0] in inits_extended:
                    a = inits_extended[ins[0]]
                    b = np.asarray(layer.const_value)
                    r = _binop(layer.op, a, b)
                    if r is not None:
                        inits_extended[layer.output] = np.asarray(r)
                        continue
                elif len(ins) == 2 and ins[0] in inits_extended and ins[1] in inits_extended:
                    a = inits_extended[ins[0]]; b = inits_extended[ins[1]]
                    r = _binop(layer.op, a, b)
                    if r is not None:
                        inits_extended[layer.output] = np.asarray(r)
                        continue
            except Exception:
                pass
        # UnaryOpLayer with constant input
        if isinstance(layer, UnaryOpLayer) and layer.inputs and layer.inputs[0] in inits_extended:
            a = inits_extended[layer.inputs[0]]
            try:
                if   layer.op == "Sqrt": r = np.sqrt(a)
                elif layer.op == "Neg":  r = np.negative(a)
                elif layer.op == "Tanh": r = np.tanh(a)
                elif layer.op == "Sin":  r = np.sin(a)
                elif layer.op == "Cos":  r = np.cos(a)
                else: r = None
                if r is not None:
                    inits_extended[layer.output] = np.asarray(r).astype(np.float32, copy=False)
                    continue
            except Exception:
                pass
        # ReshapeLayer with constant input
        if isinstance(layer, ReshapeLayer) and layer.inputs and layer.inputs[0] in inits_extended:
            try:
                a = inits_extended[layer.inputs[0]]
                shape = tuple(int(s) for s in layer.target_shape)
                if -1 in shape:
                    inferred = a.size // -int(np.prod(shape))
                    shape = tuple(inferred if s == -1 else s for s in shape)
                inits_extended[layer.output] = np.asarray(a).reshape(shape)
                continue
            except Exception:
                pass
        new_layers.append(layer)
    return new_layers


def _eliminate_dead_layers(layers: list, model_output_names: list) -> list:
    """v1.45 pass 2: drop layers whose outputs are not transitively
    consumed by any layer reachable from `model_output_names`.
    Mutates nothing; returns a filtered list.
    """
    if not model_output_names:
        return layers
    # output -> producing-index
    output_to_idx: dict = {}
    for i, layer in enumerate(layers):
        out = getattr(layer, "output", None)
        if out:
            output_to_idx[out] = i
    # Reverse-reachability: BFS from model outputs back through
    # `inputs` edges.
    reachable: set = set()
    frontier: list = list(model_output_names)
    while frontier:
        name = frontier.pop()
        idx = output_to_idx.get(name)
        if idx is None or idx in reachable:
            continue
        reachable.add(idx)
        layer = layers[idx]
        for inp in getattr(layer, "inputs", []) or []:
            if inp in output_to_idx and output_to_idx[inp] not in reachable:
                frontier.append(inp)
    # Defensive: if no layer's output was in model_output_names at all
    # (shouldn't happen for well-formed ONNX), don't drop anything.
    if not reachable:
        return layers
    # Keep the order; drop unreachable.
    return [layer for i, layer in enumerate(layers) if i in reachable]


def _detect_gelu_pattern(layers: list) -> list:
    """v1.45 pass 3: detect canonical GELU decompositions and fold
    into a single GeluLayer.

    Exact form (`approximate="exact"`):
        y = 0.5 * x * (1 + Erf(x / sqrt(2)))
    ONNX export node order varies; we anchor on the Erf node and
    walk backward to find the Div(x, sqrt2_const), forward to find
    the Add(., 1), and then the two Muls. The two Muls can be in
    either order (0.5 first or x first); we accept either.

    Tanh-approximate form (`approximate="tanh"`):
        y = 0.5 * x * (1 + Tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    Anchor on Tanh; walk back through Mul(., sqrt(2/pi)) and
    Add(x, Mul(0.044715, Pow(x, 3))). Replace.

    Conservative: only matches when all the constants are within fp32
    noise of the canonical values. Anything else falls through to
    the existing per-op host handlers (Erf+Mul+Mul stays as-is).
    """
    # Build helpers
    output_to_idx: dict = {}
    for i, layer in enumerate(layers):
        out = getattr(layer, "output", None)
        if out:
            output_to_idx[out] = i
    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    consumed: set = set()
    folded: dict = {}      # erf_or_tanh_idx -> (GeluLayer, absorbed_idxs)

    SQRT2 = float(np.sqrt(2.0))

    def _is_close(a, b, tol=5e-3):
        try:
            return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
        except Exception:
            return False

    def _const_scalar(name):
        """Return scalar const if `name` is a 0/1-d initializer-like
        constant on a BinaryOpLayer's const_value. Returns None
        otherwise."""
        idx = output_to_idx.get(name)
        if idx is None:
            return None
        layer = layers[idx]
        if isinstance(layer, BinaryOpLayer) and layer.const_value is not None:
            arr = np.asarray(layer.const_value).reshape(-1)
            if arr.size == 1:
                return float(arr[0])
        return None

    for i, layer in enumerate(layers):
        if i in consumed:
            continue
        # Exact GELU: anchor on UnaryOpLayer with op=="Erf"
        if (isinstance(layer, UnaryOpLayer) and layer.op == "Erf"
                and layer.inputs):
            erf_in = layer.inputs[0]
            div_idx = output_to_idx.get(erf_in)
            if div_idx is None:
                continue
            div_layer = layers[div_idx]
            if not (isinstance(div_layer, BinaryOpLayer)
                    and div_layer.op == "Div"
                    and div_layer.const_value is not None):
                continue
            divisor = float(np.asarray(div_layer.const_value).reshape(-1)[0])
            if not _is_close(divisor, SQRT2):
                continue
            # BinaryOpLayer: activation is always at inputs[0] when
            # const_value is set (parser rejects const-on-lhs at
            # parser.py:2513).
            x_name = div_layer.inputs[0]
            # Forward: Add(erf_out, 1)
            erf_consumers = input_to_idxs.get(layer.output, [])
            if len(erf_consumers) != 1:
                continue
            add_idx = erf_consumers[0]
            add_layer = layers[add_idx]
            if not (isinstance(add_layer, BinaryOpLayer)
                    and add_layer.op == "Add"
                    and add_layer.const_value is not None
                    and _is_close(float(np.asarray(add_layer.const_value).reshape(-1)[0]), 1.0)):
                continue
            # Forward: two Muls (any order). One mul applies 0.5, the
            # other multiplies by x.
            ax_consumers = input_to_idxs.get(add_layer.output, [])
            if len(ax_consumers) != 1:
                continue
            mul1_idx = ax_consumers[0]
            mul1 = layers[mul1_idx]
            if not isinstance(mul1, BinaryOpLayer) or mul1.op != "Mul":
                continue
            # mul1 is either: (Add+1) * x_or_0.5, then mul2 = output * (the other)
            # We need to consume two muls bringing in x and 0.5.
            mul2_consumers = input_to_idxs.get(mul1.output, [])
            if len(mul2_consumers) != 1:
                continue
            mul2_idx = mul2_consumers[0]
            mul2 = layers[mul2_idx]
            if not isinstance(mul2, BinaryOpLayer) or mul2.op != "Mul":
                continue

            # Collect the constants/activations consumed by mul1 and mul2.
            # When const_value is set, the activation is at inputs[0].
            def _mul_const_and_other(mul):
                if mul.const_value is not None:
                    c = float(np.asarray(mul.const_value).reshape(-1)[0])
                    other = mul.inputs[0]   # activation always at inputs[0]
                    return c, other
                return None, None
            c1, other1 = _mul_const_and_other(mul1)
            c2, other2 = _mul_const_and_other(mul2)
            saw_half = (c1 is not None and _is_close(c1, 0.5)) or \
                       (c2 is not None and _is_close(c2, 0.5))
            # The "x" input must appear in either mul1 or mul2's inputs.
            # If the mul has const_value, only inputs[0] is real; if no
            # const_value, both inputs[0] and inputs[1] are activations.
            uses_x = False
            for mul in (mul1, mul2):
                ins_to_check = mul.inputs[:1] if mul.const_value is not None else list(mul.inputs)
                if x_name in ins_to_check:
                    uses_x = True
                    break
            if not (saw_half and uses_x):
                continue

            # All checks pass — fold.
            gelu = GeluLayer(
                name=f"gelu_{mul2.name or i}",
                inputs=[x_name],
                output=mul2.output,
                approximate="exact",
            )
            absorbed = {div_idx, i, add_idx, mul1_idx, mul2_idx}
            if any(idx in consumed for idx in absorbed):
                continue
            folded[i] = gelu
            consumed |= absorbed
            continue

        # Tanh-approximate GELU: anchor on UnaryOpLayer with op=="Tanh"
        # Skip — full pattern is complex and rare in our target models;
        # leave as a v1.46+ extension. Erf-form is the headline.

    if not folded:
        return layers
    new_layers: list = []
    for i, layer in enumerate(layers):
        if i in folded:
            new_layers.append(folded[i])
        elif i in consumed:
            continue
        else:
            new_layers.append(layer)
    return new_layers


def _fuse_conv_relu(layers: list) -> list:
    """v1.45 pass 4: fold a ConvLayer + adjacent ReluLayer (or
    ClipLayer with min=0) into the ConvLayer, setting `fused_relu`
    or `fused_clip_max`. Drops the activation layer.

    Requires:
      - The activation immediately follows the Conv in the layer list.
      - Activation's input is exactly the Conv's output.
      - The Conv's output isn't consumed by any other layer (otherwise
        fusing changes semantics).
    """
    if not layers:
        return layers
    # Build consumer map to verify single-consumer.
    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    consumed_act_idxs: set = set()
    for i in range(len(layers) - 1):
        conv = layers[i]
        act = layers[i + 1]
        if not isinstance(conv, ConvLayer):
            continue
        if conv.fused_relu or conv.fused_clip_max is not None:
            continue
        # Single consumer of conv.output must be `act`
        consumers = input_to_idxs.get(conv.output, [])
        if consumers != [i + 1]:
            continue
        # ReLU
        if isinstance(act, ReluLayer) and act.inputs and act.inputs[0] == conv.output:
            conv.fused_relu = True
            conv.output = act.output  # the conv now produces what the act used to produce
            consumed_act_idxs.add(i + 1)
            continue
        # Clip with min=0 (covers ReLU and ReLU6)
        if isinstance(act, ClipLayer) and act.inputs and act.inputs[0] == conv.output:
            mn = act.min_val if act.min_val is not None else float("-inf")
            mx = act.max_val if act.max_val is not None else float("inf")
            if mn == 0.0:
                conv.fused_relu = True
                if mx != float("inf"):
                    conv.fused_clip_max = float(mx)
                conv.output = act.output
                consumed_act_idxs.add(i + 1)
                continue

    if not consumed_act_idxs:
        return layers
    return [layer for i, layer in enumerate(layers) if i not in consumed_act_idxs]


def _eliminate_redundant_transposes(layers: list) -> list:
    """v1.45 pass 5: remove Transpose ops that are no-ops or that
    cancel an immediate predecessor.

    Cases handled:
      a) TransposeLayer with `perm == [0, 1, ..., n-1]` (identity perm).
         Drop; rewire downstream consumers from this layer's output
         back to its input.
      b) Adjacent TransposeLayer pair where perm2 ∘ perm1 == identity.
         Drop both; rewire.

    Conservative: only fires when downstream consumers can be cleanly
    rewired by name substitution (no shape inference required).
    """
    if not layers:
        return layers

    # Helper: rewire all downstream `inputs` from old_name -> new_name.
    def _rewire(old_name: str, new_name: str):
        for layer in layers:
            ins = getattr(layer, "inputs", None)
            if not ins:
                continue
            layer.inputs = [new_name if x == old_name else x for x in ins]

    consumed: set = set()
    # Pass a: identity perm
    for i, layer in enumerate(layers):
        if i in consumed:
            continue
        if isinstance(layer, TransposeLayer) and layer.perm and layer.inputs:
            n = len(layer.perm)
            if list(layer.perm) == list(range(n)):
                _rewire(layer.output, layer.inputs[0])
                consumed.add(i)

    # Pass b: cancelling pairs (transpose i+1 of transpose i with no
    # other consumer of transpose i's output)
    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        if i in consumed:
            continue
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    for i, layer in enumerate(layers):
        if i in consumed or not isinstance(layer, TransposeLayer):
            continue
        consumers = input_to_idxs.get(layer.output, [])
        if len(consumers) != 1:
            continue
        j = consumers[0]
        if j in consumed:
            continue
        nxt = layers[j]
        if not isinstance(nxt, TransposeLayer):
            continue
        if not (layer.perm and nxt.perm and len(layer.perm) == len(nxt.perm)):
            continue
        # Compose: composed[k] = layer.perm[nxt.perm[k]]
        composed = [layer.perm[k] for k in nxt.perm]
        if composed == list(range(len(composed))):
            _rewire(nxt.output, layer.inputs[0])
            consumed.add(i)
            consumed.add(j)

    if not consumed:
        return layers
    return [layer for i, layer in enumerate(layers) if i not in consumed]


def _eliminate_identity_reshapes(layers: list) -> list:
    """v1.45 pass 6: drop ReshapeLayer when the target shape is
    statically known and equals the producer's known output shape.

    Conservative: parser doesn't propagate shapes through every op,
    so this only fires when we can determine the input shape from
    the producing layer's static output (e.g. a previous Reshape
    with a concrete target shape, or an initializer).
    """
    if not layers:
        return layers
    # Build a partial known-shape map: input_name -> tuple of dims.
    output_shape: dict = {}
    for layer in layers:
        if isinstance(layer, ReshapeLayer):
            ts = tuple(int(s) for s in layer.target_shape)
            if -1 not in ts and 0 not in ts and ts:
                output_shape[layer.output] = ts

    consumed: set = set()
    def _rewire(old_name: str, new_name: str):
        for layer in layers:
            ins = getattr(layer, "inputs", None)
            if not ins:
                continue
            layer.inputs = [new_name if x == old_name else x for x in ins]

    for i, layer in enumerate(layers):
        if not isinstance(layer, ReshapeLayer):
            continue
        if not layer.inputs:
            continue
        in_shape = output_shape.get(layer.inputs[0])
        if in_shape is None:
            continue
        ts = tuple(int(s) for s in layer.target_shape)
        if -1 in ts or 0 in ts:
            continue
        if ts == in_shape:
            _rewire(layer.output, layer.inputs[0])
            consumed.add(i)

    if not consumed:
        return layers
    return [layer for i, layer in enumerate(layers) if i not in consumed]


# v1.65 Day 6: parser-side per-PE budget check.
# Duplicates the formula from cnn_emitter._pick_width_fused_mlp to
# avoid a circular import (cnn_emitter already imports FusedMlpLayer
# from this module). Constants must stay in sync.
_FUSED_MLP_PARSE_WIDTHS = (2, 4, 8, 16, 32, 64, 128)
_FUSED_MLP_PARSE_BUDGET_BYTES = 47 * 1024

# v1.65 Day 16: 2D-grid budget guard. Mirrors cnn_emitter._pick_grid_fused_mlp_2d.
_FUSED_MLP_2D_PARSE_GRIDS = (
    (4, 4), (4, 8), (8, 4), (8, 8),
    (8, 16), (16, 8), (16, 16),
    (16, 32), (32, 16), (32, 32),
    (32, 48), (48, 32), (32, 64), (64, 32),
)
_FUSED_MLP_2D_PARSE_BUDGET_BYTES = 40 * 1024


def _fused_mlp_2d_shape_fits(in_dim: int, inter_dim: int, out_dim: int,
                              B: int = 16) -> bool:
    """True if the (in, inter, out) shape fits the 2D-grid fused MLP
    kernel at SOME feasible (P_row, P_col). Mirrors the emit-side
    picker in cnn_emitter._pick_grid_fused_mlp_2d.

    Requires in_dim == out_dim (round-trip FFN, the standard pattern).
    """
    if in_dim != out_dim:
        return False
    for P_row, P_col in _FUSED_MLP_2D_PARSE_GRIDS:
        if in_dim % P_row or inter_dim % P_col:
            continue
        H_per = in_dim    // P_row
        I_per = inter_dim // P_col
        if H_per % 2 or I_per % 2:
            continue
        per_pe = (
            4 * H_per * I_per
            + 2 * (H_per + I_per)
            + 2 * B * H_per
            + 2 * B * (H_per + I_per)
            + 8 * B * (H_per + I_per)
        )
        if per_pe <= _FUSED_MLP_2D_PARSE_BUDGET_BYTES:
            return True
    return False


def _fused_mlp_shape_fits(in_dim: int, inter_dim: int, out_dim: int,
                          allow_2d: bool = False, B_2d: int = 16) -> bool:
    """True if the (in, inter, out) shape can fit the multi-PE fused
    MLP kernel at SOME feasible width or 2D grid. Mirrors the emit-side
    pickers in cnn_emitter._pick_width_fused_mlp (1D) and
    _pick_grid_fused_mlp_2d (2D, when allow_2d=True).

    Used by _detect_mlp_pattern to refuse folding shapes that would
    cause emit-time crashes (e.g. DistilBERT FFN at H=768 I=3072
    won't fit 1D but DOES fit 2D at 32x32 grid).
    """
    for w in _FUSED_MLP_PARSE_WIDTHS:
        if inter_dim % w or out_dim % w:
            continue
        Mp  = inter_dim // w
        M2p = out_dim   // w
        if Mp % 2 or M2p % 2:
            continue
        per_pe = 2 * (
            Mp * in_dim + Mp +
            M2p * inter_dim + M2p +
            in_dim + Mp + inter_dim + M2p
        )
        if per_pe <= _FUSED_MLP_PARSE_BUDGET_BYTES:
            return True
    if allow_2d and _fused_mlp_2d_shape_fits(in_dim, inter_dim, out_dim, B_2d):
        return True
    return False


def _coalesce_gemm_add_bias(layers: list) -> list:
    """v1.65 Day 18 #1c Phase 1b: fold Gemm(bias=0) + Add(const) into
    Gemm(bias=const).

    DistilBERT/BERT/GPT ONNX exports split nn.Linear into a separate
    MatMul + Add(bias) instead of a single Gemm with the bias inline.
    This pre-pass coalesces them so the downstream _detect_mlp_pattern
    fold sees the canonical (Gemm-activation-Gemm) shape rather than
    (Gemm, Add, activation, Gemm, Add).

    Requires:
      - GemmLayer with bias all-zeros (the Gemm came from a bias-less
        MatMul ONNX node)
      - Immediately followed by BinaryOpLayer(op="Add") whose
        const_value matches the Gemm's out_dim
      - Add.inputs[0] == Gemm.output  (single-consumer; Gemm output
        isn't read anywhere else)
    """
    if not layers:
        return layers
    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    consumed: set = set()
    for i in range(len(layers) - 1):
        if i in consumed or (i + 1) in consumed:
            continue
        gemm = layers[i]
        add  = layers[i + 1]
        if not isinstance(gemm, GemmLayer):
            continue
        if not isinstance(add, BinaryOpLayer) or add.op != "Add":
            continue
        # The Add must have a constant bias matching Gemm.out_dim
        if add.const_value is None:
            continue
        cv = np.asarray(add.const_value).reshape(-1)
        if cv.size != int(gemm.out_dim):
            continue
        # Gemm's existing bias must be effectively zero (otherwise
        # we'd double-add). All-zeros is the signature of a MatMul
        # parsed as Gemm with no bias.
        if not np.allclose(gemm.bias, 0.0):
            continue
        # Single-consumer guard
        if input_to_idxs.get(gemm.output, []) != [i + 1]:
            continue
        if not add.inputs or add.inputs[0] != gemm.output:
            continue
        # Coalesce
        gemm.bias = cv.astype(np.float32, copy=True)
        gemm.output = add.output
        consumed.add(i + 1)

    if not consumed:
        return layers
    return [layer for i, layer in enumerate(layers) if i not in consumed]


def _detect_mlp_pattern(layers: list, allow_2d: bool = False,
                         B_2d: int = 16, allow_gelu: bool = False) -> list:
    """v1.65 Day 3: fold the canonical Gemm -> ReLU -> Gemm subgraph
    into a single FusedMlpLayer.

    Requires three consecutive layers (in index order) where:
      - layers[i]   is GemmLayer
      - layers[i+1] is ReluLayer with input == Gemm1.output
      - layers[i+2] is GemmLayer with input == Relu.output
      - Gemm1.out_dim == Gemm2.in_dim   (intermediate dim consistent)
      - Gemm1.output has Relu as its ONLY consumer
      - Relu.output  has Gemm2 as its ONLY consumer
        (otherwise fusing changes semantics — the intermediate y1 or
        ReLU result is read elsewhere in the graph)

    The fold leaves out_dim unconstrained: round-trip (DistilBERT-style
    in==out) and asymmetric (in != out) FFN blocks both qualify. The
    emit time decides whether the shape fits the fused MLP kernel; if
    not, the fold can be undone via a post-emit unfold pass (future).
    """
    if not layers:
        return layers

    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    consumed: set = set()
    folded: dict = {}     # gemm1_idx -> FusedMlpLayer
    for i in range(len(layers) - 2):
        if i in consumed or (i + 1) in consumed or (i + 2) in consumed:
            continue
        g1 = layers[i]
        act = layers[i + 1]
        g2 = layers[i + 2]
        if not isinstance(g1, GemmLayer):
            continue
        # v1.65 Day 18 #1c: also catch GELU as the activation. This
        # is the standard transformer FFN pattern (DistilBERT, BERT,
        # GPT-2 use GELU; only some older / vision models use ReLU).
        activation_name: str = "relu"
        if isinstance(act, ReluLayer):
            activation_name = "relu"
        elif allow_gelu and isinstance(act, GeluLayer):
            activation_name = "gelu"
        else:
            continue
        if not isinstance(g2, GemmLayer):
            continue
        # Topology
        if not act.inputs or act.inputs[0] != g1.output:
            continue
        if not g2.inputs or g2.inputs[0] != act.output:
            continue
        # Shape match for the intermediate dim
        if g1.out_dim != g2.in_dim:
            continue
        # v1.65 Day 6: budget guard. Don't fold shapes that won't fit
        # the fused-MLP kernel — emit would crash at _pick_width_fused_mlp
        # OverflowError otherwise. DistilBERT FFN (H=768 I=3072) hits
        # this; leave it as Gemm-ReLU-Gemm so it goes through the
        # regular SUMMA / batched paths instead.
        if not _fused_mlp_shape_fits(int(g1.in_dim), int(g1.out_dim), int(g2.out_dim),
                                       allow_2d=allow_2d, B_2d=B_2d):
            continue
        # Single-consumer constraint on the intermediate buffers —
        # otherwise fusing breaks semantics (y1 or ReLU result is
        # read elsewhere).
        if input_to_idxs.get(g1.output, []) != [i + 1]:
            continue
        if input_to_idxs.get(act.output, []) != [i + 2]:
            continue
        fused = FusedMlpLayer(
            name=f"fused_mlp_{g2.name}",
            in_dim=int(g1.in_dim),
            inter_dim=int(g1.out_dim),
            out_dim=int(g2.out_dim),
            activation=activation_name,
            W1=np.asarray(g1.weight, dtype=np.float32),
            b1=np.asarray(g1.bias,   dtype=np.float32),
            W2=np.asarray(g2.weight, dtype=np.float32),
            b2=np.asarray(g2.bias,   dtype=np.float32),
            inputs=list(g1.inputs),
            output=g2.output,
        )
        folded[i] = fused
        consumed |= {i, i + 1, i + 2}

    if not folded:
        return layers
    new_layers: list = []
    for i, layer in enumerate(layers):
        if i in folded:
            new_layers.append(folded[i])
        elif i in consumed:
            continue
        else:
            new_layers.append(layer)
    return new_layers


def _detect_ln_add_pattern(layers: list) -> list:
    """v1.65 Day 11: fold ResidualAdd -> LayerNorm into FusedLnAddLayer.

    Requires two consecutive layers (in index order) where:
      - layers[i]   is ResidualAddLayer
      - layers[i+1] is LayerNormLayer with input == Add.output
      - Add.output has LN as its ONLY consumer (otherwise fusing
        changes semantics — the residual sum is read elsewhere).

    Both Add inputs are activations (the parser already promotes
    constant-Add into BinaryOpLayer; ResidualAdd is the activation+
    activation case). gamma/beta come from the LN.

    OPT-IN: callers pass detect_fused_ln_add=True. Emit-side has no
    unfold pass; folding without the matching CLI flag would route
    through the regular sequential path (which is fine), but we keep
    the fold opt-in to make IR-level layer counts stable for tests.
    """
    if not layers:
        return layers

    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    consumed: set = set()
    folded: dict = {}
    for i in range(len(layers) - 1):
        if i in consumed or (i + 1) in consumed:
            continue
        add = layers[i]
        ln  = layers[i + 1]
        if not isinstance(add, ResidualAddLayer):
            continue
        if not isinstance(ln, LayerNormLayer):
            continue
        if not ln.inputs or ln.inputs[0] != add.output:
            continue
        # Single-consumer constraint: Add output goes only to LN.
        if input_to_idxs.get(add.output, []) != [i + 1]:
            continue
        # axis=-1 is the only shape the kernel supports.
        if ln.axis not in (-1, len(ln.weight.shape) - 1):
            continue
        fused = FusedLnAddLayer(
            name=f"fused_ln_add_{ln.name}",
            epsilon=float(ln.epsilon),
            weight=np.asarray(ln.weight, dtype=np.float32),
            bias=np.asarray(ln.bias, dtype=np.float32),
            inputs=list(add.inputs),
            output=ln.output,
        )
        folded[i] = fused
        consumed |= {i, i + 1}

    if not folded:
        return layers
    new_layers: list = []
    for i, layer in enumerate(layers):
        if i in folded:
            new_layers.append(folded[i])
        elif i in consumed:
            continue
        else:
            new_layers.append(layer)
    return new_layers


def _fold_attention_pattern(layers: list) -> list:
    """v1.44: detect attention subgraphs (with possible Reshape/Transpose
    in between) and fold into a single FusedAttentionLayer.

    Anchors on Softmax. From each Softmax, walks BACKWARD through
    "absorbable" view+scale ops to find the first MatMul, and FORWARD
    through view ops to find the second MatMul. If both found, the
    chain (MatMul -> [Mul/Div by const] -> [Reshape/Transpose...] ->
    Softmax -> [Reshape/Transpose...] -> MatMul) collapses into one
    FusedAttentionLayer.

    Absorbable ops:
      - ReshapeLayer, TransposeLayer (shape-only; runtime dispatcher
        handles batch flatten + axis order via existing logic)
      - BinaryOpLayer with op in ("Div", "Mul") and a const scalar
        (becomes the kernel's `scale` param)

    NOT yet absorbed (v1.45+):
      - Attention masks (BinaryOp Add of -inf for masked positions).
        Models with masks will fall back to the un-fused MatMul/
        Softmax/MatMul handlers because the chain breaks.

    Direct-consecutive chains (v1.43 case) still match — they're a
    degenerate subset of the v1.44 walks.
    """
    output_to_idx: dict = {}
    for i, layer in enumerate(layers):
        out = getattr(layer, "output", None)
        if out:
            output_to_idx[out] = i

    input_to_idxs: dict = {}
    for i, layer in enumerate(layers):
        for inp in getattr(layer, "inputs", []) or []:
            input_to_idxs.setdefault(inp, []).append(i)

    SHAPE_TYPES = (ReshapeLayer, TransposeLayer)

    def _walk_backward_to_matmul(softmax_layer):
        """Walk back from softmax.inputs[0] through SHAPE_TYPES and
        scale BinaryOpLayers. Return (matmul_layer, scale, absorbed_idxs)
        or (None, 1.0, []) on failure.
        """
        absorbed: list[int] = []
        scale = 1.0
        cur = softmax_layer.inputs[0] if softmax_layer.inputs else None
        if cur is None:
            return None, 1.0, []
        for _ in range(8):  # bounded walk
            prod_idx = output_to_idx.get(cur)
            if prod_idx is None:
                return None, scale, absorbed
            prod = layers[prod_idx]
            if isinstance(prod, MatMulLayer):
                return prod, scale, absorbed
            if isinstance(prod, SHAPE_TYPES):
                absorbed.append(prod_idx)
                cur = prod.inputs[0] if prod.inputs else None
                if cur is None:
                    return None, scale, absorbed
                continue
            if (isinstance(prod, BinaryOpLayer)
                    and getattr(prod, "op", None) in ("Div", "Mul")
                    and getattr(prod, "const_value", None) is not None):
                try:
                    c = float(np.asarray(prod.const_value).reshape(-1)[0])
                    if prod.op == "Div" and c != 0:
                        scale = scale / c
                    elif prod.op == "Mul":
                        scale = scale * c
                except Exception:
                    pass
                absorbed.append(prod_idx)
                cur = prod.inputs[0] if prod.inputs else None
                if cur is None:
                    return None, scale, absorbed
                continue
            return None, scale, absorbed
        return None, scale, absorbed

    def _walk_forward_to_matmul(softmax_layer):
        """Walk forward from softmax.output through SHAPE_TYPES until
        a MatMul that consumes it as input[0]. Return
        (matmul_layer, absorbed_idxs) or (None, []).
        """
        absorbed: list[int] = []
        cur = softmax_layer.output
        for _ in range(8):
            consumers = input_to_idxs.get(cur, [])
            if len(consumers) != 1:
                return None, absorbed   # branched — give up
            cons_idx = consumers[0]
            cons = layers[cons_idx]
            if isinstance(cons, MatMulLayer) and cons.inputs and cons.inputs[0] == cur:
                return cons, absorbed
            if isinstance(cons, SHAPE_TYPES) and cons.inputs and cons.inputs[0] == cur:
                absorbed.append(cons_idx)
                cur = cons.output
                continue
            return None, absorbed
        return None, absorbed

    folded: dict = {}     # softmax_idx -> (FusedAttentionLayer, absorbed_idx_set)
    consumed: set = set()  # idxs to remove from the layer list
    for i, layer in enumerate(layers):
        if not isinstance(layer, SoftmaxLayer):
            continue
        if i in consumed:
            continue
        mm1, scale, back_absorbed = _walk_backward_to_matmul(layer)
        if mm1 is None:
            continue
        mm2, fwd_absorbed = _walk_forward_to_matmul(layer)
        if mm2 is None:
            continue
        # Collect all indices that get folded
        mm1_idx = output_to_idx[mm1.output]
        mm2_idx = output_to_idx[mm2.output]
        all_absorbed = set(back_absorbed) | set(fwd_absorbed) | {mm1_idx, mm2_idx, i}
        if any(idx in consumed for idx in all_absorbed):
            # Overlap with a previous fold — skip
            continue
        if (len(mm1.inputs) < 2) or (len(mm2.inputs) < 2):
            continue
        fused = FusedAttentionLayer(
            name=f"fused_attn_{mm2.name}",
            inputs=[mm1.inputs[0], mm1.inputs[1], mm2.inputs[1]],
            output=mm2.output,
            scale=float(scale),
        )
        folded[i] = fused
        consumed |= all_absorbed

    if not folded:
        return layers
    # Rebuild list: emit each layer in original order, but replace
    # the softmax position with the fused layer and skip all other
    # absorbed indices.
    new_layers: list = []
    for i, layer in enumerate(layers):
        if i in folded:
            new_layers.append(folded[i])
        elif i in consumed:
            continue
        else:
            new_layers.append(layer)
    return new_layers


def parse(onnx_path: str | Path, detect_fused_mlp: bool = False,
          detect_fused_ln_add: bool = False,
          fused_mlp_allow_2d: bool = False,
          fused_mlp_2d_batch: int = 16,
          fused_mlp_allow_gelu: bool = False) -> ParsedModel:
    """Load an ONNX file and return the IR. Folds standard patterns:

      Conv   followed by Add(initializer)   -> ConvLayer with bias
      MatMul followed by Add(initializer)   -> GemmLayer with W=rhs.T, b=add
      Reshape with initializer data input   -> compile-time fold (used for
                                               weight prep)
    """
    model = onnx.load(str(onnx_path))
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as e:
        # ORT graph optimization can introduce ops above the declared
        # opset (e.g. LayerNormalization in an opset-11 model). The
        # ops still execute correctly via ORT; we just need to parse.
        print(f"warning: onnx.checker says: {e!s}".split("\n", 1)[0])
    inits = _initializers(model)
    inits_extended = _resolve_reshapes(model.graph, inits)

    # Hoist Constant nodes into the initializer dict so downstream Div/
    # Mul/Reshape consumers can treat them as static. Attention's
    # 1/sqrt(d) scaling exports as a Constant -> Div pair; this turns
    # the Constant into an "initializer" that Div can fold against.
    # Also follow `Identity(initializer) -> alias` chains: PyTorch's
    # ONNX export sometimes deduplicates parameters across modules
    # (e.g. ln2.weight aliased to ln1.weight via Identity).
    progress = True
    while progress:
        progress = False
        for n in model.graph.node:
            if len(n.output) != 1:
                continue
            out = n.output[0]
            if out in inits_extended:
                continue
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value" and a.t.dims is not None:
                        inits_extended[out] = numpy_helper.to_array(a.t); progress = True; break
                    if a.name == "value_float":
                        inits_extended[out] = np.asarray(a.f, dtype=np.float32); progress = True; break
                    if a.name == "value_int":
                        inits_extended[out] = np.asarray(a.i, dtype=np.int64); progress = True; break
            elif n.op_type == "Identity" and len(n.input) == 1 and n.input[0] in inits_extended:
                inits_extended[out] = inits_extended[n.input[0]]
                progress = True

    # Track 4D activation shapes for SAME_UPPER pad inference.
    shapes: dict[str, tuple[int, ...]] = {}
    for inp in model.graph.input:
        shapes[inp.name] = tuple(d.dim_value or 1 for d in inp.type.tensor_type.shape.dim)
    for name, arr in inits_extended.items():
        shapes[name] = tuple(arr.shape)

    nodes = list(model.graph.node)
    layers: list[Layer] = []
    skip_until = -1

    # Map output-tensor-name -> producer node. Used to discriminate
    # shape-compute subgraphs from real activation ops with the same
    # op_type (Gather can be either; Unsqueeze can be either).
    producer_node: dict[str, onnx.NodeProto] = {}
    for n in nodes:
        for out in n.output:
            producer_node[out] = n

    # Forward-propagate "shape_compute" status. A tensor is shape-compute
    # iff it's int64 and only flows through shape-manipulation ops.
    # Seeds: Shape outputs and int64 initializers/Constants.
    shape_compute_outputs: set[str] = set()
    for n in nodes:
        if n.op_type == "Shape":
            shape_compute_outputs.update(n.output)
    for name, arr in inits_extended.items():
        if arr.dtype == np.int64:
            shape_compute_outputs.add(name)

    # Iterate to fixpoint: an op whose inputs are all shape_compute and
    # is itself a shape-manipulating type produces a shape_compute output.
    SHAPE_COMPUTE_OPS = {"Gather", "Unsqueeze", "Concat", "Slice", "Squeeze",
                          "Reshape", "Cast", "Add", "Sub", "Mul", "Div"}
    progress = True
    while progress:
        progress = False
        for n in nodes:
            if n.op_type not in SHAPE_COMPUTE_OPS:
                continue
            if not n.input:
                continue
            if any(o in shape_compute_outputs for o in n.output):
                continue
            if all((inp in shape_compute_outputs) or
                   (inp in inits_extended and inits_extended[inp].dtype == np.int64)
                   for inp in n.input):
                shape_compute_outputs.update(n.output); progress = True

    def _is_shape_compute_node(node: onnx.NodeProto) -> bool:
        return any(o in shape_compute_outputs for o in node.output)

    def _is_shape_compute_input(name: str) -> bool:
        # Used by Concat to discriminate feature vs shape-compute concat.
        return (name in shape_compute_outputs) or (
            name in inits_extended and inits_extended[name].dtype == np.int64
        )

    def _next_op(idx: int) -> tuple[int, onnx.NodeProto] | None:
        if idx + 1 < len(nodes):
            return idx + 1, nodes[idx + 1]
        return None

    # v1.20 Day 3: pattern-detect the decomposed LayerNorm subgraph
    # (Sub/Pow/ReduceMean/Sqrt/Div/Mul/Add) used by HuggingFace
    # transformer exports under opset 11/13. Replaces the 9-node chain
    # with a single LayerNormLayer so on-PE LayerNorm can fuse the
    # whole thing.
    #
    # Canonical pattern, starting at a ReduceMean of x:
    #     [k+0] ReduceMean(x)         -> mean
    #     [k+1] Sub(x, mean)          -> centered
    #     [k+2] Pow(centered, 2)      -> centered_sq
    #     [k+3] ReduceMean(c_sq)      -> var
    #     [k+4] Add(var, eps_const)   -> var_eps
    #     [k+5] Sqrt(var_eps)         -> std
    #     [k+6] Div(centered, std)    -> normalized
    #     [k+7] Mul(normalized, gamma_init) -> scaled
    #     [k+8] Add(scaled, beta_init)      -> output
    layernorm_consumed: set[int] = set()
    layernorm_replacement: dict[int, LayerNormLayer] = {}
    rmsnorm_consumed: set[int] = set()
    rmsnorm_replacement: dict[int, "RmsNormLayer"] = {}

    def _try_detect_layernorm(start: int):
        if start + 8 >= len(nodes):
            return None
        seq = [nodes[start + j] for j in range(9)]
        ops = [n.op_type for n in seq]
        if ops != ["ReduceMean", "Sub", "Pow", "ReduceMean", "Add",
                   "Sqrt", "Div", "Mul", "Add"]:
            return None
        rm0, sub, pow_, rm1, add0, sqrt_, div, mul_, add1 = seq
        x_name = rm0.input[0]
        if sub.input[0] != x_name or sub.input[1] != rm0.output[0]:
            return None
        if pow_.input[0] != sub.output[0]:
            return None
        if rm1.input[0] != pow_.output[0]:
            return None
        if add0.input[0] != rm1.output[0]:
            return None
        if sqrt_.input[0] != add0.output[0]:
            return None
        if div.input[0] != sub.output[0] or div.input[1] != sqrt_.output[0]:
            return None
        if mul_.input[0] != div.output[0]:
            return None
        gamma_name = mul_.input[1]
        if gamma_name not in inits_extended:
            return None
        if add1.input[0] != mul_.output[0]:
            return None
        beta_name = add1.input[1]
        if beta_name not in inits_extended:
            return None
        # epsilon is the second input of add0 — should be a hoisted
        # Constant or initializer scalar.
        eps_name = add0.input[1]
        eps = 1e-5
        if eps_name in inits_extended:
            eps = float(np.asarray(inits_extended[eps_name]).reshape(-1)[0])
        gamma = inits_extended[gamma_name].astype(np.float32, copy=False)
        beta  = inits_extended[beta_name ].astype(np.float32, copy=False)
        return LayerNormLayer(
            name=add1.name or f"layernorm_at_{start}",
            axis=-1, epsilon=float(eps),
            weight=gamma, bias=beta,
            inputs=[x_name],
            output=add1.output[0],
        )

    for k in range(len(nodes)):
        ln = _try_detect_layernorm(k)
        if ln is None:
            continue
        for j in range(9):
            layernorm_consumed.add(k + j)
        layernorm_replacement[k] = ln

    if layernorm_replacement:
        print(f"layernorm fold: detected {len(layernorm_replacement)} LN subgraphs")

    # RMSNorm detection by dataflow rather than node adjacency. ONNX
    # exports often interleave unrelated Cast / shape-compute nodes
    # between the chain links, so positional matching is fragile.
    # Build an output → producing-node-index map once, then for every
    # Pow node check whether its data-flow descendants form the
    # 7-step RMSNorm chain.
    out_to_idx: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for o in node.output:
            out_to_idx[o] = idx

    def _consumers(out_name: str, expected_op: str):
        """Return (idx, node) for every consumer of out_name with the
        given op_type. ONNX doesn't index this so we scan once. Tiny
        graphs only — fine for transformer ranges."""
        hits = []
        for j, n in enumerate(nodes):
            if n.op_type == expected_op and out_name in n.input:
                hits.append((j, n))
        return hits

    def _try_detect_rmsnorm_at(pow_idx: int):
        pow_ = nodes[pow_idx]
        if pow_.op_type != "Pow":
            return None
        x_name = pow_.input[0]
        if pow_.input[1] not in inits_extended:
            return None
        if abs(float(np.asarray(inits_extended[pow_.input[1]]).reshape(-1)[0]) - 2.0) > 1e-6:
            return None
        # Pow → ReduceMean
        rm_hits = _consumers(pow_.output[0], "ReduceMean")
        if len(rm_hits) != 1:
            return None
        rm_idx, rm = rm_hits[0]
        # ReduceMean → Add(eps)
        add_hits = _consumers(rm.output[0], "Add")
        if len(add_hits) != 1:
            return None
        add_idx, add = add_hits[0]
        eps_name = add.input[1] if add.input[0] == rm.output[0] else add.input[0]
        if eps_name not in inits_extended:
            return None
        eps = float(np.asarray(inits_extended[eps_name]).reshape(-1)[0])
        # Add → Sqrt
        sqrt_hits = _consumers(add.output[0], "Sqrt")
        if len(sqrt_hits) != 1:
            return None
        sqrt_idx, sqrt_ = sqrt_hits[0]
        # Sqrt → Div(1.0, sqrt) (const-on-lhs form)
        div_hits = _consumers(sqrt_.output[0], "Div")
        if len(div_hits) != 1:
            return None
        div_idx, div = div_hits[0]
        # Div should have const 1.0 on lhs and our sqrt on rhs
        if div.input[1] != sqrt_.output[0]:
            return None
        if div.input[0] not in inits_extended:
            return None
        if abs(float(np.asarray(inits_extended[div.input[0]]).reshape(-1)[0]) - 1.0) > 1e-6:
            return None
        # Div → Mul(x, inv_rms)
        mul0_hits = _consumers(div.output[0], "Mul")
        if len(mul0_hits) != 1:
            return None
        mul0_idx, mul0 = mul0_hits[0]
        mul0_x = mul0.input[0] if mul0.input[1] == div.output[0] else mul0.input[1]
        if mul0_x != x_name:
            return None
        # Mul0 → Mul(gamma, normalized)
        mul1_hits = _consumers(mul0.output[0], "Mul")
        if len(mul1_hits) != 1:
            return None
        mul1_idx, mul1 = mul1_hits[0]
        gamma_name = mul1.input[0] if mul1.input[1] == mul0.output[0] else mul1.input[1]
        if gamma_name not in inits_extended:
            return None
        gamma = inits_extended[gamma_name].astype(np.float32, copy=False)
        rms = RmsNormLayer(
            name=mul1.name or f"rmsnorm_pow_at_{pow_idx}",
            epsilon=float(eps),
            weight=gamma,
            inputs=[x_name],
            output=mul1.output[0],
        )
        return (rms, [pow_idx, rm_idx, add_idx, sqrt_idx, div_idx, mul0_idx, mul1_idx])

    for k in range(len(nodes)):
        if k in layernorm_consumed or k in rmsnorm_consumed:
            continue
        if nodes[k].op_type != "Pow":
            continue
        result = _try_detect_rmsnorm_at(k)
        if result is None:
            continue
        rms, idx_list = result
        # The Pow may not be the lowest index — record consumed set + use
        # min index as the "anchor" for the replacement so the main loop
        # emits at the right place (before any of the 7 nodes).
        for idx in idx_list:
            rmsnorm_consumed.add(idx)
        anchor = min(idx_list)
        rmsnorm_replacement[anchor] = rms

    if rmsnorm_replacement:
        print(f"rmsnorm fold: detected {len(rmsnorm_replacement)} RMSNorm subgraphs")

    for i, node in enumerate(nodes):
        if i <= skip_until:
            continue
        if i in layernorm_consumed:
            ln_layer = layernorm_replacement.get(i)
            if ln_layer is not None:
                layers.append(ln_layer)
                shapes[ln_layer.output] = shapes.get(ln_layer.inputs[0], ())
            # All 9 nodes of the subgraph are consumed; this loop iter
            # may be the start (where we emit) or one of the inner ones
            # (where we just skip).
            continue
        if i in rmsnorm_consumed:
            rms_layer = rmsnorm_replacement.get(i)
            if rms_layer is not None:
                layers.append(rms_layer)
                shapes[rms_layer.output] = shapes.get(rms_layer.inputs[0], ())
            continue

        if node.op_type == "Conv":
            # Lookahead: consume an optional Add(initializer) for the bias
            # and an optional BatchNormalization. The fused output's shape
            # is identical to the Conv's, so downstream lookups still work.
            bias_override = None
            last_consumed_output = node.output[0]
            cursor = i
            nxt = _next_op(cursor)
            if nxt is not None:
                ni, nn = nxt
                if (nn.op_type == "Add"
                        and nn.input[0] == node.output[0]
                        and nn.input[1] in inits_extended):
                    bias_override = inits_extended[nn.input[1]]
                    cursor = ni
                    last_consumed_output = nn.output[0]

            layer = _parse_conv(node, inits_extended, shapes, bias_override=bias_override)

            # Now check for BatchNormalization right after.
            nxt = _next_op(cursor)
            if nxt is not None:
                ni, nn = nxt
                if (nn.op_type == "BatchNormalization"
                        and nn.input[0] == last_consumed_output):
                    W_folded, b_folded = _fold_batchnorm_into_conv(
                        layer.weight, layer.bias, nn, inits_extended,
                    )
                    layer.weight = W_folded
                    layer.bias = b_folded
                    cursor = ni
                    last_consumed_output = nn.output[0]

            # The fused layer reads from the Conv's data input and writes
            # to whichever node ended the fusion chain (Conv / Add / BN).
            layer.inputs = [node.input[0]]
            layer.output = last_consumed_output

            skip_until = cursor
            layers.append(layer)

            in_shape = shapes.get(node.input[0])
            if in_shape and len(in_shape) == 4:
                in_h, in_w = in_shape[2], in_shape[3]
                out_h, out_w = layer.output_spatial(in_h, in_w)
                out_shape = (in_shape[0], layer.out_channels, out_h, out_w)
                shapes[node.output[0]] = out_shape
                shapes[last_consumed_output] = out_shape

        elif node.op_type == "MatMul":
            # Two flavors: weighted MatMul (rhs is an initializer — fuses
            # into Gemm) vs dynamic MatMul (both inputs are activations —
            # attention's Q@K.T and Attn@V).
            if node.input[1] not in inits_extended:
                layer = MatMulLayer(
                    name=node.name or "matmul",
                    inputs=[node.input[0], node.input[1]],
                    output=node.output[0],
                )
                layers.append(layer)
                # Output shape: leading dims of A + last dim of B.
                shape_a = shapes.get(node.input[0])
                shape_b = shapes.get(node.input[1])
                if shape_a and shape_b and len(shape_a) >= 2 and len(shape_b) >= 2:
                    shapes[node.output[0]] = tuple(list(shape_a[:-1]) + [shape_b[-1]])
            else:
                add_node: onnx.NodeProto | None = None
                nxt = _next_op(i)
                if nxt is not None:
                    ni, nn = nxt
                    if (nn.op_type == "Add"
                            and nn.input[0] == node.output[0]
                            and nn.input[1] in inits_extended):
                        add_node = nn
                        skip_until = ni
                layer = _parse_matmul_with_add(node, add_node, inits_extended)
                layer.inputs = [node.input[0]]
                layer.output = add_node.output[0] if add_node is not None else node.output[0]
                layers.append(layer)
                shapes[node.output[0]] = (1, layer.out_dim)
                if add_node is not None:
                    shapes[add_node.output[0]] = (1, layer.out_dim)

        elif node.op_type == "Gemm":
            layer = _parse_gemm(node, inits_extended)
            layer.inputs = [node.input[0]]
            layer.output = node.output[0]
            layers.append(layer)

        elif node.op_type == "Relu":
            layer = ReluLayer(name=node.name or "relu",
                              inputs=[node.input[0]], output=node.output[0])
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "MaxPool":
            layer = _parse_maxpool(node)
            layer.inputs = [node.input[0]]
            layer.output = node.output[0]
            layers.append(layer)
            in_shape = shapes.get(node.input[0])
            if in_shape and len(in_shape) == 4:
                in_h, in_w = in_shape[2], in_shape[3]
                out_h = (in_h + 2 * layer.pad_h - layer.kernel_h) // layer.stride_h + 1
                out_w = (in_w + 2 * layer.pad_w - layer.kernel_w) // layer.stride_w + 1
                shapes[node.output[0]] = (in_shape[0], in_shape[1], out_h, out_w)

        elif node.op_type == "AveragePool":
            kh, kw = _attr_ints(node, "kernel_shape")
            sh, sw = _attr_ints(node, "strides", (1, 1))
            pads = _attr_ints(node, "pads", (0, 0, 0, 0))
            ph, pw = (pads[0], pads[1]) if len(pads) == 4 else (0, 0)
            count_include_pad = bool(_attr_int(node, "count_include_pad", 0))
            layer = AvgPoolLayer(
                name=node.name or "avgpool",
                kernel_h=int(kh), kernel_w=int(kw),
                stride_h=int(sh), stride_w=int(sw),
                pad_h=int(ph),    pad_w=int(pw),
                count_include_pad=count_include_pad,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            in_shape = shapes.get(node.input[0])
            if in_shape and len(in_shape) == 4:
                in_h, in_w = in_shape[2], in_shape[3]
                out_h = (in_h + 2 * layer.pad_h - layer.kernel_h) // layer.stride_h + 1
                out_w = (in_w + 2 * layer.pad_w - layer.kernel_w) // layer.stride_w + 1
                shapes[node.output[0]] = (in_shape[0], in_shape[1], out_h, out_w)

        elif node.op_type == "GlobalAveragePool":
            in_shape = shapes.get(node.input[0])
            if in_shape is None or len(in_shape) != 4:
                raise UnsupportedOpError(
                    f"GlobalAveragePool '{node.name}' input shape {in_shape} not 4D — "
                    f"shape inference broke; check the model in Netron"
                )
            in_h, in_w = in_shape[2], in_shape[3]
            layer = AvgPoolLayer(
                name=node.name or "global_avgpool",
                kernel_h=int(in_h), kernel_w=int(in_w),
                stride_h=int(in_h), stride_w=int(in_w),
                pad_h=0, pad_w=0,
                count_include_pad=False,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = (in_shape[0], in_shape[1], 1, 1)

        elif node.op_type == "Softmax":
            axis = _attr_int(node, "axis", -1)
            layer = SoftmaxLayer(
                name=node.name or "softmax",
                axis=int(axis),
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "Clip":
            # opset 11+: min/max as initializer inputs (idx 1, 2)
            # older: min/max as float attributes
            min_val = float("-inf")
            max_val = float("inf")
            if len(node.input) >= 2 and node.input[1] in inits_extended:
                min_val = float(np.asarray(inits_extended[node.input[1]]).item())
            if len(node.input) >= 3 and node.input[2] in inits_extended:
                max_val = float(np.asarray(inits_extended[node.input[2]]).item())
            for a in node.attribute:
                if a.name == "min": min_val = float(a.f)
                if a.name == "max": max_val = float(a.f)
            layer = ClipLayer(
                name=node.name or "clip",
                min_val=min_val, max_val=max_val,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "Constant":
            # Hoisted into inits_extended in the pre-pass; nothing to emit.
            continue

        elif node.op_type == "Range":
            # Three scalar inputs: start, limit, delta. Always emit;
            # orchestrator reads scalars from activations and calls
            # np.arange.
            layer = RangeLayer(
                name=node.name or "range",
                inputs=list(node.input), output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "ConstantOfShape":
            fill_value = 0.0
            fill_dtype = 1
            for a in node.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    fill_value = float(arr.flat[0]) if arr.size > 0 else 0.0
                    fill_dtype = int(a.t.data_type)
            layer = ConstantOfShapeLayer(
                name=node.name or "constantofshape",
                fill_value=fill_value, fill_dtype=fill_dtype,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Shape":
            # Emit as a runtime layer — `output = np.array(input.shape, int64)`.
            # Used when seq_len/batch is dynamic. Static models that pre-fold
            # via onnxsim never reach this branch (no Shape nodes survive).
            layer = ShapeLayer(
                name=node.name or "shape",
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Unsqueeze":
            # Always emit. Works on float activations (attention masks)
            # and on int64 shape vectors (runtime shape compute) — the
            # orchestrator just calls np.expand_dims either way.
            axes: list[int] = []
            for a in node.attribute:
                if a.name == "axes":
                    axes = list(a.ints)
            if not axes and len(node.input) >= 2 and node.input[1] in inits_extended:
                axes = [int(v) for v in np.asarray(inits_extended[node.input[1]]).reshape(-1)]
            layer = UnsqueezeLayer(
                name=node.name or "unsqueeze",
                axes=list(axes),
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Gather":
            axis = _attr_int(node, "axis", 0)
            data_n, idx_n = node.input[0], node.input[1]
            if data_n in inits_extended:
                # Embedding lookup: data is a weight, indices are an activation.
                weight = inits_extended[data_n].astype(np.float32, copy=False)
                layer = GatherLayer(
                    name=node.name or "gather",
                    axis=int(axis), weight=weight,
                    inputs=[idx_n], output=node.output[0],
                )
            elif idx_n in inits_extended:
                # Activation slice: data is an activation, indices are
                # a known constant (ViT's CLS-token select).
                indices = inits_extended[idx_n].astype(np.int64, copy=False)
                layer = GatherLayer(
                    name=node.name or "gather",
                    axis=int(axis), indices=indices,
                    inputs=[data_n], output=node.output[0],
                )
            else:
                # Both runtime: shape-vector Gather (e.g. picking dim N
                # of a Shape output). Emit with both as inputs; the
                # orchestrator does np.take at runtime.
                layer = GatherLayer(
                    name=node.name or "gather",
                    axis=int(axis),
                    inputs=[data_n, idx_n], output=node.output[0],
                )
            layers.append(layer)

        elif node.op_type == "Where":
            cond_n, x_n, y_n = node.input[0], node.input[1], node.input[2]
            cond_const = inits_extended.get(cond_n) if cond_n in inits_extended else None
            x_const = inits_extended.get(x_n) if x_n in inits_extended else None
            y_const = inits_extended.get(y_n) if y_n in inits_extended else None
            act_inputs = [n for n in (cond_n, x_n, y_n) if n not in inits_extended]
            layer = WhereLayer(
                name=node.name or "where",
                inputs=act_inputs,
                cond_const=cond_const, x_const=x_const, y_const=y_const,
                output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "ScatterND":
            data_n, idx_n, upd_n = node.input[0], node.input[1], node.input[2]
            d_c = inits_extended.get(data_n)
            i_c = inits_extended.get(idx_n)
            u_c = inits_extended.get(upd_n)
            act_inputs = [n for n in (data_n, idx_n, upd_n) if n not in inits_extended]
            layers.append(ScatterNDLayer(
                name=node.name or "scatternd",
                inputs=act_inputs,
                data_const=d_c, indices_const=i_c, updates_const=u_c,
                output=node.output[0],
            ))

        elif node.op_type == "Greater":
            a_n, b_n = node.input[0], node.input[1]
            a_c = inits_extended.get(a_n)
            b_c = inits_extended.get(b_n)
            act_inputs = [n for n in (a_n, b_n) if n not in inits_extended]
            layers.append(GreaterLayer(
                name=node.name or "greater",
                inputs=act_inputs,
                a_const=a_c, b_const=b_c,
                output=node.output[0],
            ))

        elif node.op_type == "Trilu":
            upper = _attr_int(node, "upper", 1)
            x_n = node.input[0]
            k_const = None
            extra: list[str] = []
            if len(node.input) >= 2:
                k_n = node.input[1]
                if k_n in inits_extended:
                    k_const = inits_extended[k_n]
                else:
                    extra = [k_n]
            layers.append(TriluLayer(
                name=node.name or "trilu",
                inputs=[x_n] + extra,
                upper=upper,
                k_const=k_const,
                output=node.output[0],
            ))

        elif node.op_type == "Expand":
            target_shape = None
            extra: list[str] = []
            if len(node.input) >= 2:
                if node.input[1] in inits_extended:
                    target_shape = [int(v) for v in inits_extended[node.input[1]].reshape(-1)]
                else:
                    extra = [node.input[1]]
            layer = ExpandLayer(
                name=node.name or "expand",
                target_shape=target_shape,
                inputs=[node.input[0]] + extra, output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Slice":
            # opset 10+: starts, ends, axes, steps as inputs. Each may be
            # a constant initializer (static) OR a runtime activation
            # (dynamic-shape models). For each slot, prefer the constant
            # path; if it's runtime, append the input name and emit a
            # marker (-1 placeholder) so the orchestrator knows to read
            # from activations.
            if len(node.input) < 3:
                raise UnsupportedOpError(f"Slice '{node.name}' needs >= 3 inputs (data, starts, ends)")
            extra_inputs: list[str] = []
            def _get_or_runtime(idx: int) -> tuple[list[int], bool]:
                if idx >= len(node.input):
                    return [], False
                n = node.input[idx]
                if n in inits_extended:
                    return [int(v) for v in inits_extended[n].reshape(-1)], False
                extra_inputs.append(n)
                return [], True  # runtime; orchestrator reads from activations
            starts, sr = _get_or_runtime(1)
            ends,   er = _get_or_runtime(2)
            axes,   ar = _get_or_runtime(3)
            steps,  pr = _get_or_runtime(4)
            if not axes and not ar:
                axes = list(range(len(starts) or 1))
            if not steps and not pr:
                steps = [1] * (len(starts) or 1)
            layer = SliceLayer(
                name=node.name or "slice",
                starts=starts, ends=ends, axes=axes, steps=steps,
                inputs=[node.input[0]] + extra_inputs,
                output=node.output[0],
            )
            # Stash which slots are runtime so the orchestrator can map them.
            layer.runtime_slots = (sr, er, ar, pr)  # type: ignore[attr-defined]
            layers.append(layer)

        elif node.op_type in ("Erf", "Sqrt", "Tanh", "Sigmoid", "Neg", "Cos", "Sin"):
            layer = UnaryOpLayer(
                name=node.name or node.op_type.lower(),
                op=node.op_type,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Cast":
            # Always emit. Works on float (model dtype changes) and int64
            # (shape compute, e.g. cast a float to int64 to use as a Slice index).
            to = _attr_int(node, "to", 1)
            layer = CastLayer(
                name=node.name or "cast",
                to=int(to),
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "Squeeze":
            # Always emit (works on int64 shape vectors and on float activations).
            axes: list[int] = []
            for a in node.attribute:
                if a.name == "axes":
                    axes = list(a.ints)
            if not axes and len(node.input) >= 2 and node.input[1] in inits_extended:
                axes = [int(v) for v in inits_extended[node.input[1]].reshape(-1)]
            layer = SqueezeLayer(
                name=node.name or "squeeze",
                axes=list(axes),
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Split":
            axis = _attr_int(node, "axis", 0)
            split_sizes: list[int] = []
            # opset <13: split as attribute; >=13: as input[1]
            for a in node.attribute:
                if a.name == "split":
                    split_sizes = list(a.ints)
            if not split_sizes and len(node.input) >= 2 and node.input[1] in inits_extended:
                split_sizes = [int(v) for v in inits_extended[node.input[1]].reshape(-1)]
            layer = SplitLayer(
                name=node.name or "split",
                axis=int(axis),
                split_sizes=list(split_sizes),
                inputs=[node.input[0]],
                outputs=list(node.output),
                output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Pow":
            exponent = 2.0
            if len(node.input) >= 2 and node.input[1] in inits_extended:
                exponent = float(np.asarray(inits_extended[node.input[1]]).item())
            layer = PowLayer(
                name=node.name or "pow",
                exponent=float(exponent),
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "ReduceMean":
            # opset 18+: axes is an input. opset 11-17: attribute.
            axes: list[int] = []
            for a in node.attribute:
                if a.name == "axes":
                    axes = list(a.ints)
            if not axes and len(node.input) >= 2 and node.input[1] in inits_extended:
                axes = [int(v) for v in inits_extended[node.input[1]].reshape(-1)]
            keepdims = bool(_attr_int(node, "keepdims", 1))
            layer = ReduceMeanLayer(
                name=node.name or "reducemean",
                axes=list(axes), keepdims=keepdims,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Sub":
            in_a, in_b = node.input[0], node.input[1]
            const_value = None
            const_on_lhs = False
            act_inputs = [in_a, in_b]
            if in_b in inits_extended:
                const_value = inits_extended[in_b]; act_inputs = [in_a]
            elif in_a in inits_extended:
                const_value = inits_extended[in_a]; act_inputs = [in_b]; const_on_lhs = True
            layer = SubLayer(
                name=node.name or "sub",
                inputs=act_inputs,
                const_value=const_value, const_on_lhs=const_on_lhs,
                output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Equal":
            in_a, in_b = node.input[0], node.input[1]
            const_value = None
            act_inputs = [in_a, in_b]
            if in_b in inits_extended:
                const_value = inits_extended[in_b]
                act_inputs = [in_a]
            elif in_a in inits_extended:
                const_value = inits_extended[in_a]
                act_inputs = [in_b]
            layer = EqualLayer(
                name=node.name or "equal",
                inputs=act_inputs,
                const_value=const_value,
                output=node.output[0],
            )
            layers.append(layer)

        elif node.op_type == "Concat":
            # Single layer type, two runtime semantics:
            #   - feature concat (SqueezeNet Fire) — inputs are float activations
            #   - shape-compute concat (MobileNet flatten tail, BERT
            #     attention reshape) — inputs are int64 shape vectors
            # numpy.concatenate handles both; the orchestrator doesn't
            # care which.
            axis = _attr_int(node, "axis", 1)
            layer = ConcatLayer(
                name=node.name or "concat",
                axis=int(axis),
                inputs=list(node.input),
                output=node.output[0],
            )
            layers.append(layer)
            in_shapes = [shapes.get(inp) for inp in node.input]
            if all(s is not None and len(s) >= abs(axis) for s in in_shapes):
                out_shape = list(in_shapes[0])
                ax = axis if axis >= 0 else len(out_shape) + axis
                out_shape[ax] = sum(s[ax] for s in in_shapes)
                shapes[node.output[0]] = tuple(out_shape)

        elif node.op_type in ("Dropout", "Identity"):
            # Dropout in inference (training_mode=0) is identity.
            # ONNX Identity copies a tensor under a new name. If the
            # input is an initializer (PyTorch parameter dedup), the
            # alias was already hoisted in the pre-pass — skip the node.
            if node.op_type == "Identity" and node.input[0] in inits_extended:
                continue
            layer = IdentityLayer(
                name=node.name or node.op_type.lower(),
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "Gelu":
            approximate = _attr_string(node, "approximate", "none")
            layer = GeluLayer(
                name=node.name or "gelu",
                approximate=approximate,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "Transpose":
            perm = list(_attr_ints(node, "perm", ()))
            layer = TransposeLayer(
                name=node.name or "transpose",
                perm=perm,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            in_shape = shapes.get(node.input[0])
            if in_shape and perm and len(perm) == len(in_shape):
                shapes[node.output[0]] = tuple(in_shape[p] for p in perm)
            elif in_shape and not perm:
                # Default perm reverses axes
                shapes[node.output[0]] = tuple(reversed(in_shape))

        elif node.op_type in ("Div", "Mul"):
            # If one input is a (now-hoisted) Constant, fold it into
            # the layer as a scalar/tensor const. Otherwise it's a
            # two-activation elementwise op (rare; not yet seen).
            in_a, in_b = node.input[0], node.input[1]
            const_value = None
            if in_a in inits_extended and in_b not in inits_extended:
                # x is the second input; we don't currently support that
                raise UnsupportedOpError(
                    f"{node.op_type} '{node.name}' has constant on lhs — not supported"
                )
            if in_b in inits_extended:
                const_value = inits_extended[in_b]
                op_inputs = [in_a]
            else:
                op_inputs = [in_a, in_b]
            layer = BinaryOpLayer(
                name=node.name or node.op_type.lower(),
                op=node.op_type,
                const_value=const_value,
                inputs=op_inputs, output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(in_a, ())

        elif node.op_type == "LayerNormalization":
            axis = _attr_int(node, "axis", -1)
            epsilon = _attr_float(node, "epsilon", 1e-5)
            # ONNX inputs: X, Scale (gamma), [Bias (beta)]
            scale_n = node.input[1]
            if scale_n not in inits_extended:
                raise UnsupportedOpError(
                    f"LayerNormalization '{node.name}' scale '{scale_n}' not an initializer"
                )
            gamma = inits_extended[scale_n].astype(np.float32, copy=False)
            beta = np.zeros_like(gamma)
            if len(node.input) >= 3 and node.input[2] in inits_extended:
                beta = inits_extended[node.input[2]].astype(np.float32, copy=False)
            layer = LayerNormLayer(
                name=node.name or "layernorm",
                axis=int(axis), epsilon=float(epsilon),
                weight=gamma, bias=beta,
                inputs=[node.input[0]], output=node.output[0],
            )
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type in ("Flatten", "Reshape"):
            if node.op_type == "Reshape" and node.input[0] in inits_extended and node.input[1] in inits_extended:
                continue
            target = None
            extra_inputs: list[str] = []
            if node.op_type == "Reshape" and len(node.input) >= 2:
                if node.input[1] in inits_extended:
                    target = [int(v) for v in inits_extended[node.input[1]].reshape(-1)]
                else:
                    # Runtime target shape — orchestrator reads from activations.
                    extra_inputs = [node.input[1]]
            if extra_inputs or (target is not None and target not in ([-1], [1, -1])):
                layer = ReshapeLayer(
                    name=node.name or "reshape",
                    target_shape=list(target) if target else [],
                    inputs=[node.input[0]] + extra_inputs,
                    output=node.output[0],
                )
            else:
                layer = FlattenLayer(name=node.name or node.op_type.lower(),
                                     inputs=[node.input[0]], output=node.output[0])
            layers.append(layer)
            shapes[node.output[0]] = shapes.get(node.input[0], ())

        elif node.op_type == "Add":
            in_a, in_b = node.input[0], node.input[1]
            # Add(activation, constant) -> BinaryOpLayer with const_value
            # (common after Constant hoisting in transformer GELU
            # subgraphs: Erf+1, etc).
            if in_a in inits_extended or in_b in inits_extended:
                if in_b in inits_extended:
                    const_value = inits_extended[in_b]
                    op_inputs = [in_a]
                else:
                    const_value = inits_extended[in_a]
                    op_inputs = [in_b]
                bin_layer = BinaryOpLayer(
                    name=node.name or "add_const",
                    op="Add",
                    const_value=const_value,
                    inputs=op_inputs, output=node.output[0],
                )
                layers.append(bin_layer)
                shapes[node.output[0]] = shapes.get(op_inputs[0], ())
                continue
            layer = ResidualAddLayer(
                name=node.name or "residual_add",
                inputs=[in_a, in_b],
                output=node.output[0],
            )
            layers.append(layer)
            # Output shape == either input's shape (they must match for Add).
            shape_a = shapes.get(in_a)
            if shape_a is not None:
                shapes[node.output[0]] = shape_a

        elif node.op_type == "BatchNormalization":
            # If we got here, BN didn't immediately follow a Conv we parsed.
            # Standalone BN on activations isn't supported yet — fold path
            # only handles Conv-then-BN.
            raise UnsupportedOpError(
                f"BatchNormalization '{node.name}' isn't immediately after a Conv. "
                f"Standalone BN on activations isn't supported (would need its own "
                f"affine kernel). Verify the model's op order in Netron."
            )
        else:
            # v1.29 graceful degradation: build a stand-alone single-op
            # ONNX containing this node + the initializers it needs and
            # delegate execution to onnxruntime at orchestrator time.
            # Only the activations (= inputs not in inits_extended) need
            # to be supplied at runtime; constants are baked in.
            from onnx import TensorProto, helper, numpy_helper as _np_helper
            act_inputs = [n for n in node.input if n and n not in inits_extended]
            init_inputs = [n for n in node.input if n and n in inits_extended]
            inits_for_node = []
            for n in init_inputs:
                arr = inits_extended[n]
                inits_for_node.append(_np_helper.from_array(np.asarray(arr), n))

            def _np_dtype_to_onnx(dt: np.dtype) -> int:
                m = {
                    np.dtype("float32"): TensorProto.FLOAT,
                    np.dtype("float16"): TensorProto.FLOAT16,
                    np.dtype("float64"): TensorProto.DOUBLE,
                    np.dtype("int64"):   TensorProto.INT64,
                    np.dtype("int32"):   TensorProto.INT32,
                    np.dtype("bool"):    TensorProto.BOOL,
                }
                return m.get(dt, TensorProto.UNDEFINED)

            # Drop shape info entirely (no rank, no dim sizes) so ORT
            # accepts whatever the orchestrator passes — the parser's
            # shape tracker may carry stale rank info that gets stripped
            # at runtime by the CV path. Actual shape comes from the
            # ndarray we feed at sess.run() time.
            def _make_no_shape_value_info(name: str) -> object:
                tt = helper.make_tensor_type_proto(
                    elem_type=TensorProto.FLOAT, shape=None
                )
                return helper.make_value_info(name, tt)

            input_value_infos = [_make_no_shape_value_info(n) for n in act_inputs]
            output_value_infos = [_make_no_shape_value_info(o)
                                  for o in node.output if o]

            sub_graph = helper.make_graph(
                nodes=[node],
                name=f"ort_fallback_{node.name or node.op_type}",
                inputs=input_value_infos,
                outputs=output_value_infos,
                initializer=inits_for_node,
            )
            sub_model = helper.make_model(
                sub_graph,
                opset_imports=list(model.opset_import),
                producer_name="onnx2csl-ort-fallback",
            )
            # Don't validate (some ops have rank-vague inputs); ORT
            # will reject at runtime if it actually can't handle them.
            onnx_bytes = sub_model.SerializeToString()

            layer = OrtFallbackLayer(
                name=node.name or f"ort_fallback_{node.op_type.lower()}",
                op_type=node.op_type,
                inputs=act_inputs,
                outputs=[o for o in node.output if o],
                output=node.output[0] if node.output else "",
                onnx_bytes=onnx_bytes,
            )
            layers.append(layer)
            for o in node.output:
                if o:
                    shapes[o] = ()  # unknown shape; runtime tells us

    if not layers:
        raise ValueError("ONNX graph contains no nodes")

    # v1.43: error message has always said "Gemm/MatMul or Conv" but
    # the check only accepted GemmLayer/ConvLayer. Expand to include
    # MatMulLayer and FusedAttentionLayer so pure-attention test
    # fixtures (and real models with no Gemm in the IR) parse cleanly.
    _COMPUTE_TYPES = (GemmLayer, ConvLayer, MatMulLayer, FusedAttentionLayer)
    first_compute = next(
        (layer for layer in layers if isinstance(layer, _COMPUTE_TYPES)),
        None,
    )
    last_compute = next(
        (layer for layer in reversed(layers) if isinstance(layer, _COMPUTE_TYPES)),
        None,
    )
    if first_compute is None or last_compute is None:
        raise UnsupportedOpError("model needs at least one Gemm/MatMul/Conv/FusedAttention layer")

    if isinstance(first_compute, GemmLayer):
        input_dim = first_compute.in_dim
    else:
        input_shape = []
        for d in model.graph.input[0].type.tensor_type.shape.dim:
            input_shape.append(d.dim_value or 1)
        input_dim = int(np.prod(input_shape[1:])) if len(input_shape) > 1 else 0

    if isinstance(last_compute, GemmLayer):
        output_dim = last_compute.out_dim
    elif isinstance(last_compute, ConvLayer):
        output_dim = last_compute.out_channels
    else:
        # MatMul / FusedAttention — output_dim isn't statically known
        # from the IR; pass 0 (unused for these flavors of model).
        output_dim = 0

    # v1.45 graph-level optimization sequence. Order matters:
    #   1. Constants first — frees later passes from re-deriving;
    #      also feeds attention-fold's scale-factor extraction.
    #   2. Layout cleanup (Transpose/Reshape elimination) before
    #      attention fold so the attention pattern detector sees
    #      a leaner chain.
    #   3. GELU detection on the cleaner IR.
    #   4. Conv+ReLU fusion (cheap, host-side).
    #   5. Attention fold last among the structural passes (depends on
    #      Transpose/Reshape normalization for skip-and-track to fire).
    #   6. DCE at the very end — any pass above might leave
    #      intermediates that nothing consumes.
    model_output_names = [o.name for o in model.graph.output]
    layers = _fold_constants(layers, inits_extended)
    layers = _eliminate_redundant_transposes(layers)
    layers = _eliminate_identity_reshapes(layers)
    layers = _detect_gelu_pattern(layers)
    layers = _fuse_conv_relu(layers)
    layers = _fold_attention_pattern(layers)
    # v1.65 Day 3: Gemm -> ReLU -> Gemm fold is OPT-IN. emit_cnn has
    # no FusedMlpLayer unfold path; folding without --fused-mlp-on-pe
    # breaks downstream Gemm-counting + per-Gemm emit. Day 4 wires the
    # emitter; until then, only callers that explicitly want the fold
    # (i.e. via the CLI flag) pass detect_fused_mlp=True.
    if detect_fused_mlp:
        # v1.65 Day 18 #1c Phase 1b: pre-pass that coalesces
        # MatMul-as-Gemm(bias=0) + Add(constant) into a single Gemm
        # with bias inline. Enables DistilBERT/BERT/GPT FFN folding
        # since those ONNXes export linear-with-bias as two ops.
        layers = _coalesce_gemm_add_bias(layers)
        layers = _detect_mlp_pattern(layers, allow_2d=fused_mlp_allow_2d,
                                       B_2d=fused_mlp_2d_batch,
                                       allow_gelu=fused_mlp_allow_gelu)
    # v1.65 Day 11: Add->LN fold, OPT-IN (same rationale as MLP fold —
    # emit-side has no unfold path, would break tests that count Add /
    # LayerNorm steps individually).
    if detect_fused_ln_add:
        layers = _detect_ln_add_pattern(layers)
    layers = _eliminate_dead_layers(layers, model_output_names)

    return ParsedModel(
        layers=layers,
        input_dim=input_dim,
        output_dim=output_dim,
        _inits_extended=inits_extended,
    )

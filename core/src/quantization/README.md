# SOFIE quantization

The quantization library (`SOFIE_quantization`) turns quantized ONNX graphs (ONNX
`QuantizeLinear`/`DequantizeLinear`, QONNX `Quant`, and native `FLOAT8E4M3FN` / `FLOAT16` / `BFLOAT16`
tensors) into code that runs on integer, float8, fp16 and bf16 codes where it can. It is one workflow: frontends bring
every format to one canonical graph, per-operator handlers decide and lower, and a small pass
manager runs them in order. Every BLAS call in the generated code goes through sofieBLAS.

The library is optional at build time (`-DSOFIE_WITH_QUANTIZATION=OFF` leaves it, the Q/DQ and
QONNX parsers and the quantized tests out); `SOFIE_core` never depends on it.

`SOFIE_QUANT_TRACE=1` prints every workflow event (including why a handler declined) to stderr.

## Layout

Headers are under `core/inc/SOFIE/quantization/<module>/`, sources under
`core/src/quantization/<module>/`.

| Module | Holds | Key types |
|---|---|---|
| `spec/` | The one vocabulary: the grid a tensor lives on and the form it takes; the portable codec; code formats (storage, packing and generated encode/decode per encoding) | `QuantSpec`, `EQuantForm`, `TensorQuantState`, `QuantCodec::*`, `HasKernelCodes` / `IsKernelGrid`, `QuantEncodeExpression` / `QuantDecodeExpression`, `PackCodes` |
| `utils/` | Context-free helpers every module shares: host buffers, axis normalization and per-channel axis resolution, initializer readers, registering folded constants | `ToBuffer`, `NormalizeAxis`, `ResolvePerChannelAxis`, `QuantSpecChannelStride`, `ReadInitializerAsDouble`, `ReadCodes`, `AddFoldedConstant` |
| `frontend/` | Format adapters and the canonical boundary operators they emit | `IQuantFrontend`, `QdqFrontend`, `QonnxFrontend`, `NativeLowPrecisionFrontend`, `ROperator_QuantEncode`, `ROperator_QuantDecode` |
| `graph/` | The only access to `RModel` internals; read-only views; transactional edits | `QuantModelAccess`, `QuantGraphView`, `QuantOpView`, `QuantRewriter` |
| `handlers/` | One handler per operator type, the registry mapping types to handlers | `IQuantOpHandler`, `QuantOpHandlerRegistry`, the family handlers |
| `lowered/` | The operators handlers build: generated Alpaka kernels plus sofieBLAS calls; the GEMM families they multiply with | `ROperator_QuantizedDenseLinear`, `ROperator_QuantizedConv`, `ROperator_QuantizedElementwise`, `ROperator_QuantizedGather`, `EQuantGemmFamily`, `QuantGemmTraits` |
| `passes/` | The workflow state and the passes | `QuantPlan`, `IQuantPass`, `QuantPassManager` |
| `diagnostics/` | Environment options and the report written into generated code | `QuantizationOptions`, `QuantWorkflowReport` |
| `integration/` | The `RModelPlugin` that code generation calls; the installer | `QuantizationWorkflow`, `InstallQuantizationWorkflow` |

Dependencies point one way: `spec` ← `utils` ← `frontend`, `graph` ← `handlers`, `lowered` ←
`passes` ← `integration`. `SOFIE_core` does not depend on any of it; the parse-only holders
`ROperator_ONNXQuantizeLinear`, `ROperator_ONNXDequantizeLinear` and `ROperator_QONNXQuant`
live in core so the parser can build them, and throw if they ever reach code generation.

## Workflow

```
RModelParser_ONNX::Parse
  builds parse-only Q/DQ / QONNX holders, installs QuantizationWorkflow

RModel::Initialize
  OnParsed ────── frontends ────────────── Q/DQ, QONNX, native FP8 / FP16 / BF16  →  QuantEncode / QuantDecode
                  batched MatMul operands ─ B re-laid as [.., N, K] (quantized models only)
  (operators initialize: specs resolve, constant boundaries fold to codes / floats)
  OnInitialized ─ Annotate ─────────────── every tensor gets a TensorQuantState

GenerateGPU_ALPAKA (Generate, the C++ generator, rejects quantized models here)
  PrepareGeneration
     Canonicalize ── duplicate decodes and same-grid decode→encode become views
     Decide ──────── absorption, then form negotiation between producers and readers
     Lower ───────── handlers build or rewire operators; decliners are pinned to float
     Finalize ────── dead code; constants the lowering made obsolete; summary line
  (RModel picks the weight file: binary when a weight holds int8 / uint8 / float8 / fp16 / bf16 codes)
  SupportCode ─── the summary line, and the QuantCodec functions the generated code calls,
                  copied from spec/RQuantization_Codec.hxx ahead of the model namespace
```

Generated code includes no quantization header: the build embeds the text of
`RQuantization_Codec.hxx` in the library, and `SupportCode` copies only the guarded blocks the
model calls (with the blocks those call).

### Canonical form

After `OnParsed` the graph holds only float operators plus `QuantEncode` (float → codes)
and `QuantDecode` (codes → float):

- ONNX Q/DQ map one to one.
- A QONNX `Quant` becomes `Decode(Encode(x))` through an explicit `<output>_codes` tensor.
- A `Cast` to `FLOAT8E4M3FN`, `FLOAT16` or `BFLOAT16` becomes an encode and a decode on the
  E4M3 / fp16 / bf16 grid with scale 1, and an FP8 / FP16 / BF16 initializer read by an ordinary
  operator moves behind a decode (`<name>_codes`). FP8 initializers read by a Q/DQ or QONNX
  boundary are left alone: they are that boundary's codes.
- FP16 and BF16 round every `FLOAT16` / `BFLOAT16` result to its format, as ONNX specifies, with
  one exception below. The ONNX parser keeps `FLOAT16` / `BFLOAT16` as the tensors' type, and the
  operator parsers create float operators for them (cases next to `FLOAT`, as FP8 has its own
  cases); a build without quantization rejects graphs with `FLOAT16` or `BFLOAT16` tensors. Before
  parsing it renames each `FLOAT16` / `BFLOAT16` output `y` of a computing node to `y_sofie_fp32`
  and adds `Cast(y_sofie_fp32 -> y, to=...)`. Each such Cast becomes a snap pair that the producing
  kernel absorbs into its store. Three cases get no Cast:
  - the data movement that carries 16-bit codes (Reshape, Flatten, Squeeze, Unsqueeze, Transpose),
    unless its result is a graph output;
  - the exception: a MatMul read only by an Add of a constant bias (every dim 1 but the last).
    The parser fuses the pair into one Gemm, which rounds once, as ONNX Runtime does. Its fp16 /
    bf16 GEMM epilogue then adds the bias, rounds, and applies a following Relu or Clip in one
    kernel.

  FP16 and BF16 accumulate in float. Q/DQ scales given as `FLOAT16` or `BFLOAT16` are decoded.

Both canonical operators generate Alpaka code, so any boundary no handler absorbs still runs
on every Alpaka backend. Graph inputs and outputs keep the type the ONNX graph
declares (float for QONNX models, int8 for Q/DQ graphs that start or end on codes, and the bit
patterns of `FLOAT16` / `BFLOAT16` / `FLOAT8E4M3FN` tensors as `uint16_t` / `uint8_t`). A
low-precision graph input `x` becomes the session input `x_codes`, decoded for its readers; a
low-precision graph output is the codes of its final Cast. A torch `model.half()` or
`model.bfloat16()` export therefore takes and returns 16-bit code patterns.

The codec runs as portable `constexpr` arithmetic on the host and every backend; CUDA device code
uses fast device conversions instead (fp16: `cvt.f32.f16`, `cvt.rn.f16.f32`; bf16: `mov.b32`
decode, `cvt.rn.bf16.f32` on compute capability 8.0+ and exact float32 bit rounding on earlier
architectures; E4M3 on compute capability 8.9+: `cvt.rn.f16x2.e4m3x2`, `cvt.rn.satfinite.e4m3x2.f32`),
which give the same values. On an RTX 5060 Ti the hardware paths are about 60x (fp16) and 49x
(E4M3) faster than the portable path, which leaves a conversion kernel memory-bound. Define
`SOFIE_QUANT_CODEC_PORTABLE` to force the portable path. Softmax, BasicBinary and
LayerNormalization decode E4M3, fp16 and bf16 operands at their load, so no separate decode kernel
or float copy runs in front of them.

### Grid vs. form

A tensor's grid (`QuantSpec`: encoding, bit width, signedness, scales, zero points, axis, code
range, rounding) is fixed by the model. Its form (`EQuantForm`: `Float`, `Snapped`, `Codes`) is
what the workflow chooses. Every optimization is a choice of form:

| Form decision | Effect |
|---|---|
| a decode's readers all take `Codes` | the decode is not emitted; readers read the codes |
| an encode's producer offers `Codes` on its grid | the producer writes the codes; the encode is not emitted |
| a movement op reads and writes `Codes` | Reshape/Transpose run on int8/fp8 bytes |
| a producer offers `Snapped` | the fake-quant pair collapses into the producer's store |

### Handlers

`handlers/RQuantization_Handler.hxx` defines one method per question a pass asks:

| Pass | Method | Question |
|---|---|---|
| Annotate | `InferOutputStates` | which grid/form does each output carry? |
| Decide | `AbsorbConsumers` | which following operators fold into me? |
| Decide | `AcceptedInputForms` | in which forms can I read input *i*? |
| Decide | `OfferedOutputForms` | in which forms can I write output *j* on this grid? |
| Lower | `Lower` | build/rewire the operator for the decided forms |

A handler receives a `QuantContext`: the operator in focus (`QuantOpView`), the whole graph
(`QuantGraphView`, including every tensor's state), a negotiation
oracle (`IQuantNegotiation`: "do this tensor's readers accept codes?", "how is this tensor
carried?") and the report. Handlers never edit the model; `Lower` proposes edits through a
`QuantRewriter`, and the driver commits all of them or none. A form offered in Decide is a
promise: if `Lower` returns false (use `Decline(ctx, reason)` so the reason is traced) the
operator is pinned to float and Decide runs again, so a declining handler never leaves the
graph inconsistent.

Registered handlers (`handlers/RQuantization_HandlerRegistry.cxx`):

| Handler | Operators | Lowers to |
|---|---|---|
| `FloatOnlyHandler` | everything unregistered | float code |
| `ValuePreservingHandler` (codes) | Reshape/Flatten/Squeeze/Unsqueeze, Transpose | the same operator on codes |
| `ValuePreservingHandler` | Identity | grid annotation only |
| `GridPreservingHandler` | Relu, Clip | float; absorbable into an arithmetic epilogue |
| `FusibleFloatHandler` | Softmax, LayerNormalization | the float operator decoding its input / encoding its output in place |
| `DenseLinearHandler` | Gemm (and MatMul, parsed as Gemm) | `ROperator_QuantizedDenseLinear` (sofieBLAS int8 / fp8 matmul) |
| `ConvHandler` | Conv (1D/2D, NCHW, groups) | `ROperator_QuantizedConv` (im2col + sofieBLAS, or a direct kernel) |
| `ElementwiseHandler` | Add, Sub, Mul, Div | `ROperator_QuantizedElementwise` |
| `GatherTableHandler` | Gather on a constant table | `ROperator_QuantizedGather` |

What each arithmetic family lowers:

- **Dense linear** (GEMM families `Int8`, `E4M3`, `Fp16`, `Bf16`): signed int8 per-tensor input (any zero point; a non-zero one needs a
  constant weight for the column sums), symmetric int8 weight per tensor or per output
  channel; or E4M3 input and weight; or fp16 / bf16 input and weight (fp32 accumulation). Any K and N lower: the vendor kernels need K and N
  aligned to 4 (K to 16 for float8, 8 for fp16 / bf16 tensor cores), and sofieBLAS runs other shapes on its native kernels,
  which are far slower (the SOFIE trace notes such a layer).
  Batched MatMul with a runtime right operand needs it transposed to [N, K] first (the
  canonicalisation in `RModel` does that). Plain symmetric int8 outputs are written by one
  fused sofieBLAS int8-output call (per-channel weights use `int8MatmulVectorAlpha`), and
  unscaled fp16 / bf16 outputs by one `matmulFp16Fp16` / `matmulBf16Bf16` call that adds the
  16-bit bias and Relu in float and rounds once, as ONNX Runtime's Gemm does (only when that is
  exact: alpha 1 and a bias the format holds unchanged); everything else runs the int32 / float
  accumulator through a SOFIE epilogue kernel. An fp16 / bf16 GEMM also adds a residual (a runtime
  tensor of its output's shape) in its epilogue, and the parser leaves the GEMM result unrounded
  before it: a bias-free MatMul and its Add become one Gemm with the residual as C, and a Gemm with
  a bias absorbs the Add that follows it, which reads the residual as a side input. The fused call
  reads the residual as C with beta 1. Bias-free, the sum is rounded once. With a bias, cuBLASLt
  rounds the sum with the residual to 16-bit, then adds the bias and rounds again (ONNX Runtime
  rounds after the bias, then after the residual). The fused call is taken only for plain fp16 /
  bf16 codes outputs (alpha 1, a bias the format holds, the residual codes on the output's grid);
  otherwise the epilogue kernel adds bias and residual in double and rounds once, or not at all for
  a float output, so the same model can round differently depending on the output form. One
  rounding is within half a 16-bit step of the exact result. Two roundings are not bounded by a
  step of the result: the first rounds at the magnitude of sum + residual, and when the bias
  cancels most of it that error is several steps of the smaller result (ONNX Runtime's order has
  the same weakness, with the residual cancelling).
  An int8 GEMM adds a residual the same way: the Gemm's C, or an absorbed Add of a residual that
  is computed before the GEMM runs. ONNX Runtime's QDQ models put a Q/DQ pair between the GEMM
  and the Add, and SOFIE keeps it: the epilogue kernel rounds and saturates on that pair's grid,
  adds the decoded residual and stores, all in double, so the result is the fake-quant chain's.
  When nothing comes between them, one int8-output call computes
  `round(alpha * acc + beta * C + offset)` in float with the residual codes as C, beta = sR / sY,
  and the residual's zero point in the offset (-sR * zR / sY). An exact tie of that float sum may
  then round either way.
- **Conv**: signed int8, E4M3, fp16 or bf16 input and weight. im2col into code columns plus a
  strided-batched sofieBLAS matmul when the weight is symmetric, the conv is not depthwise and
  the column buffer stays under 256 MiB; a direct SOFIE kernel otherwise. The choice is made at
  code generation. The window is padded to the vendor alignment so the fast kernels stay usable.
- **Elementwise / Gather**: generated kernels decoding and encoding per element.

Every arithmetic handler absorbs a following chain of single-reader steps into its store
(`AbsorbedEpilogue`, `QuantStorePlan`): `Encode → Decode` on one grid (a snap), `Relu`, `Clip`
with constant bounds, a `Reshape` (it moves no element), and for the GEMM families with a
residual, one `Add` of a residual. The store applies them in graph order. The chain ends at its
last `Relu`, `Clip` or `Add`: a trailing boundary pair is left to the form decision.

A boundary the workflow keeps as a kernel still joins SOFIE's elementwise fusion when it is
per-tensor: a single-reader chain such as `Clip → Encode → Decode` becomes one kernel instead of
three. The fused kernel then reads and writes the chain's own input and output types and rounds
each step to the type of the tensor it replaces, so the results are bit-identical to the separate
kernels. Per-channel boundaries keep their own kernel (the fused kernel has no channel index).

## Extending

### BF16 alongside FP16

Native BF16 uses `EQuantEncoding::BF16`, `MakeBFloat16QuantSpec` and the shared
16-bit storage/weight path. `EncodeBf16(double)` rounds directly to BF16 using portable
`constexpr` arithmetic; `EncodeBf16Scaled(value, scale)` divides in double, rounds through
float32 and then encodes BF16 with nearest-even rounding. CUDA uses `mov.b32` for `DecodeBf16`,
`cvt.rn.bf16.f32` for `EncodeBf16Scaled` on sm_80+, and exact float32 bit rounding on earlier
CUDA targets; host and `SOFIE_QUANT_CODEC_PORTABLE` use the portable codec.

The parser's result-rounding pass takes an explicit tensor type and handles FP16
and BF16 independently. The native frontend creates the same Encode/Decode boundaries
for both. The BF16 GEMM family reuses the existing handlers and exact-output fusion
guards, calling the BF16 entry points of sofieBLAS PR #19. It adds no CPU integration.
See the top-level README for supported payloads, test commands and limitations.

**A new operator.** Write a handler (or reuse a generic one) and register it in
`RQuantization_HandlerRegistry.cxx`. If it lowers to a new operator, put that under
`lowered/` deriving from `ROperator_QuantLowered`, generate Alpaka code only, and call BLAS
through `blas.` (sofieBLAS). sofieBLAS has no "is this supported?" query: every quantized
call works for any shape and layout, falling back from the vendor kernel to a vendor multiply
plus native epilogue to fully native kernels. Give the operator `OperatorKind::QUANTIZED_GEMM` /
`QUANTIZED_CONV` if it calls BLAS: the session then declares `blas` with
`BlasOptions{.quantization = true}`, without which the quantized calls throw. A float8 BLAS call
should emit `RequireOcpFloat8()` first (a compile-time refusal on FNUZ-only AMD targets).

**Another integer space** (uint8 activations, int4 weights, int16, ...). Every integer grid is
`EQuantEncoding::Integer`; its bit width, signedness and code range are `QuantSpec` fields, and
one codec serves them all. Only two places decide what is supported, and handlers never test a
bit width:

1. *Storage* (`spec/RQuantization_CodeFormat`). `IsBakeableCodeType`, `PackCodes` and
   `UnpackCodes` list the tensor types SOFIE can bake and read (today INT8, UINT8,
   FLOAT8E4M3FN). Every integer grid of at most 8 bits already uses them. For int16 / int32, add
   the type there. `IsKernelGrid` / `HasKernelCodes` then accept the grid, so Elementwise, Gather,
   carriers, boundary folding and the weight file handle it with no further change.
2. *Matrix products* (`lowered/RQuantization_GemmFamily`). Dense and Conv ask
   `SelectGemmFamily(x, w)` for a family and read everything else from `QuantGemmTraits`: operand
   and accumulator types, alignment, integer accumulation (zero-point correction, padding),
   library-applied scales, a fused codes-output epilogue. To add a family, give it an enum value
   and a traits row, return it from `SelectGemmFamily`, and emit its sofieBLAS call in
   `QuantGemmAccumulateCall` (and in `QuantGemmFusedCodesCall` if it has one). Signed int2..int7
   grids already store int8 values and would only need `SelectGemmFamily` widened.

Core float operators that decode a carrier at their load declare which grids they accept in
`CanFuseDequantizedInput(grid)` (today per-tensor E4M3), so adding integer decode to one of them
is local to that operator.

**A new float encoding.** Add an `EQuantEncoding` value and its `QuantCodec` functions (keep
them `SOFIE_QUANT_CODEC_FN`, each in its own `#ifndef SOFIE_QUANT_CODEC_<Name>` guard, which is
how generation finds and copies them), then add a case to each switch in
`RQuantization_CodeFormat.cxx`. Frontends need no change unless the format has a new ONNX
spelling.

**A new format.** Add an `IQuantFrontend` that rewrites its nodes into `QuantEncode` /
`QuantDecode` with `QuantBoundaryParameters` and register it in `QuantFrontends()`.

## sofieBLAS

The generated code needs a sofieBLAS with the quantized entry points (int8, fp8, fp16, bf16), the
`BlasOptions{.quantization = true}` opt-in and the native fallback backend. On the GPU each
quantized call runs the vendor kernel, a vendor multiply plus a native epilogue, or fully native
kernels, chosen when the backend is constructed (`blas.capabilities()` reports the choice). What
sofieBLAS still lacks, and what SOFIE does meanwhile (this table is the record):

| Missing in sofieBLAS | SOFIE meanwhile |
|---|---|
| int8 matmul with leading dimensions (padded / strided views) | dense operands only |
| int8 output with a zero point, uint8, narrow range or clip | int32 accumulator + SOFIE epilogue kernel |
| int8 matmul with rescaled float output | int32 accumulator + SOFIE epilogue kernel |
| column sums for zero-point correction | folded at code generation (constant weights only) |
| fp8 matmul with a float bias (it takes BF16) | SOFIE epilogue kernel adds the float bias |
| int8 / fp8 convolution (implicit GEMM) | SOFIE im2col + strided-batched matmul, or a direct kernel |
| per-call workspace query | the fixed 32 MiB sofieBLAS workspace is not accounted for |

The vendor kernels need aligned shapes and (for float8) the TN layout; sofieBLAS now moves
anything else to its native path itself, so SOFIE no longer keeps misaligned layers in float.
That path is one to two orders of magnitude slower than the vendor kernels, so a layer that
should be fast and is not is worth checking with `SOFIE_QUANT_TRACE=1`. Float8 on an AMD target
that only has the FNUZ formats is refused at compile time, because SOFIE's codec writes OCP
E4M3FN.

## Known limitations

- A model can be generated once per parse: lowering mutates parsed operators (views, movement
  rewires) and registers aliases, so a second `Generate` call sees a rewritten graph.
- Per-channel axis default: an absent ONNX `axis` is treated as "last dimension", not the ONNX
  default of 1.
- FLOAT8E4M3FN, FLOAT16 and BFLOAT16 have codecs; FLOAT8E5M2 boundaries are rejected.
  Low-precision graph inputs with a dynamic shape are
  rejected.
- The portable codec encodes an exact `-0.0` as `+0`; the CUDA device conversions keep the sign.
- Per-channel boundaries left as kernels support up to 256 channels (kernel parameter size).
- Quantization is supported by the Alpaka generator only (`RModel::GenerateGPU_ALPAKA`). The plain
  C++ generator (`RModel::Generate`) refuses a quantized model with an error instead of emitting
  float code that ignores the quantization. Float models are unaffected.

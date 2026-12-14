#ifndef SOFIE_RQUANTIZATION_GEMMFAMILY
#define SOFIE_RQUANTIZATION_GEMMFAMILY

// Matrix-product families: the code formats the lowered Dense and Conv operators multiply with
// sofieBLAS. A family fixes the operand storage the library reads, the accumulator it writes,
// the vendor alignment and the call that computes acc = op(A) . op(B). Handlers pick a family
// with SelectGemmFamily and ask its traits for everything that depends on the format. They never
// test a bit width or an encoding themselves.
//
// To support another integer space:
//   1. add an EQuantGemmFamily value and its row in GemmTraits (RQuantization_GemmFamily.cxx);
//   2. return it from SelectGemmFamily for the operand grids it covers;
//   3. emit its sofieBLAS call in QuantGemmAccumulateCall (and add the entry point to sofieBLAS);
//   4. if its operand storage is new, make it bakeable (RQuantization_CodeFormat.hxx).
// Dense and Conv then lower the new family with no further changes.

#include "SOFIE/SOFIE_common.hxx"
#include "SOFIE/quantization/spec/RQuantization_Spec.hxx"

#include <cstddef>
#include <optional>
#include <string>

namespace SOFIE {

enum class EQuantGemmFamily {
   Int8,   // int8 x int8 -> int32 (blas.int8Matmul*)
   E4M3,   // e4m3 x e4m3 -> float or e4m3 (blas.matmulFp8Fp32* / matmulFp8Fp8)
   Fp16,   // fp16 x fp16 -> float or fp16 (blas.matmulFp16Fp32* / matmulFp16Fp16*)
};

struct QuantGemmTraits {
   EQuantGemmFamily family;
   const char *label;               // Name used in generated comments.
   ETensorType operandType;         // Storage of both operands' codes.
   ETensorType accumulatorType;     // INT32 or FLOAT.
   std::size_t kAlignment;          // Alignment the vendor kernels need for K
   std::size_t nAlignment;          // and N; other shapes run on sofieBLAS's native kernels.
   // Integer products accumulate exactly. Zero points are corrected through the weight's column
   // sums or subtracted in the direct kernel, and padding holds the input zero point.
   bool integerAccumulate;
   // The call takes the operand scales as float device scalars and returns real values, so the
   // epilogue adds no sX*sW factor and Gemm alpha must be 1.
   bool scalesInLibrary;
   // The library has an epilogue that writes full-range operandType codes directly (scale, bias,
   // Relu, saturate); see ROperator_QuantizedDenseLinear's fused path.
   bool fusedCodesOutput;
   // Storage of that epilogue's bias (FLOAT, FLOAT16 for the fp16 family, BFLOAT16 for e4m3).
   ETensorType fusedBiasType;
   // The fused epilogue is used only where it computes the stored value exactly: alpha 1 and
   // every bias value representable in fusedBiasType. The fp16 and e4m3 families set it, since
   // their outputs must match the epilogue kernel bit for bit; int8 accepts the library's float
   // arithmetic.
   bool fusedExactOnly;
   // The codes-output call has a strided-batched form.
   bool fusedBatched;
   // A residual (a runtime tensor of the output's shape: the Gemm's C, or the other operand of
   // an Add the Gemm absorbs) is added in the epilogue: by the fused call as C from its own
   // buffer times beta, by the epilogue kernel otherwise.
   bool addsResidual;
   // The call reads OCP float8 bytes; FNUZ-only targets are rejected at compile time.
   bool requiresOcpFloat8;
};

const QuantGemmTraits &GemmTraits(EQuantGemmFamily family);

// Returns the family that multiplies codes on `x` (per-tensor) by codes on `w`, or none. Zero
// points and per-channel weights are checked by the operator, which knows its correction paths.
std::optional<EQuantGemmFamily> SelectGemmFamily(const QuantSpec &x, const QuantSpec &w);

// Operands of one accumulate call, computing the column-major D[m x n] = op(A)[m x k] . op(B)[k x n]
// with ('t', 'n'). Expressions are C++ code: pointers to the operands' storage, sizes as literals.
struct QuantGemmCall {
   std::string m, n, k;
   std::string a, b, d;                  // A and B codes, D accumulator
   bool batched = false;                 // Strided-batched call (the strides and batch apply)
   std::string strideA, strideB, strideD;
   std::size_t batch = 1;
   std::string scaleA, scaleB;           // Device scalars when the family has scalesInLibrary
};

// Returns the sofieBLAS call (without a trailing ';') that writes the family's accumulator.
std::string QuantGemmAccumulateCall(const QuantGemmTraits &traits, const QuantGemmCall &call);

// Library epilogue of a codes-output call: D = saturate(alpha * acc + beta * C + bias), with Relu
// when the epilogue names it; with scalesInLibrary, D = saturate(scaleD * (alpha * acc + bias)).
struct QuantGemmFusedOutput {
   std::string alpha;          // Per-tensor float scale
   std::string alphaVector;    // Per-row float scales [m] (unbatched only); replaces alpha when set
   std::string bias;           // fusedBiasType [m] pointer; empty when absent
   std::string epilogue;       // "Epilogue::Default" / "Bias" / "Relu" / "ReluBias"
   std::string residual;       // operandType codes of D's shape, added as C before the Relu;
                               // empty when absent (families with addsResidual)
   std::string beta = "1.0f";  // Float scale of the residual
   std::string scaleD;         // Device scalar 1 / sY the result is multiplied by before the
                               // store (families with scalesInLibrary)
};

// codes-output call adds a residual r as its C: D = round(alpha * acc + beta * C + offset),
// with beta and the offset (added to the fused bias) in output units.
struct QuantGemmFusedResidual {
   double beta = 1.0;
   double offset = 0.0;
};

// Returns how the family's codes-output call adds scale * decode(r), with r codes on `residual`,
// to an output on `output`, or none. fp16 reads r unscaled, so r must be on the output's grid
// with scale 1. int8 reads per-tensor int8 codes c on any grid as beta * c, the zero point moving
// into the offset: scale * sR * (c - zR) / sY.
std::optional<QuantGemmFusedResidual>
QuantGemmFusedResidualFor(const QuantGemmTraits &traits, const QuantSpec &residual, double scale,
                          const QuantSpec &output);

// Returns the call that writes operandType codes to call.d directly. Requires fusedCodesOutput.
std::string QuantGemmFusedCodesCall(const QuantGemmTraits &traits, const QuantGemmCall &call,
                                    const QuantGemmFusedOutput &fused);

} // namespace SOFIE

#endif // SOFIE_RQUANTIZATION_GEMMFAMILY

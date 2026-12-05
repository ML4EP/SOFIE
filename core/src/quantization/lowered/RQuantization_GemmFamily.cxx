#include "SOFIE/quantization/lowered/RQuantization_GemmFamily.hxx"

#include <stdexcept>

namespace SOFIE {

namespace {

// int32 accumulation. The fused call scales, adds a float bias and a residual (int8 codes as C,
// times beta) in float, and rounds to int8 once.
const QuantGemmTraits kInt8Traits{
   EQuantGemmFamily::Int8, "int8", ETensorType::INT8, ETensorType::INT32,
   /*kAlignment=*/4,       /*nAlignment=*/4,
   /*integerAccumulate=*/true, /*scalesInLibrary=*/false, /*fusedCodesOutput=*/true,
   /*fusedBiasType=*/ETensorType::FLOAT, /*fusedExactOnly=*/false, /*addsResidual=*/true,
   /*requiresOcpFloat8=*/false};

const QuantGemmTraits kE4M3Traits{
   EQuantGemmFamily::E4M3, "e4m3", ETensorType::FLOAT8E4M3FN, ETensorType::FLOAT,
   /*kAlignment=*/16,      /*nAlignment=*/4,
   /*integerAccumulate=*/false, /*scalesInLibrary=*/true, /*fusedCodesOutput=*/false,
   /*fusedBiasType=*/ETensorType::FLOAT, /*fusedExactOnly=*/false, /*addsResidual=*/false,
   /*requiresOcpFloat8=*/true};

// fp32 accumulation, as ONNX Runtime's fp16 GEMMs; the operand scales (1 for native fp16) are
// folded into the epilogue. The fused call adds an fp16 bias and Relu in float and rounds to
// fp16 once, as ONNX Runtime's Gemm does. A residual is added as C from its own buffer: without
// a bias the sum is rounded once.
const QuantGemmTraits kFp16Traits{
   EQuantGemmFamily::Fp16, "fp16", ETensorType::FLOAT16, ETensorType::FLOAT,
   /*kAlignment=*/8,       /*nAlignment=*/8,
   /*integerAccumulate=*/false, /*scalesInLibrary=*/false, /*fusedCodesOutput=*/true,
   /*fusedBiasType=*/ETensorType::FLOAT16, /*fusedExactOnly=*/true, /*addsResidual=*/true,
   /*requiresOcpFloat8=*/false};

const QuantGemmTraits kBf16Traits{
   EQuantGemmFamily::Bf16, "bf16", ETensorType::BFLOAT16, ETensorType::FLOAT,
   /*kAlignment=*/8,       /*nAlignment=*/8,
   /*integerAccumulate=*/false, /*scalesInLibrary=*/false, /*fusedCodesOutput=*/true,
   /*fusedBiasType=*/ETensorType::BFLOAT16, /*fusedExactOnly=*/true, /*addsResidual=*/true,
   /*requiresOcpFloat8=*/false};

// Narrower signed grids (int2..int7) also store int8 values and would multiply exactly on these
// kernels; they are not selected yet because no test covers them.
bool IsSignedInt8(const QuantSpec &spec)
{
   return spec.IsDefined() && spec.encoding == EQuantEncoding::Integer && spec.bitWidth == 8 && spec.isSigned;
}

bool IsPerTensorE4M3(const QuantSpec &spec)
{
   return spec.IsDefined() && spec.encoding == EQuantEncoding::FP8E4M3 && spec.IsPerTensor();
}

const std::string kBlasType = "typename std::remove_reference_t<decltype(blas)>::";

std::string Fp8(const std::string &ptr)
{
   return "reinterpret_cast<" + kBlasType + "Fp8E4M3Type const *>(" + ptr + ")";
}

// Views `ptr` as the library's half type: const for operands and bias, writable for an output.
std::string Fp16(const std::string &ptr, bool writable = false)
{
   return "reinterpret_cast<" + kBlasType + (writable ? "Fp16Type *>(" : "Fp16Type const *>(") + ptr + ")";
}

std::string Bf16(const std::string &ptr, bool writable = false)
{
   return "reinterpret_cast<" + kBlasType + (writable ? "Bf16Type *>(" : "Bf16Type const *>(") + ptr + ")";
}

bool IsPerTensorFp16(const QuantSpec &spec)
{
   return spec.IsDefined() && spec.encoding == EQuantEncoding::FP16 && spec.IsPerTensor();
}

bool IsPerTensorBf16(const QuantSpec &spec)
{
   return spec.IsDefined() && spec.encoding == EQuantEncoding::BF16 && spec.IsPerTensor();
}

} // namespace

const QuantGemmTraits &GemmTraits(EQuantGemmFamily family)
{
   switch (family) {
   case EQuantGemmFamily::Int8: return kInt8Traits;
   case EQuantGemmFamily::E4M3: return kE4M3Traits;
   case EQuantGemmFamily::Fp16: return kFp16Traits;
   case EQuantGemmFamily::Bf16: return kBf16Traits;
   }
   throw std::logic_error("SOFIE quantization: unknown GEMM family");
}

std::optional<EQuantGemmFamily> SelectGemmFamily(const QuantSpec &x, const QuantSpec &w)
{
   if (!x.IsPerTensor())
      return std::nullopt;
   if (IsPerTensorE4M3(x) && IsPerTensorE4M3(w))
      return EQuantGemmFamily::E4M3;
   if (IsSignedInt8(x) && IsSignedInt8(w))
      return EQuantGemmFamily::Int8;
   if (IsPerTensorFp16(x) && IsPerTensorFp16(w))
      return EQuantGemmFamily::Fp16;
   if (IsPerTensorBf16(x) && IsPerTensorBf16(w))
      return EQuantGemmFamily::Bf16;
   return std::nullopt;
}

std::string QuantGemmAccumulateCall(const QuantGemmTraits &traits, const QuantGemmCall &c)
{
   const std::string dims = "'t', 'n', " + c.m + ", " + c.n + ", " + c.k;
   const std::string batchTail = std::to_string(c.batch);
   switch (traits.family) {
   case EQuantGemmFamily::Int8:
      if (c.batched)
         return "blas.int8MatmulStridedBatched(" + dims + ", " + c.a + ", " + c.strideA + "LL, " + c.b + ", " +
                c.strideB + "LL, " + c.d + ", " + c.strideD + "LL, " + batchTail + ")";
      return "blas.int8Matmul(" + dims + ", " + c.a + ", " + c.b + ", " + c.d + ")";
   case EQuantGemmFamily::E4M3: {
      const std::string bf16Null = "static_cast<" + kBlasType + "Bf16Type const *>(nullptr)";
      if (c.batched)
         return "blas.matmulFp8Fp32StridedBatched(" + dims + ", 1.0f, " + Fp8(c.a) + ", " + c.scaleA + ", " +
                c.strideA + "LL, " + Fp8(c.b) + ", " + c.scaleB + ", " + c.strideB + "LL, " + bf16Null + ", " + c.d +
                ", " + c.strideD + "LL, " + batchTail + ", Epilogue::Default)";
      return "blas.matmulFp8Fp32(" + dims + ", 1.0f, " + Fp8(c.a) + ", " + c.scaleA + ", " + Fp8(c.b) + ", " +
             c.scaleB + ", " + bf16Null + ", " + c.d + ", Epilogue::Default)";
   }
   case EQuantGemmFamily::Fp16: {
      const std::string floatNull = "static_cast<float const *>(nullptr)";
      if (c.batched)
         return "blas.matmulFp16Fp32StridedBatched(" + dims + ", 1.0f, " + Fp16(c.a) + ", " + c.strideA + "LL, " +
                Fp16(c.b) + ", " + c.strideB + "LL, 0.0f, " + floatNull + ", " + c.d + ", " + c.strideD + "LL, " +
                batchTail + ", Epilogue::Default)";
      return "blas.matmulFp16Fp32(" + dims + ", 1.0f, " + Fp16(c.a) + ", " + Fp16(c.b) + ", 0.0f, " + floatNull +
             ", " + c.d + ", Epilogue::Default)";
   }
   case EQuantGemmFamily::Bf16: {
      const std::string floatNull = "static_cast<float const *>(nullptr)";
      if (c.batched)
         return "blas.matmulBf16Fp32StridedBatched(" + dims + ", 1.0f, " + Bf16(c.a) + ", " + c.strideA + "LL, " +
                Bf16(c.b) + ", " + c.strideB + "LL, 0.0f, " + floatNull + ", " + c.d + ", " + c.strideD + "LL, " +
                batchTail + ", Epilogue::Default)";
      return "blas.matmulBf16Fp32(" + dims + ", 1.0f, " + Bf16(c.a) + ", " + Bf16(c.b) + ", 0.0f, " + floatNull +
             ", " + c.d + ", Epilogue::Default)";
   }
   }
   throw std::logic_error("SOFIE quantization: unknown GEMM family");
}

std::optional<QuantGemmFusedResidual> QuantGemmFusedResidualFor(const QuantGemmTraits &traits,
                                                                const QuantSpec &residual, double scale,
                                                                const QuantSpec &output)
{
   if (!traits.addsResidual || !traits.fusedCodesOutput || !residual.IsDefined() || !output.IsDefined())
      return std::nullopt;
   switch (traits.family) {
   case EQuantGemmFamily::Fp16:
   case EQuantGemmFamily::Bf16:
      if (scale != 1.0 || !SameGrid(residual, output))
         return std::nullopt;
      return QuantGemmFusedResidual{};
   case EQuantGemmFamily::Int8: {
      if (!IsSignedInt8(residual) || !residual.IsPerTensor())
         return std::nullopt;
      const double ratio = scale * residual.Scale() / output.Scale();
      return QuantGemmFusedResidual{ratio, -ratio * static_cast<double>(residual.ZeroPoint())};
   }
   case EQuantGemmFamily::E4M3: break;
   }
   return std::nullopt;
}

std::string QuantGemmFusedCodesCall(const QuantGemmTraits &traits, const QuantGemmCall &c,
                                    const QuantGemmFusedOutput &f)
{
   const std::string dims = "'t', 'n', " + c.m + ", " + c.n + ", " + c.k;
   switch (traits.family) {
   case EQuantGemmFamily::Int8: {
      const std::string bias = f.bias.empty() ? "static_cast<float const *>(nullptr)" : f.bias;
      // A residual is C, read from its own buffer times beta; D is the output.
      const std::string residual = f.residual.empty() ? "" : f.beta + ", ";
      const std::string output = (f.residual.empty() ? "" : f.residual + ", ") + c.d;
      if (c.batched)
         return "blas.int8MatmulStridedBatched(" + dims + ", " + f.alpha + ", " + c.a + ", " + c.strideA + "LL, " +
                c.b + ", " + c.strideB + "LL, " + residual + bias + ", " + output + ", " + c.strideD + "LL, " +
                std::to_string(c.batch) + ", " + f.epilogue + ")";
      if (!f.alphaVector.empty())
         return "blas.int8MatmulVectorAlpha(" + dims + ", " + f.alphaVector + ", " + c.a + ", " + c.b + ", " +
                residual + bias + ", " + output + ", " + f.epilogue + ")";
      return "blas.int8Matmul(" + dims + ", " + f.alpha + ", " + c.a + ", " + c.b + ", " + residual + bias + ", " +
             output + ", " + f.epilogue + ")";
   }
   case EQuantGemmFamily::Fp16: {
      if (!f.alphaVector.empty())
         break;
      const std::string bias =
         f.bias.empty() ? "static_cast<" + kBlasType + "Fp16Type const *>(nullptr)" : Fp16(f.bias);
      // A residual is C, read from its own buffer times beta; D is the output.
      const std::string beta = f.residual.empty() ? "0.0f" : f.beta;
      const std::string output =
         (f.residual.empty() ? "" : Fp16(f.residual) + ", ") + Fp16(c.d, /*writable=*/true);
      if (c.batched)
         return "blas.matmulFp16Fp16StridedBatched(" + dims + ", " + f.alpha + ", " + Fp16(c.a) + ", " + c.strideA +
                "LL, " + Fp16(c.b) + ", " + c.strideB + "LL, " + beta + ", " + bias + ", " + output + ", " +
                c.strideD + "LL, " + std::to_string(c.batch) + ", " + f.epilogue + ")";
      return "blas.matmulFp16Fp16(" + dims + ", " + f.alpha + ", " + Fp16(c.a) + ", " + Fp16(c.b) + ", " + beta +
             ", " + bias + ", " + output + ", " + f.epilogue + ")";
   }
   case EQuantGemmFamily::Bf16: {
      if (!f.alphaVector.empty())
         break;
      const std::string bias =
         f.bias.empty() ? "static_cast<" + kBlasType + "Bf16Type const *>(nullptr)" : Bf16(f.bias);
      // A residual is C, read from its own buffer times beta; D is the output.
      const std::string beta = f.residual.empty() ? "0.0f" : f.beta;
      const std::string output =
         (f.residual.empty() ? "" : Bf16(f.residual) + ", ") + Bf16(c.d, /*writable=*/true);
      if (c.batched)
         return "blas.matmulBf16Bf16StridedBatched(" + dims + ", " + f.alpha + ", " + Bf16(c.a) + ", " + c.strideA +
                "LL, " + Bf16(c.b) + ", " + c.strideB + "LL, " + beta + ", " + bias + ", " + output + ", " +
                c.strideD + "LL, " + std::to_string(c.batch) + ", " + f.epilogue + ")";
      return "blas.matmulBf16Bf16(" + dims + ", " + f.alpha + ", " + Bf16(c.a) + ", " + Bf16(c.b) + ", " + beta +
             ", " + bias + ", " + output + ", " + f.epilogue + ")";
   }
   case EQuantGemmFamily::E4M3: break;
   }
   throw std::logic_error(std::string("SOFIE quantization: the ") + traits.label +
                          " GEMM family has no codes-output epilogue");
}

} // namespace SOFIE

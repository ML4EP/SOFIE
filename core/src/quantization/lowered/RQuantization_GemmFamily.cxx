#include "SOFIE/quantization/lowered/RQuantization_GemmFamily.hxx"

#include <stdexcept>

namespace SOFIE {

namespace {

const QuantGemmTraits kInt8Traits{
   EQuantGemmFamily::Int8, "int8", ETensorType::INT8, ETensorType::INT32,
   /*kAlignment=*/4,       /*nAlignment=*/4,
   /*integerAccumulate=*/true, /*scalesInLibrary=*/false, /*fusedCodesOutput=*/true, /*requiresOcpFloat8=*/false};

const QuantGemmTraits kE4M3Traits{
   EQuantGemmFamily::E4M3, "e4m3", ETensorType::FLOAT8E4M3FN, ETensorType::FLOAT,
   /*kAlignment=*/16,      /*nAlignment=*/4,
   /*integerAccumulate=*/false, /*scalesInLibrary=*/true, /*fusedCodesOutput=*/false, /*requiresOcpFloat8=*/true};

// fp32 accumulation, as ONNX Runtime's fp16 GEMMs; the operand scales (1 for native fp16) are
// folded into the epilogue. Alignment 8 (16 bytes) only selects the tensor-core kernels.
const QuantGemmTraits kFp16Traits{
   EQuantGemmFamily::Fp16, "fp16", ETensorType::FLOAT16, ETensorType::FLOAT,
   /*kAlignment=*/8,       /*nAlignment=*/8,
   /*integerAccumulate=*/false, /*scalesInLibrary=*/false, /*fusedCodesOutput=*/false, /*requiresOcpFloat8=*/false};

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

std::string Fp16(const std::string &ptr)
{
   return "reinterpret_cast<" + kBlasType + "Fp16Type const *>(" + ptr + ")";
}

bool IsPerTensorFp16(const QuantSpec &spec)
{
   return spec.IsDefined() && spec.encoding == EQuantEncoding::FP16 && spec.IsPerTensor();
}

} // namespace

const QuantGemmTraits &GemmTraits(EQuantGemmFamily family)
{
   switch (family) {
   case EQuantGemmFamily::Int8: return kInt8Traits;
   case EQuantGemmFamily::E4M3: return kE4M3Traits;
   case EQuantGemmFamily::Fp16: return kFp16Traits;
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
      if (!c.batched)
         return "blas.matmulFp16Fp32(" + dims + ", 1.0f, " + Fp16(c.a) + ", " + Fp16(c.b) + ", 0.0f, " + floatNull +
                ", " + c.d + ", Epilogue::Default)";
      // sofieBLAS has no strided-batched fp16 call yet: one call per batch entry, kept a single
      // statement (Conv emits it as the body of its own loop over b).
      return "for (std::size_t sofie_g = 0; sofie_g < " + batchTail + "; ++sofie_g) blas.matmulFp16Fp32(" + dims +
             ", 1.0f, " + Fp16(c.a) + " + sofie_g * " + c.strideA + "LL, " + Fp16(c.b) + " + sofie_g * " + c.strideB +
             "LL, 0.0f, " + floatNull + ", (" + c.d + ") + sofie_g * " + c.strideD + "LL, Epilogue::Default)";
   }
   }
   throw std::logic_error("SOFIE quantization: unknown GEMM family");
}

std::string QuantGemmFusedCodesCall(const QuantGemmTraits &traits, const QuantGemmCall &c,
                                    const QuantGemmFusedOutput &f)
{
   const std::string dims = "'t', 'n', " + c.m + ", " + c.n + ", " + c.k;
   switch (traits.family) {
   case EQuantGemmFamily::Int8:
      if (c.batched)
         return "blas.int8MatmulStridedBatched(" + dims + ", " + f.alpha + ", " + c.a + ", " + c.strideA + "LL, " +
                c.b + ", " + c.strideB + "LL, " + f.bias + ", " + c.d + ", " + c.strideD + "LL, " +
                std::to_string(c.batch) + ", " + f.epilogue + ")";
      if (!f.alphaVector.empty())
         return "blas.int8MatmulVectorAlpha(" + dims + ", " + f.alphaVector + ", " + c.a + ", " + c.b + ", " + f.bias +
                ", " + c.d + ", " + f.epilogue + ")";
      return "blas.int8Matmul(" + dims + ", " + f.alpha + ", " + c.a + ", " + c.b + ", " + f.bias + ", " + c.d + ", " +
             f.epilogue + ")";
   case EQuantGemmFamily::E4M3:
   case EQuantGemmFamily::Fp16: break;
   }
   throw std::logic_error(std::string("SOFIE quantization: the ") + traits.label +
                          " GEMM family has no codes-output epilogue");
}

} // namespace SOFIE

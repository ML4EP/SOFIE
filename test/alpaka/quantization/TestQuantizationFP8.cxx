// FP8 (E4M3) matrix products, from exporter-shaped Q/DQ graphs and from native FLOAT8E4M3FN
// tensors. Values are small integer multiples of the scales, exact in E4M3 and in float32
// accumulation, so every comparison is bit for bit.

#include "QuantizationTestFixture.hxx"

#include "FP8_QDQ_Scaled_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_OddScale_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_MatMul_Add_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_BatchedMatMul_FromONNX_GPU_ALPAKA.hxx"

namespace {

float XValue(std::size_t i)
{
   return static_cast<float>((i * 7 + 3) % 13) - 6.0f;
}
float WValue(std::size_t i)
{
   return static_cast<float>((i * 7 + 5) % 11) - 5.0f;
}
float BiasValue(std::size_t i)
{
   return static_cast<float>((i * 5 + 1) % 9) - 4.0f;
}

// Y[M,N] = X[M,K] @ W[K,N] + bias[N], accumulated in float as the library does.
std::vector<float> MatMulAdd(const std::vector<float> &x, Idx M, Idx K, Idx N, float wScale)
{
   std::vector<float> y(M * N);
   for (Idx m = 0; m < M; ++m)
      for (Idx n = 0; n < N; ++n) {
         float acc = 0.0f;
         for (Idx k = 0; k < K; ++k)
            acc += x[m * K + k] * (WValue(k * N + n) * wScale);
         y[m * N + n] = acc + BiasValue(n);
      }
   return y;
}

std::vector<float> ScaledInput(Idx count, float scale)
{
   std::vector<float> x(count);
   for (Idx i = 0; i < count; ++i)
      x[i] = XValue(i) * scale;
   return x;
}

} // namespace

// Exporter-shaped FP8 (activations Q/DQ, weight DQ-only) with non-unit power-of-two scales, which
// exercise the GEMM scale arguments. Mirrors emit_fp8_qdq_scaled_family in QuantizedModelGenerator.py.
TEST_F(QuantizationAlpakaTest, ScaledFP8QdqMatMulAddMatchesExactReference)
{
   constexpr Idx kM = 8, kK = 16, kN = 8;
   const auto input = ScaledInput(kM * kK, 0.25f);
   auto input_d = ToDevice(input);
   SOFIE_FP8_QDQ_Scaled::Session<Gpu> model("FP8_QDQ_Scaled_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, kM * kN, input_d), MatMulAdd(input, kM, kK, kN, 0.125f),
               "FP8 Q/DQ MatMul + Add, power-of-two scales");
}

// The same graph on non-power-of-two scales, which exact shifts cannot mask.
TEST_F(QuantizationAlpakaTest, OddScaleFP8QdqMatMulAddMatchesExactReference)
{
   constexpr Idx kM = 8, kK = 16, kN = 8;
   const auto input = ScaledInput(kM * kK, 7.0f / 64.0f);
   auto input_d = ToDevice(input);
   SOFIE_FP8_QDQ_OddScale::Session<Gpu> model("FP8_QDQ_OddScale_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, kM * kN, input_d), MatMulAdd(input, kM, kK, kN, 5.0f / 128.0f),
               "FP8 Q/DQ MatMul + Add, odd scales");
}

// Native FLOAT8E4M3FN weight and Cast input. Mirrors emit_matmul_add.
TEST_F(QuantizationAlpakaTest, NativeFP8MatMulAddMatchesExactReference)
{
   constexpr Idx kM = 8, kK = 16, kN = 16;
   const auto input = ScaledInput(kM * kK, 1.0f);
   auto input_d = ToDevice(input);
   SOFIE_FP8_MatMul_Add::Session<Gpu> model("FP8_MatMul_Add_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, kM * kN, input_d), MatMulAdd(input, kM, kK, kN, 1.0f), "native FP8 MatMul + Add");
}

// scores[b,h,i,j] = sum_d q[b,h,i,d] * q[b,h,j,d]: the fixture's q @ k^T with k = q, whose Transpose
// the batched-operand layout rewrite folds away. Mirrors emit_batched_matmul.
TEST_F(QuantizationAlpakaTest, NativeFP8BatchedMatMulMatchesExactReference)
{
   constexpr Idx kB = 2, kH = 4, kT = 8, kD = 16;
   std::vector<float> input(kB * kH * kT * kD);
   for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>((i * 13 + 5) % 15) - 7.0f;

   std::vector<float> expected(kB * kH * kT * kT);
   for (Idx bh = 0; bh < kB * kH; ++bh)
      for (Idx i = 0; i < kT; ++i)
         for (Idx j = 0; j < kT; ++j) {
            float acc = 0.0f;
            for (Idx d = 0; d < kD; ++d)
               acc += input[(bh * kT + i) * kD + d] * input[(bh * kT + j) * kD + d];
            expected[(bh * kT + i) * kT + j] = acc;
         }

   auto input_d = ToDevice(input);
   SOFIE_FP8_BatchedMatMul::Session<Gpu> model("FP8_BatchedMatMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), input_d), expected, "native FP8 batched MatMul");
}

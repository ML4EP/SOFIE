// Native FP16 (IEEE binary16): Cast to FLOAT16 and FLOAT16 initializers, with ONNX semantics:
// every FLOAT16 result is rounded to fp16 (the parser makes each rounding an explicit Cast, which
// the lowering folds into the producing kernel). Arithmetic and float-accumulated products are
// exact by construction, so the references below round exactly where ONNX does and compare bit
// for bit; LayerNormalization and Softmax are compared within one fp16 ulp. Mirrors the
// emit_fp16_* functions in QuantizedModelGenerator.py.

#include "QuantizationTestFixture.hxx"

#include "FP16_CastRoundTrip_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_MatMul_Add_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_Gemm_Bias_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_BatchedMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_Conv_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_DepthwiseConv_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_NativeElementwiseMul_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_GatherTable_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_MovementCarrier_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_LayerNorm_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_Softmax_FromONNX_GPU_ALPAKA.hxx"

namespace {

// The generator's _fp16_w / _fp16_b: multiples of 1/4 and 1/2, exact in fp16.
float W(std::size_t i)
{
   return (static_cast<float>((i * 7 + 5) % 11) - 5.0f) * 0.25f;
}
float B(std::size_t i)
{
   return (static_cast<float>((i * 5 + 1) % 9) - 4.0f) * 0.5f;
}

// Float inputs off the fp16 grid: multiples of `step` in [-11 step, 11 step].
std::vector<float> Input(std::size_t count, float step)
{
   std::vector<float> x(count);
   for (std::size_t i = 0; i < count; ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 23) - 11.0f) * step;
   return x;
}

// The input after Cast(to=FLOAT16).
std::vector<float> ToFp16(const std::vector<float> &x)
{
   std::vector<float> r(x.size());
   for (std::size_t i = 0; i < x.size(); ++i)
      r[i] = static_cast<float>(RoundToFp16(x[i]));
   return r;
}

} // namespace

// Cast(FLOAT16) then Cast(FLOAT) on its own: ties to even in the normal and subnormal ranges,
// the overflow threshold, infinities, NaN.
TEST_F(QuantizationAlpakaTest, FP16CastRoundTripMatchesIeee)
{
   std::vector<float> x{1.0f + 0x1p-11f,      // tie -> 1
                        1.0f + 3 * 0x1p-11f,  // tie -> 1 + 2^-9 (even mantissa)
                        -(2.0f + 0x1p-10f),   // tie -> -2
                        0x1p-24f,             // smallest subnormal
                        0x1p-25f,             // tie between 0 and 2^-24 -> 0
                        3 * 0x1p-25f,         // tie -> 2^-23
                        0x1p-14f - 0x1p-26f,  // rounds up to the smallest normal
                        65504.0f, 65519.0f,   // largest finite, rounds down to it
                        65520.0f, -1e6f,      // overflow to infinity
                        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                        -0.0f, 0.1f, 1.0f / 3.0f, -2.71828f, 1234.567f, 3.14159e-5f};
   const std::size_t designed = x.size();
   for (std::size_t i = designed; i < 63; ++i)
      x.push_back(static_cast<float>(std::ldexp(static_cast<double>(i * 37 % 101) - 50.0, static_cast<int>(i % 23) - 12)) / 7.0f);
   x.push_back(std::numeric_limits<float>::quiet_NaN());

   auto x_d = ToDevice(x);
   SOFIE_FP16_CastRoundTrip::Session<Gpu> model("FP16_CastRoundTrip_FromONNX_GPU_ALPAKA.dat");
   auto y = Infer<float>(model, x.size(), x_d);
   EXPECT_TRUE(std::isnan(y.back())) << "NaN must stay NaN";
   y.pop_back();
   x.pop_back();
   ExpectExact(y, ToFp16(x), "Cast to FLOAT16 and back");
}

// MatMul then Add, both FLOAT16 results: the product rounds before the bias is added (a fused
// MatMul + Add would round once and differ).
TEST_F(QuantizationAlpakaTest, FP16MatMulAddRoundsEachResult)
{
   constexpr std::size_t M = 8, K = 16, N = 16;
   const auto x = Input(M * K, 0.3f);
   const auto x16 = ToFp16(x);
   std::vector<float> expected(M * N);
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
         double acc = 0.0;
         for (std::size_t k = 0; k < K; ++k)
            acc += static_cast<double>(x16[m * K + k]) * W(k * N + n);
         expected[m * N + n] = Fp16Result(static_cast<double>(Fp16Result(acc)) + B(n));
      }
   auto x_d = ToDevice(x);
   SOFIE_FP16_MatMul_Add::Session<Gpu> model("FP16_MatMul_Add_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "fp16 MatMul + Add");
}

// Gemm with transB and an fp16 bias: one FLOAT16 result, which is also the graph output.
TEST_F(QuantizationAlpakaTest, FP16GemmBiasMatchesExactReference)
{
   constexpr std::size_t M = 8, K = 16, N = 24;
   const auto x = Input(M * K, 0.3f);
   const auto x16 = ToFp16(x);
   std::vector<float> expected(M * N);
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
         double acc = B(n);
         for (std::size_t k = 0; k < K; ++k)
            acc += static_cast<double>(x16[m * K + k]) * W(n * K + k);
         expected[m * N + n] = Fp16Result(acc);
      }
   auto x_d = ToDevice(x);
   SOFIE_FP16_Gemm_Bias::Session<Gpu> model("FP16_Gemm_Bias_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "fp16 Gemm + bias");
}

// q @ q^T on two runtime fp16 operands. Operands are multiples of 3/8 (exact in fp16); the sums
// need up to 15 significant bits, exact in float accumulation, so the fp16 result rounds.
TEST_F(QuantizationAlpakaTest, FP16BatchedMatMulMatchesExactReference)
{
   constexpr std::size_t BH = 2 * 4, T = 8, D = 16;
   std::vector<float> q(BH * T * D);
   for (std::size_t i = 0; i < q.size(); ++i)
      q[i] = (static_cast<float>((i * 13 + 5) % 31) - 15.0f) * 0.375f;
   std::vector<float> expected(BH * T * T);
   for (std::size_t bh = 0; bh < BH; ++bh)
      for (std::size_t i = 0; i < T; ++i)
         for (std::size_t j = 0; j < T; ++j) {
            double acc = 0.0;
            for (std::size_t d = 0; d < D; ++d)
               acc += static_cast<double>(q[(bh * T + i) * D + d]) * q[(bh * T + j) * D + d];
            expected[(bh * T + i) * T + j] = Fp16Result(acc);
         }
   auto q_d = ToDevice(q);
   SOFIE_FP16_BatchedMatMul::Session<Gpu> model("FP16_BatchedMatMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), q_d), expected, "fp16 batched MatMul");
}

// Conv2D 3x3, padding 1, fp16 weight and bias: im2col + the fp16 GEMM, and the depthwise
// direct kernel.
TEST_F(QuantizationAlpakaTest, FP16ConvMatchesExactReference)
{
   constexpr std::size_t C = 4, HW = 8, KS = 3;
   const auto x = Input(C * HW * HW, 0.15f);
   const auto x16 = ToFp16(x);
   auto x_d = ToDevice(x);

   auto expectedFor = [&](std::size_t outChannels, std::size_t groupChannels) {
      std::vector<float> y(outChannels * HW * HW);
      const std::size_t outPerGroup = outChannels / (C / groupChannels);
      for (std::size_t oc = 0; oc < outChannels; ++oc)
         for (std::size_t oh = 0; oh < HW; ++oh)
            for (std::size_t ow = 0; ow < HW; ++ow) {
               double acc = B(oc);
               for (std::size_t c = 0; c < groupChannels; ++c)
                  for (std::size_t kh = 0; kh < KS; ++kh)
                     for (std::size_t kw = 0; kw < KS; ++kw) {
                        const long long ih = static_cast<long long>(oh + kh) - 1, iw = static_cast<long long>(ow + kw) - 1;
                        if (ih < 0 || iw < 0 || ih >= static_cast<long long>(HW) || iw >= static_cast<long long>(HW))
                           continue;
                        const std::size_t ic = (oc / outPerGroup) * groupChannels + c;
                        acc += static_cast<double>(x16[(ic * HW + ih) * HW + iw]) *
                               W(((oc * groupChannels + c) * KS + kh) * KS + kw);
                     }
               y[(oc * HW + oh) * HW + ow] = Fp16Result(acc);
            }
      return y;
   };
   SOFIE_FP16_Conv::Session<Gpu> conv("FP16_Conv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(conv, 8 * HW * HW, x_d), expectedFor(8, C), "fp16 Conv (im2col)");
   SOFIE_FP16_DepthwiseConv::Session<Gpu> depthwise("FP16_DepthwiseConv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(depthwise, C * HW * HW, x_d), expectedFor(C, 1), "fp16 depthwise Conv");
}

// Add and Mul with an fp16 [1, 16] constant broadcast over rows, and Gather from an fp16 table.
TEST_F(QuantizationAlpakaTest, FP16ElementwiseAndGatherMatchExactReference)
{
   constexpr std::size_t rows = 8, cols = 16;
   const auto x = Input(rows * cols, 0.37f);
   const auto x16 = ToFp16(x);
   std::vector<float> sum(x.size()), product(x.size());
   for (std::size_t i = 0; i < x.size(); ++i) {
      sum[i] = Fp16Result(static_cast<double>(x16[i]) + B(i % cols));
      product[i] = Fp16Result(static_cast<double>(x16[i]) * (1.25 + static_cast<double>(i % cols % 3) * 0.5));
   }
   auto x_d = ToDevice(x);
   SOFIE_FP16_NativeElementwiseAdd::Session<Gpu> add("FP16_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(add, x.size(), x_d), sum, "fp16 Add");
   SOFIE_FP16_NativeElementwiseMul::Session<Gpu> mul("FP16_NativeElementwiseMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(mul, x.size(), x_d), product, "fp16 Mul");

   const std::vector<std::int64_t> indices{4, 0, -1};
   std::vector<float> gathered;
   for (std::int64_t index : indices) {
      const std::size_t row = static_cast<std::size_t>(index < 0 ? index + 6 : index);
      for (std::size_t c = 0; c < 4; ++c)
         gathered.push_back(W(row * 4 + c) * 1.5f);
   }
   auto indices_d = ToDevice(indices);
   SOFIE_FP16_GatherTable::Session<Gpu> gather("FP16_GatherTable_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(gather, gathered.size(), indices_d), gathered, "fp16 table Gather");
}

// Cast -> Reshape [4, 64] -> Transpose -> MatMul: the fp16 codes move through the data movement.
TEST_F(QuantizationAlpakaTest, FP16MovementCarrierMatchesExactReference)
{
   constexpr std::size_t rows = 4, cols = 64, N = 4;
   const auto x = Input(8 * 32, 0.3f);
   const auto x16 = ToFp16(x);
   std::vector<float> expected(cols * N);
   for (std::size_t c = 0; c < cols; ++c)
      for (std::size_t n = 0; n < N; ++n) {
         double acc = 0.0;
         for (std::size_t r = 0; r < rows; ++r)
            acc += static_cast<double>(x16[r * cols + c]) * W(r * N + n);
         expected[c * N + n] = Fp16Result(acc);
      }
   auto x_d = ToDevice(x);
   SOFIE_FP16_MovementCarrier::Session<Gpu> model("FP16_MovementCarrier_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "fp16 through Reshape / Transpose");
}

// LayerNormalization and Softmax on fp16 rows, each writing an fp16 output (snapped / codes);
// the internal float arithmetic differs from the reference's double, so within one fp16 ulp.
TEST_F(QuantizationAlpakaTest, FP16NormalizationsWithinOneUlp)
{
   constexpr std::size_t rows = 8, cols = 32;
   const auto x = Input(rows * cols, 0.21f);
   const auto x16 = ToFp16(x);
   std::vector<float> layerNorm(x.size()), softmax(x.size());
   for (std::size_t r = 0; r < rows; ++r) {
      double mean = 0.0, var = 0.0, rowMax = -1e300, sum = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
         mean += x16[r * cols + c] / static_cast<double>(cols);
         rowMax = std::max(rowMax, static_cast<double>(x16[r * cols + c]));
      }
      for (std::size_t c = 0; c < cols; ++c) {
         const double d = x16[r * cols + c] - mean;
         var += d * d / static_cast<double>(cols);
         sum += std::exp(x16[r * cols + c] - rowMax);
      }
      for (std::size_t c = 0; c < cols; ++c) {
         const double gamma = 1.0 + static_cast<double>(c % 4) * 0.25, beta = B(c) * 0.25;
         layerNorm[r * cols + c] = static_cast<float>(
            RoundToFp16((x16[r * cols + c] - mean) / std::sqrt(var + 1e-5) * gamma + beta));
         softmax[r * cols + c] = static_cast<float>(RoundToFp16(std::exp(x16[r * cols + c] - rowMax) / sum));
      }
   }
   auto x_d = ToDevice(x);
   SOFIE_FP16_LayerNorm::Session<Gpu> ln("FP16_LayerNorm_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinFp16Ulps(Infer<float>(ln, x.size(), x_d), layerNorm, 1.0, "fp16 LayerNormalization");
   SOFIE_FP16_Softmax::Session<Gpu> sm("FP16_Softmax_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinFp16Ulps(Infer<float>(sm, x.size(), x_d), softmax, 1.0, "fp16 Softmax");
}

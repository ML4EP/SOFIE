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
#include "FP16_NativeElementwiseSub_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_NativeElementwiseDiv_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_GatherTable_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_MovementCarrier_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_LayerNorm_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_Softmax_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_HalfMLP_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_Residual_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_Gelu_FromONNX_GPU_ALPAKA.hxx"

#include "SOFIE/quantization/spec/RQuantization_Codec.hxx"

#include <iostream>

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

// MatMul then Add of a constant bias: the parser fuses the pair into one Gemm, so the result
// rounds to fp16 once, as ONNX Runtime computes it. Rounding the product first differs here.
TEST_F(QuantizationAlpakaTest, FP16MatMulAddRoundsOnce)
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
         expected[m * N + n] = Fp16Result(acc + B(n));
      }
   auto x_d = ToDevice(x);
   SOFIE_FP16_MatMul_Add::Session<Gpu> model("FP16_MatMul_Add_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "fp16 MatMul + Add");
}

// Gemm with transB and an fp16 bias: one FLOAT16 result, which is also the graph output and so
// is returned as its fp16 bits (the declared type).
TEST_F(QuantizationAlpakaTest, FP16GemmBiasMatchesExactReference)
{
   constexpr std::size_t M = 8, K = 16, N = 24;
   const auto x = Input(M * K, 0.3f);
   const auto x16 = ToFp16(x);
   std::vector<std::uint16_t> expected(M * N);
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
         double acc = B(n);
         for (std::size_t k = 0; k < K; ++k)
            acc += static_cast<double>(x16[m * K + k]) * W(n * K + k);
         expected[m * N + n] = Fp16Bits(Fp16Result(acc));
      }
   auto x_d = ToDevice(x);
   SOFIE_FP16_Gemm_Bias::Session<Gpu> model("FP16_Gemm_Bias_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::uint16_t>(model, expected.size(), x_d), expected, "fp16 Gemm + bias (fp16 output)");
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

// Add, Sub, Mul and Div with an fp16 [1, 16] constant broadcast over rows, and Gather from an fp16
// table. Each result is computed exactly (Div: correctly rounded to float) and rounded to fp16
// once; the divisors 1.25, 1.75 and 2.25 make most quotients round.
TEST_F(QuantizationAlpakaTest, FP16ElementwiseAndGatherMatchExactReference)
{
   constexpr std::size_t rows = 8, cols = 16;
   const auto x = Input(rows * cols, 0.37f);
   const auto x16 = ToFp16(x);
   std::vector<float> sum(x.size()), difference(x.size()), product(x.size()), quotient(x.size());
   for (std::size_t i = 0; i < x.size(); ++i) {
      const double factor = 1.25 + static_cast<double>(i % cols % 3) * 0.5;
      sum[i] = Fp16Result(static_cast<double>(x16[i]) + B(i % cols));
      difference[i] = Fp16Result(static_cast<double>(x16[i]) - B(i % cols));
      product[i] = Fp16Result(static_cast<double>(x16[i]) * factor);
      quotient[i] = Fp16Result(static_cast<double>(x16[i]) / factor);
   }
   auto x_d = ToDevice(x);
   SOFIE_FP16_NativeElementwiseAdd::Session<Gpu> add("FP16_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(add, x.size(), x_d), sum, "fp16 Add");
   SOFIE_FP16_NativeElementwiseMul::Session<Gpu> mul("FP16_NativeElementwiseMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(mul, x.size(), x_d), product, "fp16 Mul");
   SOFIE_FP16_NativeElementwiseSub::Session<Gpu> sub("FP16_NativeElementwiseSub_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(sub, x.size(), x_d), difference, "fp16 Sub");
   SOFIE_FP16_NativeElementwiseDiv::Session<Gpu> div("FP16_NativeElementwiseDiv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(div, x.size(), x_d), quotient, "fp16 Div");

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

namespace {
// The HalfMLP's second layer: fine fractions, exact in fp16 (emit_fp16_half_mlp).
double W2(std::size_t i)
{
   return W(i) + (static_cast<double>((i * 3) % 7) - 3.0) * 0x1p-8;
}
double B2(std::size_t n)
{
   return B(n) + (static_cast<double>((n * 5) % 7) - 3.0) * 0x1p-5;
}
} // namespace

// The shape of a torch `model.half()` export: FLOAT16 graph input, weights and outputs. The session
// takes and returns fp16 bits; both MatMuls run as fp16 GEMMs and Softmax reads fp16 codes.
TEST_F(QuantizationAlpakaTest, FP16HalfModelTakesAndReturnsFp16)
{
   constexpr std::size_t M = 8, K = 16, H = 32, N = 8;
   // Multiples of 1/4: exact in fp16, and every float accumulation below stays exact.
   std::vector<double> x(M * K);
   std::vector<std::uint16_t> xBits(x.size());
   for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = (static_cast<double>((i * 5 + 1) % 23) - 11.0) * 0.25;
      xBits[i] = Fp16Bits(x[i]);
   }
   std::vector<double> hidden(M * H);
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t h = 0; h < H; ++h) {
         double acc = 0.0;
         for (std::size_t k = 0; k < K; ++k)
            acc += x[m * K + k] * W(k * H + h);
         // MatMul + Add round once (one fused Gemm), then Relu.
         hidden[m * H + h] = std::max(Fp16Result(acc + B(h)), 0.0f);
      }
   std::vector<double> y(M * N);
   std::vector<std::uint16_t> yBits(M * N);
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
         double acc = 0.0;
         for (std::size_t h = 0; h < H; ++h)
            acc += hidden[m * H + h] * W2(h * N + n);
         // Rounding once, not the product and then the sum, matters for 9 of these 64 outputs.
         y[m * N + n] = Fp16Result(acc + B2(n));
         yBits[m * N + n] = Fp16Bits(y[m * N + n]);
      }
   std::vector<float> p(M * N);
   for (std::size_t m = 0; m < M; ++m) {
      double rowMax = -1e300, sum = 0.0;
      for (std::size_t n = 0; n < N; ++n)
         rowMax = std::max(rowMax, y[m * N + n]);
      for (std::size_t n = 0; n < N; ++n)
         sum += std::exp(y[m * N + n] - rowMax);
      for (std::size_t n = 0; n < N; ++n)
         p[m * N + n] = static_cast<float>(RoundToFp16(std::exp(y[m * N + n] - rowMax) / sum));
   }

   auto x_d = ToDevice(xBits);
   SOFIE_FP16_HalfMLP::Session<Gpu> model("FP16_HalfMLP_FromONNX_GPU_ALPAKA.dat");
   auto outputs = model.infer(x_d);
   ExpectExact(ReadBack<std::uint16_t>(outputs[0], M * N), yBits, "fp16 MLP output y (fp16 bits)");
   const auto pBits = ReadBack<std::uint16_t>(outputs[1], M * N);
   std::vector<float> pValues(pBits.size());
   for (std::size_t i = 0; i < pBits.size(); ++i)
      pValues[i] = static_cast<float>(Fp16Value(pBits[i]));
   ExpectWithinFp16Ulps(pValues, p, 1.0, "fp16 Softmax output p");
}

// Residual blocks (emit_fp16_residual): each GEMM absorbs the residual Add that follows it.
// Bias-free: r = Relu(x16 @ w1 + x16), y = r @ w2 + r, the sum rounded to fp16 once. With a bias:
// z = Gemm(r, w3^T, b3) + r and t = r @ w2 + b3 + r. cuBLASLt rounds those after the residual and
// again after the bias; a single rounding (SOFIE's epilogue kernel, sofieBLAS's fallback) is
// accepted too, but not ONNX Runtime's order (the bias, then the residual). u is y's computation
// delivered as float, so its GEMM adds the residual in SOFIE's epilogue kernel. x is a multiple
// of 1/4 and every float sum is exact, so the references compare bit for bit.
TEST_F(QuantizationAlpakaTest, FP16ResidualAddFoldsIntoTheGemm)
{
   constexpr std::size_t M = 8, K = 16;
   std::vector<float> x(M * K);
   for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 23) - 11.0f) * 0.25f;
   std::vector<double> r(M * K);
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < K; ++n) {
         double acc = 0.0;
         for (std::size_t k = 0; k < K; ++k)
            acc += static_cast<double>(x[m * K + k]) * W(k * K + n);
         r[m * K + n] = std::max(Fp16Result(acc + x[m * K + n]), 0.0f);
      }
   std::vector<std::uint16_t> y(M * K);
   std::vector<float> u(M * K), zOnce(M * K), zResidualFirst(M * K), tOnce(M * K), tResidualFirst(M * K);
   std::size_t yDiffers = 0, zOrtDiffers = 0, tOrtDiffers = 0;
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < K; ++n) {
         const std::size_t i = m * K + n;
         double mm = 0.0, gemm = 0.0;
         for (std::size_t k = 0; k < K; ++k) {
            mm += r[m * K + k] * W2(k * K + n);
            gemm += r[m * K + k] * W2(n * K + k);
         }
         const double res = r[i];
         const float yOnce = Fp16Result(mm + res);
         yDiffers += yOnce != Fp16Result(static_cast<double>(Fp16Result(mm)) + res);
         y[i] = Fp16Bits(yOnce);
         u[i] = yOnce;
         // The accepted results with a bias, and ONNX Runtime's, which the fold must not give.
         auto orders = [&](double product, float &once, float &residualFirst) {
            once = Fp16Result(product + res + B2(n));
            residualFirst = Fp16Result(static_cast<double>(Fp16Result(product + res)) + B2(n));
            const float ort = Fp16Result(static_cast<double>(Fp16Result(product + B2(n))) + res);
            return ort != once && ort != residualFirst;
         };
         zOrtDiffers += orders(gemm, zOnce[i], zResidualFirst[i]);
         tOrtDiffers += orders(mm, tOnce[i], tResidualFirst[i]);
      }
   // The order of the roundings changes some outputs, so the test tells them apart.
   EXPECT_GT(yDiffers, 0u);
   EXPECT_GT(zOrtDiffers, 0u);
   EXPECT_GT(tOrtDiffers, 0u);

   auto x_d = ToDevice(x);
   SOFIE_FP16_Residual::Session<Gpu> model("FP16_Residual_FromONNX_GPU_ALPAKA.dat");
   auto outputs = model.infer(x_d);
   ExpectExact(ReadBack<std::uint16_t>(std::get<0>(outputs), M * K), y, "bias-free residual blocks, rounded once");
   auto expectEither = [&](const std::vector<std::uint16_t> &got, const std::vector<float> &once,
                           const std::vector<float> &residualFirst, const char *what) {
      for (std::size_t i = 0; i < got.size(); ++i)
         EXPECT_TRUE(got[i] == Fp16Bits(once[i]) || got[i] == Fp16Bits(residualFirst[i]))
            << what << " at " << i << ": got 0x" << std::hex << got[i] << ", rounded once 0x" << Fp16Bits(once[i])
            << ", residual first 0x" << Fp16Bits(residualFirst[i]) << std::dec;
   };
   expectEither(ReadBack<std::uint16_t>(std::get<1>(outputs), M * K), zOnce, zResidualFirst,
                "Gemm with a bias and a residual");
   expectEither(ReadBack<std::uint16_t>(std::get<2>(outputs), M * K), tOnce, tResidualFirst,
                "MatMul, bias Add and a residual");
   ExpectExact(ReadBack<float>(std::get<3>(outputs), M * K), u, "bias-free residual block through the epilogue kernel");
}

namespace {
// Runs the codec's fp16 functions on the device, where CUDA uses the hardware conversions.
struct Fp16CodecKernel {
   template <typename TAcc>
   ALPAKA_FN_ACC void operator()(TAcc const &acc, float const *in, std::uint16_t *encoded, float *decoded,
                                 std::size_t n) const
   {
      auto const i = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
      if (i < n)
         encoded[i] = SOFIE::QuantCodec::EncodeFp16Scaled(static_cast<double>(in[i]), 1.0);
      if (i < 65536)
         decoded[i] = SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(i));
   }
};
} // namespace

// Gelu as torch exports it from a `model.half()` network (emit_fp16_gelu):
// y = x * 0.5 * (1 + Erf(x / sqrt(2))), every node FLOAT16. The reference follows ONNX Runtime:
// each node computes in float from fp16 operands and rounds to fp16. The device erf may differ
// from the host's by a float ulp, which can move a result by one fp16 ulp.
TEST_F(QuantizationAlpakaTest, FP16GeluWithinOneUlp)
{
   constexpr std::size_t rows = 8, cols = 64;
   const float sqrt2 = 1.4140625f;   // sqrt(2) as stored in fp16
   std::vector<std::uint16_t> xBits(rows * cols);
   std::vector<float> y(xBits.size());
   for (std::size_t i = 0; i < xBits.size(); ++i) {
      // fp16 values in about [-6, 6], fine fractions included.
      const auto x = static_cast<float>(RoundToFp16((static_cast<double>((i * 37) % 1001) - 500.0) / 83.0));
      xBits[i] = Fp16Bits(x);
      const auto d = static_cast<float>(RoundToFp16(x / sqrt2));
      const auto e = static_cast<float>(RoundToFp16(std::erf(d)));
      const auto a = static_cast<float>(RoundToFp16(e + 1.0f));
      const auto m = static_cast<float>(RoundToFp16(x * a));
      y[i] = static_cast<float>(RoundToFp16(m * 0.5f));
   }
   auto x_d = ToDevice(xBits);
   SOFIE_FP16_Gelu::Session<Gpu> model("FP16_Gelu_FromONNX_GPU_ALPAKA.dat");
   const auto yBits = Infer<std::uint16_t>(model, y.size(), x_d);
   std::vector<float> yValues(yBits.size());
   std::size_t exact = 0;
   for (std::size_t i = 0; i < yBits.size(); ++i) {
      yValues[i] = static_cast<float>(Fp16Value(yBits[i]));
      exact += yValues[i] == y[i];
   }
   ExpectWithinFp16Ulps(yValues, y, 1.0, "fp16 Gelu");
   std::cout << "fp16 Gelu: " << exact << " of " << y.size() << " outputs match the reference exactly\n";
}

// The device conversions (cvt on CUDA) agree with the portable host codec: every fp16 bit
// pattern decodes to the same value, and every fp16 value, every midpoint between neighbours
// and the floats either side of it encode to the same bits (NaN payloads aside).
TEST_F(QuantizationAlpakaTest, FP16DeviceCodecMatchesHostCodec)
{
   std::vector<float> in;
   for (std::uint32_t bits = 0; bits < 0x7C00u; ++bits)
      for (double sign : {1.0, -1.0}) {
         const double value = sign * SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(bits));
         const double next = sign * SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(bits + 1));
         const auto midpoint = static_cast<float>(std::isinf(next) ? sign * 65520.0 : (value + next) / 2.0);
         if (value != 0.0)
            in.push_back(static_cast<float>(value));
         in.push_back(midpoint);
         in.push_back(std::nextafter(midpoint, 0.0f));
         in.push_back(std::nextafter(midpoint, 2.0f * midpoint));
      }
   in.push_back(std::numeric_limits<float>::infinity());
   in.push_back(-1e30f);

   auto in_d = ToDevice(in);
   auto encoded_d = alpaka::allocBuf<std::uint16_t, Idx>(device, Ext1D::all(in.size()));
   auto decoded_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{65536}));
   using TestAcc = alpaka::TagToAcc<Gpu, alpaka::DimInt<1>, Idx>;
   const Idx threads = std::max<Idx>(in.size(), 65536);
   alpaka::exec<TestAcc>(queue, sofie_workdiv(alpaka::Vec<alpaka::DimInt<1>, Idx>::all(threads)), Fp16CodecKernel{},
                         alpaka::getPtrNative(in_d), alpaka::getPtrNative(encoded_d), alpaka::getPtrNative(decoded_d),
                         in.size());

   const auto decoded = ReadBack<float>(decoded_d, 65536);
   std::size_t decodeMismatches = 0;
   for (std::uint32_t bits = 0; bits < 65536; ++bits) {
      const float host = SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(bits));
      const bool same = std::isnan(host) ? std::isnan(decoded[bits]) : decoded[bits] == host;
      if (!same && ++decodeMismatches <= 5)
         ADD_FAILURE() << "decode 0x" << std::hex << bits << ": device " << decoded[bits] << ", host " << host;
   }
   EXPECT_EQ(decodeMismatches, 0u);

   const auto encoded = ReadBack<std::uint16_t>(encoded_d, in.size());
   std::vector<std::uint16_t> host(in.size());
   for (std::size_t i = 0; i < in.size(); ++i)
      host[i] = SOFIE::QuantCodec::EncodeFp16Scaled(static_cast<double>(in[i]), 1.0);
   ExpectExact(encoded, host, "device fp16 encode vs host codec");
}

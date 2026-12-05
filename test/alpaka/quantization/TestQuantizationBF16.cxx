// Mirrors the FP16 execution tests, using independently rounded float32 references.
#include "QuantizationTestFixture.hxx"
#include "SOFIE/quantization/spec/RQuantization_Codec.hxx"

#include "BF16_CastRoundTrip_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_Gemm_Bias_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_Gemm_Scaled_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_MatMul_Add_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_BatchedMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_BatchedCodes_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_Conv_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_DepthwiseConv_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_NativeElementwiseMul_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_GatherTable_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_MovementCarrier_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_LayerNorm_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_Softmax_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_Chain_FromONNX_GPU_ALPAKA.hxx"
#include "BF16_MixedFormats_FromONNX_GPU_ALPAKA.hxx"

#include <bit>

namespace {
std::uint16_t Bf16Bits(float value)
{
   auto bits = std::bit_cast<std::uint32_t>(value);
   if (std::isnan(value))
      return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
   return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

float Bf16Value(std::uint16_t bits)
{
   return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

float Bf16Round(float value) { return Bf16Value(Bf16Bits(value)); }

double Bf16Ulp(double value)
{
   const double magnitude = std::fabs(value);
   const int exponent = magnitude == 0.0 ? -126 : std::max(static_cast<int>(std::floor(std::log2(magnitude))), -126);
   return std::ldexp(1.0, exponent - 7);
}

void ExpectWithinBf16Ulps(const std::vector<float> &actual, const std::vector<float> &expected, double ulps,
                          const std::string &what)
{
   ASSERT_EQ(actual.size(), expected.size()) << what;
   std::size_t mismatches = 0;
   for (std::size_t i = 0; i < expected.size(); ++i) {
      if (std::fabs(static_cast<double>(actual[i]) - expected[i]) <= ulps * Bf16Ulp(expected[i]))
         continue;
      if (++mismatches <= 5)
         ADD_FAILURE() << what << ": at i=" << i << " got " << actual[i] << ", expected " << expected[i];
   }
   EXPECT_EQ(mismatches, 0u) << what << ": " << mismatches << " of " << expected.size()
                             << " elements more than " << ulps << " bf16 ulp from the reference";
}

float W(std::size_t i) { return (static_cast<float>((i * 7 + 5) % 11) - 5.f) * 0.25f; }
float B(std::size_t i) { return (static_cast<float>((i * 5 + 1) % 9) - 4.f) * 0.5f; }

std::vector<float> Input(std::size_t n, float step = 0.3f)
{
   std::vector<float> x(n);
   for (std::size_t i = 0; i < n; ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 23) - 11.f) * step;
   return x;
}

std::vector<float> ToBf16(const std::vector<float> &x)
{
   std::vector<float> r(x.size());
   for (std::size_t i = 0; i < x.size(); ++i)
      r[i] = Bf16Round(x[i]);
   return r;
}

struct Bf16CodecKernel {
   template <typename TAcc>
   ALPAKA_FN_ACC void operator()(TAcc const &acc, float const *in, std::uint16_t *encoded,
                                 float *decoded, std::size_t n) const
   {
      const auto i = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
      if (i < n)
         encoded[i] = SOFIE::QuantCodec::EncodeBf16Scaled(static_cast<double>(in[i]), 1.0);
      if (i < 65536)
         decoded[i] = SOFIE::QuantCodec::DecodeBf16(static_cast<std::uint16_t>(i));
   }
};
} // namespace

TEST_F(QuantizationAlpakaTest, BF16CastRoundTrip)
{
   auto x = Input(64);
   x[0] = 1.f + 0x1p-8f;
   x[1] = 1.f + 3 * 0x1p-8f;
   x[2] = -0.f;
   x[3] = 0x1p-133f;
   x[4] = INFINITY;
   std::vector<float> expected;
   for (float value : x)
      expected.push_back(Bf16Round(value));
   auto xd = ToDevice(x);
   SOFIE_BF16_CastRoundTrip::Session<Gpu> model("BF16_CastRoundTrip_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, x.size(), xd), expected, "BF16 Cast");
}

TEST_F(QuantizationAlpakaTest, BF16GemmDirectAndScaled)
{
   const auto x = Input(8 * 16);
   auto xd = ToDevice(x);
   std::vector<std::uint16_t> expected(8 * 24), scaled(expected.size());
   for (std::size_t m = 0; m < 8; ++m)
      for (std::size_t n = 0; n < 24; ++n) {
         float sum = 0.f;
         for (std::size_t k = 0; k < 16; ++k)
            sum += Bf16Round(x[m * 16 + k]) * W(n * 16 + k);
         expected[m * 24 + n] = Bf16Bits(sum + B(n));
         const float scaledBias = static_cast<float>(static_cast<double>(0.3f) * B(n));
         scaled[m * 24 + n] =
            Bf16Bits(static_cast<float>(0.75 * static_cast<double>(sum) + static_cast<double>(scaledBias)));
      }
   SOFIE_BF16_Gemm_Bias::Session<Gpu> direct("BF16_Gemm_Bias_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::uint16_t>(direct, expected.size(), xd), expected, "BF16 direct output");
   SOFIE_BF16_Gemm_Scaled::Session<Gpu> separate("BF16_Gemm_Scaled_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::uint16_t>(separate, scaled.size(), xd), scaled, "BF16 accumulator and epilogue");
}

TEST_F(QuantizationAlpakaTest, BF16MatMulBiasRelu)
{
   const auto x = Input(128);
   std::vector<float> expected(128);
   for (std::size_t m = 0; m < 8; ++m)
      for (std::size_t n = 0; n < 16; ++n) {
         float sum = 0.f;
         for (std::size_t k = 0; k < 16; ++k)
            sum += Bf16Round(x[m * 16 + k]) * W(k * 16 + n);
         expected[m * 16 + n] = std::max(Bf16Round(sum + B(n)), 0.f);
      }
   auto xd = ToDevice(x);
   SOFIE_BF16_MatMul_Add::Session<Gpu> model("BF16_MatMul_Add_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), xd), expected, "BF16 fused bias and Relu");
}

TEST_F(QuantizationAlpakaTest, BF16BatchedMatMul)
{
   const auto q = Input(8 * 8 * 16);
   std::vector<float> expected(8 * 8 * 8);
   for (std::size_t batch = 0; batch < 8; ++batch)
      for (std::size_t i = 0; i < 8; ++i)
         for (std::size_t j = 0; j < 8; ++j) {
            float sum = 0.f;
            for (std::size_t k = 0; k < 16; ++k)
               sum += Bf16Round(q[(batch * 8 + i) * 16 + k]) * Bf16Round(q[(batch * 8 + j) * 16 + k]);
            expected[(batch * 8 + i) * 8 + j] = Bf16Round(sum);
         }
   auto qd = ToDevice(q);
   SOFIE_BF16_BatchedMatMul::Session<Gpu> model("BF16_BatchedMatMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), qd), expected, "BF16 batched runtime operands");
   std::vector<std::uint16_t> expectedCodes;
   for (float value : expected)
      expectedCodes.push_back(Bf16Bits(value));
   SOFIE_BF16_BatchedCodes::Session<Gpu> codes("BF16_BatchedCodes_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::uint16_t>(codes, expectedCodes.size(), qd), expectedCodes, "BF16 batched codes output");
}

TEST_F(QuantizationAlpakaTest, BF16ConvAndDepthwiseConv)
{
   constexpr std::size_t C = 4, HW = 8, KS = 3;
   const auto x = Input(C * HW * HW, 0.15f);
   const auto xb = ToBf16(x);
   auto xd = ToDevice(x);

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
                        const long long ih = static_cast<long long>(oh + kh) - 1;
                        const long long iw = static_cast<long long>(ow + kw) - 1;
                        if (ih < 0 || iw < 0 || ih >= static_cast<long long>(HW) || iw >= static_cast<long long>(HW))
                           continue;
                        const std::size_t ic = (oc / outPerGroup) * groupChannels + c;
                        acc += static_cast<double>(xb[(ic * HW + ih) * HW + iw]) *
                               W(((oc * groupChannels + c) * KS + kh) * KS + kw);
                     }
               y[(oc * HW + oh) * HW + ow] = Bf16Round(static_cast<float>(acc));
            }
      return y;
   };
   SOFIE_BF16_Conv::Session<Gpu> conv("BF16_Conv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(conv, 8 * HW * HW, xd), expectedFor(8, C), "BF16 Conv (im2col)");
   SOFIE_BF16_DepthwiseConv::Session<Gpu> depthwise("BF16_DepthwiseConv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(depthwise, C * HW * HW, xd), expectedFor(C, 1), "BF16 depthwise Conv");
}

TEST_F(QuantizationAlpakaTest, BF16ElementwiseAndGather)
{
   constexpr std::size_t rows = 8, cols = 16;
   const auto x = Input(rows * cols, 0.37f);
   const auto xb = ToBf16(x);
   std::vector<float> sum(x.size()), product(x.size());
   for (std::size_t i = 0; i < x.size(); ++i) {
      sum[i] = Bf16Round(static_cast<float>(static_cast<double>(xb[i]) + B(i % cols)));
      product[i] = Bf16Round(static_cast<float>(static_cast<double>(xb[i]) * (1.25 + static_cast<double>(i % cols % 3) * 0.5)));
   }
   auto xd = ToDevice(x);
   SOFIE_BF16_NativeElementwiseAdd::Session<Gpu> add("BF16_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(add, x.size(), xd), sum, "BF16 Add");
   SOFIE_BF16_NativeElementwiseMul::Session<Gpu> mul("BF16_NativeElementwiseMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(mul, x.size(), xd), product, "BF16 Mul");

   const std::vector<std::int64_t> indices{4, 0, -1};
   std::vector<float> gathered;
   for (std::int64_t index : indices) {
      const std::size_t row = static_cast<std::size_t>(index < 0 ? index + 6 : index);
      for (std::size_t c = 0; c < 4; ++c)
         gathered.push_back(W(row * 4 + c) * 1.5f);
   }
   auto indices_d = ToDevice(indices);
   SOFIE_BF16_GatherTable::Session<Gpu> gather("BF16_GatherTable_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(gather, gathered.size(), indices_d), gathered, "BF16 table Gather");
}

TEST_F(QuantizationAlpakaTest, BF16Movement)
{
   const auto x = Input(256);
   std::vector<float> expected(256);
   for (std::size_t i = 0; i < 64; ++i)
      for (std::size_t n = 0; n < 4; ++n) {
         float sum = 0.f;
         for (std::size_t k = 0; k < 4; ++k)
            sum += Bf16Round(x[k * 64 + i]) * W(k * 4 + n);
         expected[i * 4 + n] = Bf16Round(sum);
      }
   auto xd = ToDevice(x);
   SOFIE_BF16_MovementCarrier::Session<Gpu> model("BF16_MovementCarrier_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), xd), expected, "BF16 movement carrier");
}

TEST_F(QuantizationAlpakaTest, BF16NormalizationsWithinOneUlp)
{
   constexpr std::size_t rows = 8, cols = 32;
   const auto x = Input(rows * cols, 0.21f);
   const auto xb = ToBf16(x);
   std::vector<float> layerNorm(x.size()), softmax(x.size());
   for (std::size_t r = 0; r < rows; ++r) {
      double mean = 0.0, var = 0.0, rowMax = -1e300, sum = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
         mean += xb[r * cols + c] / static_cast<double>(cols);
         rowMax = std::max(rowMax, static_cast<double>(xb[r * cols + c]));
      }
      for (std::size_t c = 0; c < cols; ++c) {
         const double d = xb[r * cols + c] - mean;
         var += d * d / static_cast<double>(cols);
         sum += std::exp(xb[r * cols + c] - rowMax);
      }
      for (std::size_t c = 0; c < cols; ++c) {
         const double gamma = 1.0 + static_cast<double>(c % 4) * 0.25, beta = B(c) * 0.25;
         layerNorm[r * cols + c] =
            Bf16Round(static_cast<float>((xb[r * cols + c] - mean) / std::sqrt(var + 1e-5) * gamma + beta));
         softmax[r * cols + c] = Bf16Round(static_cast<float>(std::exp(xb[r * cols + c] - rowMax) / sum));
      }
   }
   auto xd = ToDevice(x);
   SOFIE_BF16_LayerNorm::Session<Gpu> ln("BF16_LayerNorm_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinBf16Ulps(Infer<float>(ln, x.size(), xd), layerNorm, 1.0, "BF16 LayerNormalization");
   SOFIE_BF16_Softmax::Session<Gpu> sm("BF16_Softmax_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinBf16Ulps(Infer<float>(sm, x.size(), xd), softmax, 1.0, "BF16 Softmax");
}

TEST_F(QuantizationAlpakaTest, BF16NativeChainRoundsIntermediateResults)
{
   const auto x = Input(16);
   std::vector<std::uint16_t> codes, expected(16);
   for (float value : x)
      codes.push_back(Bf16Bits(value));
   std::vector<float> hidden(16);
   for (std::size_t m = 0; m < 2; ++m)
      for (std::size_t n = 0; n < 8; ++n) {
         float sum = 0.f;
         for (std::size_t k = 0; k < 8; ++k)
            sum += Bf16Value(codes[m * 8 + k]) * W(k * 8 + n) / 4;
         hidden[m * 8 + n] = std::max(Bf16Round(sum + B(n) / 8), 0.f);
      }
   for (std::size_t m = 0; m < 2; ++m)
      for (std::size_t n = 0; n < 8; ++n) {
         float sum = 0.f;
         for (std::size_t k = 0; k < 8; ++k)
            sum += hidden[m * 8 + k] * W(k * 8 + n) / 4;
         expected[m * 8 + n] = Bf16Bits(sum + B(n) / 8);
      }
   auto xd = ToDevice(codes);
   SOFIE_BF16_Chain::Session<Gpu> model("BF16_Chain_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::uint16_t>(model, expected.size(), xd), expected, "BF16 native chain");
}

TEST_F(QuantizationAlpakaTest, BF16MixedFormatsExecutesBothRegions)
{
   constexpr std::size_t M = 8, K = 16, N = 16;
   const auto x = Input(M * K);
   std::vector<float> expectedFp16(M * N), expectedBf16(M * N), expectedRoundTrip(M * K);
   for (std::size_t i = 0; i < x.size(); ++i)
      expectedRoundTrip[i] = Fp16Result(Bf16Round(static_cast<float>(RoundToFp16(x[i]))));
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
         double accH = 0.0, accB = 0.0;
         for (std::size_t k = 0; k < K; ++k) {
            accH += RoundToFp16(x[m * K + k]) * W(k * N + n);
            accB += static_cast<double>(Bf16Round(x[m * K + k])) * W(k * N + n);
         }
         expectedFp16[m * N + n] = Fp16Result(accH);
         expectedBf16[m * N + n] = Bf16Round(static_cast<float>(accB));
      }
   auto xd = ToDevice(x);
   SOFIE_BF16_MixedFormats::Session<Gpu> model("BF16_MixedFormats_FromONNX_GPU_ALPAKA.dat");
   auto outputs = model.infer(xd);
   ExpectExact(ReadBack<float>(outputs[0], expectedFp16.size()), expectedFp16, "mixed FP16 MatMul");
   ExpectExact(ReadBack<float>(outputs[1], expectedBf16.size()), expectedBf16, "mixed BF16 MatMul");
   ExpectExact(ReadBack<float>(outputs[2], expectedRoundTrip.size()), expectedRoundTrip, "FP16->BF16->FP16 round trip");
}

TEST_F(QuantizationAlpakaTest, BF16DeviceCodecMatchesIndependentReference)
{
   std::vector<float> values{-0.f, INFINITY, -INFINITY, NAN};
   for (std::uint32_t bits = 0; bits < 0x7F80u; ++bits) {
      const float value = Bf16Value(bits);
      const double next = bits == 0x7F7Fu ? 0x1p128 : Bf16Value(bits + 1);
      const float midpoint = static_cast<float>((value + next) * 0.5);
      for (float sign : {1.f, -1.f}) {
         values.push_back(sign * value);
         values.push_back(sign * midpoint);
         values.push_back(sign * std::nextafter(midpoint, 0.f));
         values.push_back(sign * std::nextafter(midpoint, INFINITY));
      }
   }
   auto input = ToDevice(values);
   auto encoded = alpaka::allocBuf<std::uint16_t, Idx>(device, Ext1D::all(values.size()));
   auto decoded = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{65536}));
   using Acc = alpaka::TagToAcc<Gpu, alpaka::DimInt<1>, Idx>;
   alpaka::exec<Acc>(queue, sofie_workdiv(Ext1D::all(values.size())), Bf16CodecKernel{},
                    alpaka::getPtrNative(input), alpaka::getPtrNative(encoded), alpaka::getPtrNative(decoded), values.size());
   const auto bits = ReadBack<std::uint16_t>(encoded, values.size());
   for (std::size_t i = 0; i < values.size(); ++i) {
      if (std::isnan(values[i])) {
         ASSERT_TRUE((bits[i] & 0x7F80u) == 0x7F80u && (bits[i] & 0x7Fu) != 0);
      } else {
#ifdef SOFIE_QUANT_CODEC_PORTABLE
         const std::uint16_t expectedBits = values[i] == 0.f ? 0u : Bf16Bits(values[i]);
#else
         const std::uint16_t expectedBits = Bf16Bits(values[i]);
#endif
         ASSERT_EQ(bits[i], expectedBits) << i;
      }
   }
   const auto floats = ReadBack<float>(decoded, 65536);
   for (std::uint32_t i = 0; i < 65536; ++i) {
      if (std::isnan(Bf16Value(i)))
         ASSERT_TRUE(std::isnan(floats[i]));
      else
         ASSERT_EQ(std::bit_cast<std::uint32_t>(floats[i]), static_cast<std::uint32_t>(i) << 16);
   }
}

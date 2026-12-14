// FP8 (E4M3) matrix products, from exporter-shaped Q/DQ graphs and from native FLOAT8E4M3FN
// tensors. Values are small integer multiples of the scales, exact in E4M3 and in float32
// accumulation, so every comparison is bit for bit.

#include "QuantizationTestFixture.hxx"

#include "FP8_QDQ_Scaled_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_OddScale_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_MatMul_Add_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_BatchedMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_Conv_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_DepthwiseConv_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_GatherTable_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_NativeElementwiseMul_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_ChainedMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_EncodedGemm_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_EncodedGemmOddScale_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_EncodedGemmFloatBias_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_ClippedOutput_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_MatMulReluOut_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_MatMulReluFloat_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_FakeQuantOut_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_TransposedFakeQuantOut_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_Gemm_FromONNX_GPU_ALPAKA.hxx"
#include "FP8_QDQ_GemmRelu_FromONNX_GPU_ALPAKA.hxx"

#include "SOFIE/quantization/spec/RQuantization_Codec.hxx"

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

// Inputs that are not all on the E4M3 grid, so a native Cast has to round (ties included):
// multiples of `step` in [-11 step, 11 step].
std::vector<float> OffGridInput(Idx count, float step)
{
   std::vector<float> x(count);
   for (Idx i = 0; i < count; ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 23) - 11.0f) * step;
   return x;
}

std::vector<float> RoundedToE4M3(const std::vector<float> &x)
{
   std::vector<float> r(x.size());
   for (Idx i = 0; i < x.size(); ++i)
      r[i] = static_cast<float>(RoundToE4M3(x[i]));
   return r;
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

// ---- native E4M3 conv, elementwise and gather -----------------------------------------------------

// Cast(x -> E4M3) feeding a Conv1D with an E4M3 weight (i * 3 % 7) - 3 and bias 0.25, kernel 3,
// padding 1. The Cast rounds the off-grid inputs. Mirrors emit_fp8_conv.
TEST_F(QuantizationAlpakaTest, NativeFP8ConvMatchesExactReference)
{
   constexpr Idx C = 4, L = 8, KW = 3;
   const auto x = OffGridInput(C * L, 0.375f);
   const auto xr = RoundedToE4M3(x);
   auto x_d = ToDevice(x);

   auto expectedFor = [&](Idx outChannels, Idx groupChannels) {
      std::vector<float> y(outChannels * L);
      const Idx outPerGroup = outChannels / (C / groupChannels);
      for (Idx oc = 0; oc < outChannels; ++oc) {
         const Idx group = oc / outPerGroup;
         for (Idx p = 0; p < L; ++p) {
            float acc = 0.0f;
            for (Idx c = 0; c < groupChannels; ++c)
               for (Idx k = 0; k < KW; ++k) {
                  const long long q = static_cast<long long>(p + k) - 1;
                  if (q < 0 || q >= static_cast<long long>(L))
                     continue;
                  const Idx wi = (oc * groupChannels + c) * KW + k;
                  acc += xr[(group * groupChannels + c) * L + q] * static_cast<float>(static_cast<int>(wi * 3 % 7) - 3);
               }
            y[oc * L + p] = acc + 0.25f;
         }
      }
      return y;
   };

   SOFIE_FP8_Conv::Session<Gpu> conv("FP8_Conv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(conv, 8 * L, x_d), expectedFor(8, C), "native FP8 Conv");
   SOFIE_FP8_DepthwiseConv::Session<Gpu> depthwise("FP8_DepthwiseConv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(depthwise, C * L, x_d), expectedFor(C, 1), "native FP8 depthwise Conv");
}

// Cast(x -> E4M3) then Add / Mul with an E4M3 [1, 16] constant broadcast over rows, and Gather
// from an E4M3 table. Mirrors emit_native_add, emit_native_mul and emit_fp8_gather.
TEST_F(QuantizationAlpakaTest, NativeFP8ElementwiseAndGatherMatchExactReference)
{
   constexpr Idx rows = 8, cols = 16;
   const auto x = OffGridInput(rows * cols, 0.625f);
   const auto xr = RoundedToE4M3(x);
   auto x_d = ToDevice(x);

   std::vector<float> sum(x.size()), product(x.size());
   for (Idx i = 0; i < x.size(); ++i) {
      sum[i] = xr[i] + (static_cast<float>(i % cols % 7) - 3.0f);
      product[i] = xr[i] * static_cast<float>(1 + i % cols % 3);
   }
   SOFIE_FP8_NativeElementwiseAdd::Session<Gpu> add("FP8_NativeElementwiseAdd_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(add, x.size(), x_d), sum, "native FP8 Add");
   SOFIE_FP8_NativeElementwiseMul::Session<Gpu> mul("FP8_NativeElementwiseMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(mul, x.size(), x_d), product, "native FP8 Mul");

   // Table [6, 4] of (i % 7) - 3; a negative index counts from the end.
   const std::vector<std::int64_t> indices{4, 0, -1};
   std::vector<float> gathered;
   for (std::int64_t index : indices) {
      const Idx row = static_cast<Idx>(index < 0 ? index + 6 : index);
      for (Idx c = 0; c < 4; ++c)
         gathered.push_back(static_cast<float>((row * 4 + c) % 7) - 3.0f);
   }
   auto indices_d = ToDevice(indices);
   SOFIE_FP8_GatherTable::Session<Gpu> gather("FP8_GatherTable_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(gather, gathered.size(), indices_d), gathered, "native FP8 table Gather");
}

// ---- FP8 Q/DQ dense variants ------------------------------------------------------------------------
// Exporter-shaped graphs on the shared 8 x 16 x 8 product: input scale 0.25, weight scale 0.125,
// weight codes WValue. Mirrors the emit_fp8_qdq_* functions in QuantizedModelGenerator.py.

namespace {
constexpr Idx kQM = 8, kQK = 16, kQN = 8;
constexpr float kQInScale = 0.25f, kQWScale = 0.125f;

// X @ W with W[k, n] = WValue(k * N + n) * 0.125, no bias.
std::vector<float> QdqProduct(const std::vector<float> &x)
{
   std::vector<float> y(kQM * kQN);
   for (Idx m = 0; m < kQM; ++m)
      for (Idx n = 0; n < kQN; ++n) {
         float acc = 0.0f;
         for (Idx k = 0; k < kQK; ++k)
            acc += x[m * kQK + k] * (WValue(k * kQN + n) * kQWScale);
         y[m * kQN + n] = acc;
      }
   return y;
}

// Q/DQ onto the E4M3 grid of `scale`.
float FakeQuantE4M3(float value, float scale)
{
   return static_cast<float>(RoundToE4M3(value / scale)) * scale;
}
} // namespace

// The output boundary variants: Clip(0, 4) or Relu absorbed with a trailing E4M3 pair, a Relu with
// no boundary behind it, and the trailing pair alone, directly or behind a Transpose.
TEST_F(QuantizationAlpakaTest, FP8QdqOutputVariantsMatchExactReference)
{
   const auto x = ScaledInput(kQM * kQK, kQInScale);
   const auto product = QdqProduct(x);
   const auto withBias = MatMulAdd(x, kQM, kQK, kQN, kQWScale);
   auto x_d = ToDevice(x);
   const Idx n = kQM * kQN;

   std::vector<float> clipped(n), reluOut(n), reluFloat(n), fakeQuant(n), transposed(n);
   for (Idx m = 0; m < kQM; ++m)
      for (Idx c = 0; c < kQN; ++c) {
         const Idx i = m * kQN + c;
         clipped[i] = FakeQuantE4M3(std::clamp(product[i], 0.0f, 4.0f), kQInScale);
         reluOut[i] = FakeQuantE4M3(std::max(product[i], 0.0f), kQInScale);
         reluFloat[i] = std::max(product[i], 0.0f);
         fakeQuant[i] = FakeQuantE4M3(withBias[i], kQInScale);
         transposed[c * kQM + m] = fakeQuant[i];
      }

   SOFIE_FP8_QDQ_ClippedOutput::Session<Gpu> clip("FP8_QDQ_ClippedOutput_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(clip, n, x_d), clipped, "Clip absorbed with the E4M3 output pair");
   SOFIE_FP8_QDQ_MatMulReluOut::Session<Gpu> relu("FP8_QDQ_MatMulReluOut_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(relu, n, x_d), reluOut, "Relu absorbed with the E4M3 output pair");
   SOFIE_FP8_QDQ_MatMulReluFloat::Session<Gpu> reluF("FP8_QDQ_MatMulReluFloat_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(reluF, n, x_d), reluFloat, "Relu on a float output");
   SOFIE_FP8_QDQ_FakeQuantOut::Session<Gpu> fq("FP8_QDQ_FakeQuantOut_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(fq, n, x_d), fakeQuant, "trailing E4M3 pair");
   SOFIE_FP8_QDQ_TransposedFakeQuantOut::Session<Gpu> fqT("FP8_QDQ_TransposedFakeQuantOut_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(fqT, n, x_d), transposed, "trailing E4M3 pair behind a Transpose");
}

// The Gemm spelling: weight [N, K] with transB = 1 and a bias, with and without a Relu.
TEST_F(QuantizationAlpakaTest, FP8QdqGemmMatchesExactReference)
{
   const auto x = ScaledInput(kQM * kQK, kQInScale);
   std::vector<float> gemm(kQM * kQN), gemmRelu(kQM * kQN);
   for (Idx m = 0; m < kQM; ++m)
      for (Idx n = 0; n < kQN; ++n) {
         float acc = 0.0f;
         for (Idx k = 0; k < kQK; ++k)
            acc += x[m * kQK + k] * (WValue(n * kQK + k) * kQWScale);
         gemm[m * kQN + n] = acc + BiasValue(n);
         gemmRelu[m * kQN + n] = std::max(gemm[m * kQN + n], 0.0f);
      }
   auto x_d = ToDevice(x);
   SOFIE_FP8_QDQ_Gemm::Session<Gpu> plain("FP8_QDQ_Gemm_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(plain, gemm.size(), x_d), gemm, "FP8 Q/DQ Gemm");
   SOFIE_FP8_QDQ_GemmRelu::Session<Gpu> relu("FP8_QDQ_GemmRelu_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(relu, gemmRelu.size(), x_d), gemmRelu, "FP8 Q/DQ Gemm + Relu");
}

// Two FP8 MatMuls with an interior E4M3 pair on unit scale: the first product is written as E4M3
// codes (rounded: values reach 120, where the E4M3 step is 8), the second reads them. Weights are
// in {-1, 0, 1}. Mirrors emit_fp8_qdq_chain.
TEST_F(QuantizationAlpakaTest, FP8QdqChainedMatMulMatchesExactReference)
{
   constexpr Idx M = 8, K = 16;
   std::vector<float> x(M * K);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 7 + 3) % 13) - 6.0f) * 1.25f;
   const auto xr = RoundedToE4M3(x);
   auto w1 = [](Idx i) { return static_cast<float>((i * 3 + 1) % 3) - 1.0f; };
   auto w2 = [](Idx i) { return static_cast<float>((i * 5 + 2) % 3) - 1.0f; };

   std::vector<float> hidden(M * K), y(M * K);
   for (Idx m = 0; m < M; ++m)
      for (Idx n = 0; n < K; ++n) {
         float acc = 0.0f;
         for (Idx k = 0; k < K; ++k)
            acc += xr[m * K + k] * w1(k * K + n);
         hidden[m * K + n] = static_cast<float>(RoundToE4M3(acc));
      }
   for (Idx m = 0; m < M; ++m)
      for (Idx n = 0; n < K; ++n) {
         float acc = 0.0f;
         for (Idx k = 0; k < K; ++k)
            acc += hidden[m * K + k] * w2(k * K + n);
         y[m * K + n] = acc;
      }

   auto x_d = ToDevice(x);
   SOFIE_FP8_QDQ_ChainedMatMul::Session<Gpu> model("FP8_QDQ_ChainedMatMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, y.size(), x_d), y, "two FP8 MatMuls through an E4M3 carrier");
}

// A Gemm + Relu stored as an interior E4M3 pair, read back through an identity MatMul:
// Y = E4M3(relu(x + bias) / sY) * sY. On the power-of-two scale matmulFp8Fp8 writes the pair;
// the 7/64 scale and the bias value below BF16 precision keep the float path. x[0] and x[1] put
// those two layers on ties that round the other way if they are fused, and x[5] puts the fused
// layer on a tie (8.5 rounds to 8). Mirrors emit_fp8_qdq_encoded_gemm.
TEST_F(QuantizationAlpakaTest, FP8QdqEncodedGemmMatchesExactReference)
{
   constexpr Idx M = 8, K = 16;
   std::vector<float> x(M * K);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = XValue(i) / 32.0f;
   x[0] = -1.0f / 32.0f;
   x[5] = 4.0f / 32.0f;
   auto x_d = ToDevice(x);

   auto expected = [&](float yScale, Idx biasIndex, float biasValue) {
      std::vector<float> y(M * K);
      for (Idx m = 0; m < M; ++m)
         for (Idx n = 0; n < K; ++n) {
            const float bias = n == biasIndex ? biasValue : BiasValue(n) * 0.5f;
            const float h = std::max(x[m * K + n] + bias, 0.0f);
            const double q = static_cast<float>(static_cast<double>(h) / yScale);
            y[m * K + n] = static_cast<float>(RoundToE4M3(q) * yScale);
         }
      return y;
   };

   SOFIE_FP8_QDQ_EncodedGemm::Session<Gpu> fused("FP8_QDQ_EncodedGemm_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(fused, M * K, x_d), expected(0.25f, K, 0.0f), "E4M3 Gemm + Relu output");
   SOFIE_FP8_QDQ_EncodedGemmOddScale::Session<Gpu> oddScale("FP8_QDQ_EncodedGemmOddScale_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(oddScale, M * K, x_d), expected(7.0f / 64.0f, 0, 5.5f), "E4M3 output on a 7/64 scale");
   SOFIE_FP8_QDQ_EncodedGemmFloatBias::Session<Gpu> floatBias("FP8_QDQ_EncodedGemmFloatBias_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(floatBias, M * K, x_d), expected(0.25f, 1, 2.0f + 0x1p-18f),
               "E4M3 output with a bias below BF16 precision");
}

namespace {
// Runs the codec's E4M3 functions on the device, where CUDA (compute capability >= 8.9) uses the
// hardware conversions.
struct E4M3CodecKernel {
   template <typename TAcc>
   ALPAKA_FN_ACC void operator()(TAcc const &acc, float const *in, std::uint8_t *encoded, float *decoded,
                                 std::size_t n) const
   {
      auto const i = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];
      if (i < n)
         encoded[i] = SOFIE::QuantCodec::EncodeE4M3Scaled(static_cast<double>(in[i]), 1.0);
      if (i < 256)
         decoded[i] = SOFIE::QuantCodec::DecodeE4M3(static_cast<std::uint8_t>(i));
   }
};
} // namespace

// The device conversions agree with the portable host codec: every E4M3 byte decodes to the same
// value, and every E4M3 value, every midpoint between neighbours, the floats either side of it
// and the saturation range encode to the same byte.
TEST_F(QuantizationAlpakaTest, E4M3DeviceCodecMatchesHostCodec)
{
   using SOFIE::QuantCodec::DecodeE4M3;
   std::vector<float> in;
   for (unsigned bits = 0; bits < 0x7Eu; ++bits)   // finite non-negative magnitudes, 0 .. 448
      for (float sign : {1.0f, -1.0f}) {
         const float value = sign * DecodeE4M3(static_cast<std::uint8_t>(bits));
         const float next = sign * DecodeE4M3(static_cast<std::uint8_t>(bits + 1));
         const float midpoint = (value + next) / 2.0f;
         if (value != 0.0f)
            in.push_back(value);
         in.push_back(midpoint);
         in.push_back(std::nextafter(midpoint, 0.0f));
         in.push_back(std::nextafter(midpoint, 2.0f * midpoint));
      }
   for (float big : {448.0f, 455.9f, 464.0f, 470.0f, 1e6f, std::numeric_limits<float>::infinity()}) {
      in.push_back(big);
      in.push_back(-big);
   }

   auto in_d = ToDevice(in);
   auto encoded_d = alpaka::allocBuf<std::uint8_t, Idx>(device, Ext1D::all(in.size()));
   auto decoded_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{256}));
   using TestAcc = alpaka::TagToAcc<Gpu, alpaka::DimInt<1>, Idx>;
   alpaka::exec<TestAcc>(queue, sofie_workdiv(alpaka::Vec<alpaka::DimInt<1>, Idx>::all(std::max<Idx>(in.size(), 256))),
                         E4M3CodecKernel{}, alpaka::getPtrNative(in_d), alpaka::getPtrNative(encoded_d),
                         alpaka::getPtrNative(decoded_d), in.size());

   const auto decoded = ReadBack<float>(decoded_d, 256);
   std::size_t decodeMismatches = 0;
   for (unsigned bits = 0; bits < 256; ++bits) {
      const float host = DecodeE4M3(static_cast<std::uint8_t>(bits));
      const bool same = std::isnan(host) ? std::isnan(decoded[bits]) : decoded[bits] == host;
      if (!same && ++decodeMismatches <= 5)
         ADD_FAILURE() << "decode 0x" << std::hex << bits << ": device " << decoded[bits] << ", host " << host;
   }
   EXPECT_EQ(decodeMismatches, 0u);

   const auto encoded = ReadBack<std::uint8_t>(encoded_d, in.size());
   std::vector<std::uint8_t> host(in.size());
   for (std::size_t i = 0; i < in.size(); ++i)
      host[i] = SOFIE::QuantCodec::EncodeE4M3Scaled(static_cast<double>(in[i]), 1.0);
   ExpectExact(encoded, host, "device E4M3 encode vs host codec");
}

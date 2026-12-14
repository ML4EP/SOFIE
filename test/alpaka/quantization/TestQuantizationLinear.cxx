// Dense layers (Gemm / MatMul) and convolutions on quantized codes: frontend equivalence,
// per-channel weights, shapes the vendor kernels reject, multi-layer runs and dense regions
// behind absorbed Q/DQ pairs.

#include "QuantizationTestFixture.hxx"

#include "QONNX_QuantConv_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantConv_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantConv_Unaligned_FromONNX_GPU_ALPAKA.hxx"
#include "QONNX_QuantGemm_Binary_FromONNX_GPU_ALPAKA.hxx"
#include "QONNX_QuantGemm_NoBias_FromONNX_GPU_ALPAKA.hxx"
#include "QONNX_QuantMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "QONNX_QuantMatMul_Padded_FromONNX_GPU_ALPAKA.hxx"
#include "QONNX_QuantMatMul_Add_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantGemm_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantGemm_Unaligned_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantGemm_PerChannelWeight_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_PerChannelWeight_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_RankNProjection_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_RankNProjection_Add_FromONNX_GPU_ALPAKA.hxx"
#include "QONNX_QuantMLP_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMLP_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_ReshapeGemm_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_ResidualAdd_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_ResidualBlock_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantGemm_AsymmetricInput_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_AsymmetricInput_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_Relu_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_LeakyRelu_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_LeakyRelu_Symmetric_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantConv_Sigmoid_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMul_Chain_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantMatMulMLP_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_AsymmetricConv_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_DepthwiseConv_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_QuantConv_PerChannelWeight_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_GridCrossing_FromONNX_GPU_ALPAKA.hxx"


namespace {

// The QONNX dense fixtures quantize a float input on 1/32 and their output on 1/64.
constexpr float kQonnxInputScale = 0.03125f, kQonnxOutputScale = 0.015625f;

// ---- the dense region shared by ReshapeGemm and ResidualAdd ----------------------------------
// Mirrors emit_onnx_qdq_reshapegemm / emit_onnx_qdq_residualadd in QuantizedModelGenerator.py.

constexpr Idx kRegionM = 8 * 32, kRegionK = 128, kRegionN = 128;
constexpr double kRegionInScale = 0.0078125, kRegionWeightScale = 0.00390625, kRegionOutScale = 0.015625;

int RegionWeight(std::size_t k, std::size_t n)
{
   return static_cast<int>((k * 31 + n * 17) % 15) - 7;
}

double RegionBias(std::size_t n)
{
   return (static_cast<double>(n % 5) - 2.0) * kRegionInScale * kRegionWeightScale * 4.0;
}

std::vector<float> RegionInput()
{
   std::vector<float> input(kRegionM * kRegionK);
   for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>((static_cast<int>(i * 13 + 5) % 97) - 48) * 0.03125f;
   return input;
}

// Input codes on the region's input grid: the first Q/DQ pair of both fixtures.
std::vector<int> RegionInputCodes(const std::vector<float> &input)
{
   std::vector<int> codes(input.size());
   for (std::size_t i = 0; i < input.size(); ++i)
      codes[i] = EncodeInt8(input[i], kRegionInScale);
   return codes;
}

// The dense layer's output codes: int32 accumulation, bias, clipped onto the output grid.
std::vector<int> RegionDenseCodes(const std::vector<int> &inputCodes)
{
   std::vector<int> codes(kRegionM * kRegionN);
   for (std::size_t m = 0; m < kRegionM; ++m)
      for (std::size_t n = 0; n < kRegionN; ++n) {
         std::int32_t acc = 0;
         for (std::size_t k = 0; k < kRegionK; ++k)
            acc += inputCodes[m * kRegionK + k] * RegionWeight(k, n);
         codes[m * kRegionN + n] =
            EncodeInt8(acc * kRegionInScale * kRegionWeightScale + RegionBias(n), kRegionOutScale);
      }
   return codes;
}

} // namespace

// QONNX and Q/DQ 1x1 NCHW Conv against one host reference. QONNX returns the dequantized float
// grid, Q/DQ the int8 codes.
TEST_F(QuantizationAlpakaTest, ConvolutionFrontendsEquivalent)
{
   constexpr Idx channels = 64, width = 256, elements = channels * width;
   constexpr double inputScale = 0.125, weightScale = 0.0625, outputScale = 0.25;

   std::vector<std::int8_t> codes(elements);
   std::vector<float> floats(elements);
   for (Idx channel = 0; channel < channels; ++channel)
      for (Idx position = 0; position < width; ++position) {
         const auto value = static_cast<std::int8_t>(static_cast<int>((channel * 7 + position * 3) % 31) - 15);
         codes[channel * width + position] = value;
         floats[channel * width + position] = static_cast<float>(value * inputScale);
      }

   // The fixture weight is 8 on the diagonal and -2 on the next channel.
   std::vector<std::int8_t> expectedCodes(elements);
   std::vector<float> expectedFloats(elements);
   for (Idx oc = 0; oc < channels; ++oc) {
      const Idx adjacent = (oc + 1) % channels;
      for (Idx position = 0; position < width; ++position) {
         const int acc = 8 * codes[oc * width + position] - 2 * codes[adjacent * width + position];
         const int code = EncodeInt8(acc * inputScale * weightScale, outputScale);
         expectedCodes[oc * width + position] = static_cast<std::int8_t>(code);
         expectedFloats[oc * width + position] = static_cast<float>(code * outputScale);
      }
   }

   auto floats_d = ToDevice(floats);
   auto codes_d = ToDevice(codes);
   SOFIE_QONNX_QuantConv::Session<Gpu> qonnx("QONNX_QuantConv_FromONNX_GPU_ALPAKA.dat");
   SOFIE_ONNX_QDQ_QuantConv::Session<Gpu> qdq("ONNX_QDQ_QuantConv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(qonnx, elements, floats_d), expectedFloats, "QONNX Conv");
   ExpectExact(Infer<std::int8_t>(qdq, elements, codes_d), expectedCodes, "Q/DQ Conv");
}

TEST_F(QuantizationAlpakaTest, DenseLinear)
{
   // Biased Gemm: Yq = QY(SX * SW_j * sum_k Xq_ik * Wq_jk + SX * SW_j * Bq_j); binary weight file.
   RunQuantizedLinearFloat<SOFIE_QONNX_QuantGemm::Session<Gpu>>(
      "QONNX_QuantGemm_Binary_FromONNX_GPU_ALPAKA.bin", QuantizedLinearTest{512, 64, 32, false, true, true},
      kQonnxInputScale, kQonnxOutputScale, "QONNX biased Gemm");

   // QONNX Quant and standard Q/DQ encode the same no-bias Gemm.
   RunQuantizedLinearFloat<SOFIE_QONNX_QuantGemm_NoBias::Session<Gpu>>(
      "QONNX_QuantGemm_NoBias_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{256, 64, 64, false, false, false},
      kQonnxInputScale, kQonnxOutputScale, "QONNX no-bias Gemm");
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantGemm::Session<Gpu>>(
      "ONNX_QDQ_QuantGemm_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{256, 64, 64, false, false, false},
      "Q/DQ no-bias Gemm");

   // Per-channel weights: Gemm on output-channel axis 0, MatMul on axis 1.
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantGemm_PerChannelWeight::Session<Gpu>>(
      "ONNX_QDQ_QuantGemm_PerChannelWeight_FromONNX_GPU_ALPAKA.dat",
      QuantizedLinearTest{256, 64, 64, false, false, true}, "Q/DQ Gemm, per-channel weight");
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantMatMul_PerChannelWeight::Session<Gpu>>(
      "ONNX_QDQ_QuantMatMul_PerChannelWeight_FromONNX_GPU_ALPAKA.dat",
      QuantizedLinearTest{256, 64, 64, true, false, true}, "Q/DQ MatMul, per-channel weight");

   // MatMul reads W as [K, N]: Yq = QY(SX * SW_j * sum_k Xq_ik * Wq_kj).
   RunQuantizedLinearFloat<SOFIE_QONNX_QuantMatMul::Session<Gpu>>(
      "QONNX_QuantMatMul_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{512, 64, 32, true, false, true},
      kQonnxInputScale, kQonnxOutputScale, "QONNX MatMul");
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantMatMul::Session<Gpu>>(
      "ONNX_QDQ_QuantMatMul_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{256, 64, 64, true, false, false},
      "Q/DQ MatMul");
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantMatMul_RankNProjection::Session<Gpu>>(
      "ONNX_QDQ_QuantMatMul_RankNProjection_FromONNX_GPU_ALPAKA.dat",
      QuantizedLinearTest{256, 64, 64, true, false, false}, "Q/DQ rank-N MatMul");

   // Logical M is 511; Y has the logical shape whatever the physical padding.
   RunQuantizedLinearFloat<SOFIE_QONNX_QuantMatMul_Padded::Session<Gpu>>(
      "QONNX_QuantMatMul_Padded_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{511, 64, 80, true, false, true},
      kQonnxInputScale, kQonnxOutputScale, "QONNX padded MatMul");

   // Projection bias folded from a following Add: Yq = QY(SX * SW_j * sum_k Xq_ik * Wq_kj + bias_j).
   RunQuantizedLinearFloat<SOFIE_QONNX_QuantMatMul_Add::Session<Gpu>>(
      "QONNX_QuantMatMul_Add_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{256, 64, 64, true, true, false},
      kQonnxInputScale, kQonnxOutputScale, "QONNX MatMul + Add");
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantMatMul_RankNProjection_Add::Session<Gpu>>(
      "ONNX_QDQ_QuantMatMul_RankNProjection_Add_FromONNX_GPU_ALPAKA.dat",
      QuantizedLinearTest{256, 64, 64, true, true, false}, "Q/DQ rank-N MatMul + Add");
}

// Shapes the vendor int8 kernels reject (K and N not multiples of 4, an output plane not a multiple
// of 4) still lower and stay exact; sofieBLAS runs them on its fallback path.
TEST_F(QuantizationAlpakaTest, UnalignedShapesStayExact)
{
   RunQuantizedLinearInt8<SOFIE_ONNX_QDQ_QuantGemm_Unaligned::Session<Gpu>>(
      "ONNX_QDQ_QuantGemm_Unaligned_FromONNX_GPU_ALPAKA.dat", QuantizedLinearTest{7, 30, 18, false, false, false},
      "Gemm M=7 K=30 N=18");

   // Conv1D [1,5,13] * [6,5,3]. Mirrors emit_onnx_qdq_quantconv_unaligned (alpha = 0.125 * 0.0625 / 0.25 = 1/32).
   constexpr int C = 5, W = 13, OC = 6, KW = 3, OW = W - KW + 1;
   std::vector<std::int8_t> input(C * W);
   for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<std::int8_t>(((i * 7 + i / 3) % 13) - 6);
   std::vector<std::int8_t> expected(OC * OW);
   for (int oc = 0; oc < OC; ++oc)
      for (int ow = 0; ow < OW; ++ow) {
         std::int32_t acc = 0;
         for (int c = 0; c < C; ++c)
            for (int k = 0; k < KW; ++k) {
               const int wi = (oc * C + c) * KW + k;
               acc += input[c * W + ow + k] * (((wi * 5 + wi / 7 + 2) % 17) - 8);
            }
         expected[oc * OW + ow] = static_cast<std::int8_t>(EncodeInt8(acc, 32.0));
      }
   auto input_d = ToDevice(input);
   SOFIE_ONNX_QDQ_QuantConv_Unaligned::Session<Gpu> model("ONNX_QDQ_QuantConv_Unaligned_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(model, expected.size(), input_d), expected, "Conv1D [1,5,13] * [6,5,3]");
}

namespace {
// Both MLP fixtures declare float I/O: input[32,256] -> Quant -> Gemm(256) -> Relu -> Gemm(256) -> Quant.
// DenseLinear covers single-GEMM numerics; these check the carrier plumbing between layers runs
// and produces a non-degenerate output.
void ExpectNonDegenerate(const std::vector<float> &output)
{
   for (std::size_t i = 0; i < output.size(); ++i)
      ASSERT_TRUE(std::isfinite(output[i])) << "non-finite output at i=" << i;
   const auto [lo, hi] = std::minmax_element(output.begin(), output.end());
   EXPECT_TRUE(std::any_of(output.begin(), output.end(), [](float v) { return v != 0.0f; }))
      << "multi-layer quantized MLP produced an all-zero output";
   EXPECT_NE(*lo, *hi) << "output is a constant fill";
}

std::vector<float> MlpInput()
{
   std::vector<float> input(32 * 256);
   for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>((static_cast<int>(i * 7 + 3) % 15) - 7) * 0.03125f;
   return input;
}
} // namespace

TEST_F(QuantizationAlpakaTest, MultiLayerMlpRuns)
{
   auto input_d = ToDevice(MlpInput());
   SOFIE_QONNX_QuantMLP::Session<Gpu> model("QONNX_QuantMLP_FromONNX_GPU_ALPAKA.dat");
   ExpectNonDegenerate(Infer<float>(model, 32 * 256, input_d));
}

// The same network in standard ONNX Q/DQ, which lowers to the same kernels.
TEST_F(QuantizationAlpakaTest, MultiLayerQdqMlpRuns)
{
   auto input_d = ToDevice(MlpInput());
   SOFIE_ONNX_QDQ_QuantMLP::Session<Gpu> model("ONNX_QDQ_QuantMLP_FromONNX_GPU_ALPAKA.dat");
   ExpectNonDegenerate(Infer<float>(model, 32 * 256, input_d));
}

// A rank-3 dense layer folded to rank 2, fed by a float tensor behind an absorbed Q/DQ pair.
TEST_F(QuantizationAlpakaTest, QdqReshapeGemmMatchesExactReference)
{
   const auto input = RegionInput();
   const auto dense = RegionDenseCodes(RegionInputCodes(input));
   std::vector<float> expected(dense.size());
   for (std::size_t i = 0; i < dense.size(); ++i)
      expected[i] = static_cast<float>(dense[i] * kRegionOutScale);

   auto input_d = ToDevice(input);
   SOFIE_ONNX_QDQ_ReshapeGemm::Session<Gpu> model("ONNX_QDQ_ReshapeGemm_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), input_d), expected, "quantized Reshape -> Gemm region");
}

// The same dense region feeding a quantized residual Add whose skip operand is the dequantized
// input; both lowerings agree on the carrier materialised on the shared tensor.
TEST_F(QuantizationAlpakaTest, QdqResidualAddMatchesExactReference)
{
   constexpr double kResScale = 0.03125;
   const auto input = RegionInput();
   const auto inputCodes = RegionInputCodes(input);
   const auto dense = RegionDenseCodes(inputCodes);
   std::vector<float> expected(dense.size());
   for (std::size_t m = 0; m < kRegionM; ++m)
      for (std::size_t n = 0; n < kRegionN; ++n) {
         const double skip = inputCodes[m * kRegionK + n] * kRegionInScale;
         expected[m * kRegionN + n] = FakeQuantInt8(dense[m * kRegionN + n] * kRegionOutScale + skip, kResScale);
      }

   auto input_d = ToDevice(input);
   SOFIE_ONNX_QDQ_ResidualAdd::Session<Gpu> model("ONNX_QDQ_ResidualAdd_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), input_d), expected, "quantized dense -> residual Add");
}

// Two int8 residual blocks (emit_onnx_qdq_residualblock), each folded into its GEMM.
// y: Gemm + bias -> Q/DQ on 1/32 -> Add xdq -> Relu -> Q/DQ on 1/16, in the epilogue kernel,
//    which keeps the rounding and saturation on 1/32; the weights make that matter.
// zq: MatMul + rdq (zero point 3) -> Q on 1/16, one int8 GEMM with beta 1/2; float arithmetic, so
//    an exact tie may round either way.
TEST_F(QuantizationAlpakaTest, QdqResidualBlockFoldsIntoTheGemm)
{
   constexpr std::size_t M = 16, K = 32, N = 32;
   constexpr double kIn = 1.0 / 64, kW = 1.0 / 128, kRes = 1.0 / 32, kMid = 1.0 / 32, kOut = 1.0 / 16;
   constexpr int kResZeroPoint = 3;
   std::vector<float> x(M * K);
   for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = static_cast<float>((static_cast<int>(i * 13 + 5) % 97) - 48) * 0.03125f;
   auto w1 = [](std::size_t n, std::size_t k) { return static_cast<int>((n * K + k) * 7 % 61) - 30; };
   auto w2 = [](std::size_t k, std::size_t n) { return static_cast<int>((k * N + n) * 11 % 29) - 14; };
   auto b1 = [](std::size_t n) { return (static_cast<double>(n % 7) - 3.0) / 512.0; };

   std::vector<float> y(M * N);
   std::vector<std::int8_t> zLow(M * N), zHigh(M * N);
   std::size_t midMatters = 0, ties = 0;
   for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
         long acc1 = 0, acc2 = 0;
         for (std::size_t k = 0; k < K; ++k) {
            const int xq = EncodeInt8(x[m * K + k], kIn);
            acc1 += xq * w1(n, k);
            acc2 += xq * w2(k, n);
         }
         const std::size_t i = m * N + n;
         const double skip = EncodeInt8(x[i], kIn) * kIn;
         const double g = kIn * kW * static_cast<double>(acc1) + b1(n);
         y[i] = FakeQuantInt8(std::max(FakeQuantInt8(g, kMid) + skip, 0.0), kOut);
         midMatters += y[i] != FakeQuantInt8(std::max(g + skip, 0.0), kOut);
         const double residual = (EncodeAffine(x[i], kRes, kResZeroPoint) - kResZeroPoint) * kRes;
         const double z = (kIn * kW * static_cast<double>(acc2) + residual) / kOut;
         const bool tie = z - std::floor(z) == 0.5;
         ties += tie;
         zLow[i] = static_cast<std::int8_t>(Clamp(tie ? std::floor(z) : std::nearbyint(z), -128, 127));
         zHigh[i] = static_cast<std::int8_t>(Clamp(tie ? std::ceil(z) : std::nearbyint(z), -128, 127));
      }
   // Dropping the Q/DQ on 1/32 would change some of y.
   EXPECT_GT(midMatters, 0u);

   auto x_d = ToDevice(x);
   SOFIE_ONNX_QDQ_ResidualBlock::Session<Gpu> model("ONNX_QDQ_ResidualBlock_FromONNX_GPU_ALPAKA.dat");
   auto outputs = model.infer(x_d);
   ExpectExact(ReadBack<float>(std::get<0>(outputs), M * N), y, "Gemm, Q/DQ, residual Add, Relu in one epilogue");
   const auto zq = ReadBack<std::int8_t>(std::get<1>(outputs), M * N);
   for (std::size_t i = 0; i < zq.size(); ++i)
      EXPECT_TRUE(zq[i] == zLow[i] || zq[i] == zHigh[i])
         << "MatMul + residual in one int8 GEMM at " << i << ": got " << int(zq[i]) << ", expected " << int(zLow[i])
         << (zLow[i] != zHigh[i] ? " or " + std::to_string(zHigh[i]) : std::string());
   std::cout << "residual block: " << midMatters << " outputs need the rounding on 1/32, " << ties
             << " ties in the one-call block\n";
}

// ---- int8 dense variants -----------------------------------------------------------------------

namespace {

// Input codes [rows, cols] shared by the int8 dense variants below.
std::vector<std::int8_t> DenseInputCodes(Idx rows, Idx cols)
{
   std::vector<std::int8_t> codes(rows * cols);
   for (Idx i = 0; i < codes.size(); ++i)
      codes[i] = QuantizedLinearTestInputValue(i);
   return codes;
}

// acc[m, n] = sum_k (x[m, k] - xZeroPoint) * w(k, n), on int8 codes.
template <typename TWeight>
std::vector<std::int32_t> DenseAccumulate(const std::vector<std::int8_t> &x, Idx M, Idx K, Idx N, TWeight w,
                                          int xZeroPoint = 0)
{
   std::vector<std::int32_t> acc(M * N, 0);
   for (Idx m = 0; m < M; ++m)
      for (Idx n = 0; n < N; ++n)
         for (Idx k = 0; k < K; ++k)
            acc[m * N + n] += (x[m * K + k] - xZeroPoint) * w(k, n);
   return acc;
}

} // namespace

// A nonzero input zero point (3) with a symmetric weight: the lowering corrects the product with
// the weight's column sums. Mirrors emit_asymmetric_matmul and emit_asymmetric_gemm.
TEST_F(QuantizationAlpakaTest, AsymmetricInputDenseStaysExact)
{
   constexpr Idx M = 256, K = 64, N = 64;
   constexpr double sX = 0.03125, sW = 0.015625, sY = 0.015625;
   const auto x = DenseInputCodes(M, K);
   auto x_d = ToDevice(x);

   auto expectedFor = [&](auto w) {
      const auto acc = DenseAccumulate(x, M, K, N, w, 3);
      std::vector<std::int8_t> y(acc.size());
      for (Idx i = 0; i < acc.size(); ++i)
         y[i] = static_cast<std::int8_t>(EncodeInt8(acc[i] * sX * sW, sY));
      return y;
   };
   // MatMul reads W as [K, N]; the Gemm (transB = 1) as [N, K].
   SOFIE_ONNX_QDQ_QuantMatMul_AsymmetricInput::Session<Gpu> matMul(
      "ONNX_QDQ_QuantMatMul_AsymmetricInput_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(matMul, M * N, x_d),
               expectedFor([](Idx k, Idx n) { return GeneratorInt8Code(k * N + n); }), "asymmetric-input MatMul");
   SOFIE_ONNX_QDQ_QuantGemm_AsymmetricInput::Session<Gpu> gemm(
      "ONNX_QDQ_QuantGemm_AsymmetricInput_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(gemm, M * N, x_d),
               expectedFor([](Idx k, Idx n) { return GeneratorInt8Code(n * K + k); }), "asymmetric-input Gemm");
}

// A Relu between the MatMul and its output boundary, folded into the output clamp as Clip(0, inf).
// Mirrors emit_matmul_relu.
TEST_F(QuantizationAlpakaTest, QdqMatMulReluMatchesExactReference)
{
   constexpr Idx M = 256, K = 64, N = 64;
   constexpr double sX = 0.03125, sW = 0.015625, sY = 0.015625;
   const auto x = DenseInputCodes(M, K);
   const auto acc = DenseAccumulate(x, M, K, N, [](Idx k, Idx n) { return GeneratorInt8Code(k * N + n); });
   std::vector<std::int8_t> expected(acc.size());
   for (Idx i = 0; i < acc.size(); ++i)
      expected[i] = static_cast<std::int8_t>(EncodeInt8(std::max(acc[i] * sX * sW, 0.0), sY));

   auto x_d = ToDevice(x);
   SOFIE_ONNX_QDQ_QuantMatMul_Relu::Session<Gpu> model("ONNX_QDQ_QuantMatMul_Relu_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(model, M * N, x_d), expected, "MatMul -> Relu -> Q");
}

// MatMul -> Q/DQ -> LeakyRelu -> Q on an asymmetric and a symmetric middle grid, the pair and the
// LeakyRelu absorbed into the epilogue. Mirrors emit_matmul_leakyrelu.
TEST_F(QuantizationAlpakaTest, QdqMatMulLeakyReluMatchesExactReference)
{
   constexpr Idx M = 256, K = 64, N = 64;
   constexpr double sX = 0.03125, sW = 0.015625, sMid = 0.03125, sY = 0.015625;
   const auto x = DenseInputCodes(M, K);
   const auto acc = DenseAccumulate(x, M, K, N, [](Idx k, Idx n) { return GeneratorInt8Code(k * N + n); });
   auto expectedFor = [&](int midZeroPoint) {
      std::vector<std::int8_t> y(acc.size());
      for (Idx i = 0; i < acc.size(); ++i) {
         const double mid = (EncodeAffine(acc[i] * sX * sW, sMid, midZeroPoint) - midZeroPoint) * sMid;
         y[i] = static_cast<std::int8_t>(EncodeInt8(mid < 0.0 ? 0.125 * mid : mid, sY));
      }
      return y;
   };

   auto x_d = ToDevice(x);
   SOFIE_ONNX_QDQ_QuantMatMul_LeakyRelu::Session<Gpu> absorbed("ONNX_QDQ_QuantMatMul_LeakyRelu_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(absorbed, M * N, x_d), expectedFor(5), "MatMul -> Q/DQ (zero point 5) -> LeakyRelu");
   SOFIE_ONNX_QDQ_QuantMatMul_LeakyRelu_Symmetric::Session<Gpu> symmetric(
      "ONNX_QDQ_QuantMatMul_LeakyRelu_Symmetric_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(symmetric, M * N, x_d), expectedFor(0), "MatMul -> Q/DQ (symmetric) -> LeakyRelu");
}

// Four MatMul layers whose int8 carriers hand off directly. Mirrors emit_onnx_qdq_quantmatmul_chain.
TEST_F(QuantizationAlpakaTest, QdqMatMulChainMatchesExactReference)
{
   constexpr Idx M = 64, D = 128;
   constexpr double sAct = 0.25, sW = 0.125;
   std::vector<std::int8_t> codes(M * D);
   for (Idx i = 0; i < codes.size(); ++i)
      codes[i] = static_cast<std::int8_t>(static_cast<int>((i * 7 + 3) % 5) - 2);
   auto input_d = ToDevice(codes);

   std::vector<std::int8_t> layer = codes;
   for (Idx offset : {0, 3, 6, 0}) {
      const auto acc = DenseAccumulate(layer, M, D, D, [offset](Idx k, Idx n) {
         return static_cast<int>((k * D + n + offset) % 9) - 4;
      });
      for (Idx i = 0; i < acc.size(); ++i)
         layer[i] = static_cast<std::int8_t>(EncodeInt8(acc[i] * sAct * sW, sAct));
   }

   SOFIE_ONNX_QDQ_QuantMatMul_Chain::Session<Gpu> model("ONNX_QDQ_QuantMatMul_Chain_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(model, M * D, input_d), layer, "four chained MatMul layers");
}

// MatMul -> Q/DQ -> Relu -> Q/DQ -> MatMul: epilogue absorption of the Relu pair and the int8
// carrier handoff between layers. Mirrors emit_matmul_mlp.
TEST_F(QuantizationAlpakaTest, QdqMatMulMlpMatchesExactReference)
{
   constexpr Idx M = 32, K = 256, H = 256;
   constexpr double sIn = 0.03125, sW = 0.015625, sMid = 0.125, sOut = 0.25;
   const auto x = DenseInputCodes(M, K);

   const auto acc1 = DenseAccumulate(x, M, K, H, [](Idx k, Idx n) { return GeneratorInt8Code(k * H + n, 3); });
   std::vector<std::int8_t> hidden(acc1.size());
   for (Idx i = 0; i < acc1.size(); ++i) {
      const int mid = EncodeInt8(acc1[i] * sIn * sW, sMid);
      hidden[i] = static_cast<std::int8_t>(EncodeInt8(std::max(mid * sMid, 0.0), sMid));   // Relu, s_act == s_mid
   }
   const auto acc2 = DenseAccumulate(hidden, M, H, H, [](Idx k, Idx n) { return GeneratorInt8Code(k * H + n, 5); });
   std::vector<std::int8_t> expected(acc2.size());
   for (Idx i = 0; i < acc2.size(); ++i)
      expected[i] = static_cast<std::int8_t>(EncodeInt8(acc2[i] * sMid * sW, sOut));

   auto x_d = ToDevice(x);
   SOFIE_ONNX_QDQ_QuantMatMulMLP::Session<Gpu> model("ONNX_QDQ_QuantMatMulMLP_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(model, M * H, x_d), expected, "two-layer MatMul MLP");
}

// A dense block crossing four grids: int8 hidden, a uint8 activation grid, the int8 input grid of
// the second Gemm, and the int8 output, each behind a Clip. Mirrors emit_onnx_qdq_gridcrossing.
TEST_F(QuantizationAlpakaTest, QdqGridCrossingMatchesExactReference)
{
   constexpr Idx M = 8 * 64, D = 128, H = 256;
   constexpr double s7 = 0.0078125, s8 = 0.00390625;   // 2^-7 (int8 grids), 2^-8 (weights, uint8 grid)
   auto w1 = [](Idx k, Idx n) {
      const Idx i = k * H + n;
      return static_cast<int>((i * 2 - i / 256 + 3) % 15) - 7;
   };
   auto w2 = [](Idx k, Idx n) { return static_cast<int>(((k * D + n) * 2 + 9) % 15) - 7; };
   auto bias1 = [](Idx n) { return (static_cast<double>(n % 5) - 2.0) * 0x1p-13; };
   auto bias2 = [](Idx n) { return (static_cast<double>(n % 3) - 1.0) * 0x1p-14; };

   // Half-step inputs exercise round-half-even at the first boundary.
   std::vector<float> x(M * D);
   std::vector<std::int8_t> xq(x.size());
   for (Idx i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>((static_cast<int>(i * 13 + 5) % 257 - 128) * s8);
      xq[i] = static_cast<std::int8_t>(EncodeInt8(x[i], s7));
   }

   const auto acc1 = DenseAccumulate(xq, M, D, H, w1);
   std::vector<std::int8_t> f(acc1.size());
   for (Idx m = 0; m < M; ++m)
      for (Idx n = 0; n < H; ++n) {
         const int h = EncodeInt8(Clamp(acc1[m * H + n] * s7 * s8 + bias1(n), -1.0, 0.9921875), s7);
         const double a = Clamp(std::nearbyint(Clamp(h * s7, 0.0, 0.99609375) / s8), 0.0, 255.0);   // uint8 grid
         f[m * H + n] = static_cast<std::int8_t>(EncodeInt8(Clamp(a * s8, 0.0, 0.9921875), s7));
      }
   const auto acc2 = DenseAccumulate(f, M, H, D, w2);
   std::vector<float> expected(acc2.size());
   for (Idx m = 0; m < M; ++m)
      for (Idx n = 0; n < D; ++n)
         expected[m * D + n] = FakeQuantInt8(Clamp(acc2[m * D + n] * s7 * s8 + bias2(n), -1.0, 0.9921875), s7);

   auto x_d = ToDevice(x);
   SOFIE_ONNX_QDQ_GridCrossing::Session<Gpu> model("ONNX_QDQ_GridCrossing_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, M * D, x_d), expected, "dense block across int8 / uint8 grids");
}

// ---- int8 conv variants ------------------------------------------------------------------------
// All three take int8 codes [1, 64, 256] and return int8 codes; input scale 2^-3, output 2^-2.

namespace {

constexpr Idx kConvC = 64, kConvL = 256;

std::vector<std::int8_t> ConvInputCodes()
{
   std::vector<std::int8_t> codes(kConvC * kConvL);
   for (Idx c = 0; c < kConvC; ++c)
      for (Idx p = 0; p < kConvL; ++p)
         codes[c * kConvL + p] = static_cast<std::int8_t>(static_cast<int>((c * 7 + p * 3) % 31) - 15);
   return codes;
}

} // namespace

TEST_F(QuantizationAlpakaTest, Int8ConvVariantsMatchExactReference)
{
   const auto x = ConvInputCodes();
   auto x_d = ToDevice(x);
   std::vector<std::int8_t> expected(kConvC * kConvL);

   // Input zero point 1 on the input and the output: the direct centered-affine kernel.
   // Mirrors emit_asymmetric_conv.
   for (Idx oc = 0; oc < kConvC; ++oc)
      for (Idx p = 0; p < kConvL; ++p) {
         std::int32_t acc = 0;
         for (Idx ic = 0; ic < kConvC; ++ic)
            acc += (x[ic * kConvL + p] - 1) * GeneratorInt8Code(oc * kConvC + ic);
         expected[oc * kConvL + p] = static_cast<std::int8_t>(EncodeAffine(acc * 0.125 * 0.0625, 0.25, 1));
      }
   SOFIE_ONNX_QDQ_AsymmetricConv::Session<Gpu> asymmetric("ONNX_QDQ_AsymmetricConv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(asymmetric, expected.size(), x_d), expected, "asymmetric 1x1 Conv");

   // Depthwise (group == channels), kernel 3, padding 1: the direct depthwise kernel.
   // Mirrors emit_depthwise_conv.
   for (Idx c = 0; c < kConvC; ++c)
      for (Idx p = 0; p < kConvL; ++p) {
         std::int32_t acc = 0;
         for (Idx k = 0; k < 3; ++k) {
            const long long q = static_cast<long long>(p + k) - 1;
            if (q >= 0 && q < static_cast<long long>(kConvL))
               acc += x[c * kConvL + q] * GeneratorInt8Code(c * 3 + k);
         }
         expected[c * kConvL + p] = static_cast<std::int8_t>(EncodeInt8(acc * 0.125 * 0.0625, 0.25));
      }
   SOFIE_ONNX_QDQ_DepthwiseConv::Session<Gpu> depthwise("ONNX_QDQ_DepthwiseConv_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(depthwise, expected.size(), x_d), expected, "depthwise Conv");

   // Per-output-channel weight scales 2^-(4 + oc % 2). Mirrors emit_per_channel_conv.
   for (Idx oc = 0; oc < kConvC; ++oc)
      for (Idx p = 0; p < kConvL; ++p) {
         std::int32_t acc = 0;
         for (Idx ic = 0; ic < kConvC; ++ic)
            acc += x[ic * kConvL + p] * GeneratorInt8Code(oc * kConvC + ic);
         expected[oc * kConvL + p] =
            static_cast<std::int8_t>(EncodeInt8(acc * 0.125 * std::ldexp(1.0, -4 - static_cast<int>(oc % 2)), 0.25));
      }
   SOFIE_ONNX_QDQ_QuantConv_PerChannelWeight::Session<Gpu> perChannel(
      "ONNX_QDQ_QuantConv_PerChannelWeight_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(perChannel, expected.size(), x_d), expected, "per-channel-weight Conv");
}

// Conv -> Q/DQ -> Sigmoid -> Q on the 1/256, zero point -128 grid; the Sigmoid runs in the conv's
// epilogue, in float as the float operator does. No input of the Sigmoid lands near a rounding tie
// of the output grid. Mirrors emit_conv_sigmoid.
TEST_F(QuantizationAlpakaTest, QdqConvSigmoidMatchesExactReference)
{
   const auto x = ConvInputCodes();
   auto x_d = ToDevice(x);
   std::vector<std::int8_t> expected(kConvC * kConvL);
   for (Idx oc = 0; oc < kConvC; ++oc)
      for (Idx p = 0; p < kConvL; ++p) {
         std::int32_t acc = 0;
         for (Idx ic = 0; ic < kConvC; ++ic)
            acc += x[ic * kConvL + p] * GeneratorInt8Code(oc * kConvC + ic);
         const float mid = static_cast<float>(EncodeInt8(acc * 0.125 * 0.0625, 0.25) * 0.25);
         expected[oc * kConvL + p] =
            static_cast<std::int8_t>(EncodeAffine(1.0f / (1.0f + std::exp(-mid)), 0.00390625, -128));
      }
   SOFIE_ONNX_QDQ_QuantConv_Sigmoid::Session<Gpu> model("ONNX_QDQ_QuantConv_Sigmoid_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(model, expected.size(), x_d), expected, "Conv -> Q/DQ -> Sigmoid");
}

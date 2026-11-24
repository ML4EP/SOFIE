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

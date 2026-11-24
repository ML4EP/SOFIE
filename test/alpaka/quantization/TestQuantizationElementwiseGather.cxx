// Int8 elementwise Add / Mul and Gather from an int8 table. The FP8 counterparts are in
// TestQuantizationFP8.cxx.

#include "QuantizationTestFixture.hxx"

#include "ONNX_QDQ_AsymmetricElementwiseAdd_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_SymmetricElementwiseMul_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_GatherTable_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_GatherTable_PerChannel_FromONNX_GPU_ALPAKA.hxx"

namespace {
constexpr Idx kRows = 8, kCols = 16;
} // namespace

// Zero point 2 on both operands and the output, B broadcast from [1, 16]:
// y = saturate(round(((a - 2) + (b - 2)) * s / s) + 2) = saturate(a + b - 2).
// Inputs span the whole int8 range so the saturation fires. Mirrors emit_asymmetric_elementwise_add.
TEST_F(QuantizationAlpakaTest, AsymmetricElementwiseAddMatchesExactReference)
{
   constexpr double scale = 0.25;
   std::vector<std::int8_t> a(kRows * kCols), expected(a.size());
   for (Idx i = 0; i < a.size(); ++i) {
      a[i] = static_cast<std::int8_t>(static_cast<int>((i * 37 + 11) % 256) - 128);
      const double real = (a[i] - 2) * scale + (GeneratorInt8Code(i % kCols) - 2) * scale;
      expected[i] = static_cast<std::int8_t>(EncodeAffine(real, scale, 2));
   }
   auto a_d = ToDevice(a);
   SOFIE_ONNX_QDQ_AsymmetricElementwiseAdd::Session<Gpu> model(
      "ONNX_QDQ_AsymmetricElementwiseAdd_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<std::int8_t>(model, a.size(), a_d), expected, "asymmetric int8 Add");
}

// Symmetric Mul on one grid (scale 0.5): the input is quantized at the boundary (half-step values
// exercise round-half-even), multiplied by a [1, 16] int8 constant and fake-quantized again.
// Mirrors emit_affine_mul.
TEST_F(QuantizationAlpakaTest, SymmetricElementwiseMulMatchesExactReference)
{
   constexpr double scale = 0.5;
   std::vector<float> x(kRows * kCols), expected(x.size());
   for (Idx i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>((static_cast<int>((i * 5 + 2) % 39) - 19) * 0.25);
      const int w = static_cast<int>((i % kCols) * 3 % 11) - 5;
      expected[i] = FakeQuantInt8(EncodeInt8(x[i], scale) * scale * (w * scale), scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_SymmetricElementwiseMul::Session<Gpu> model("QDQ_SymmetricElementwiseMul_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, x.size(), x_d), expected, "symmetric int8 Mul");
}

// Gather from a [6, 4] int8 table behind a DequantizeLinear, per-tensor and per-row scales. A
// negative index counts from the end. Mirrors emit_qdq_gather.
TEST_F(QuantizationAlpakaTest, Int8GatherTableMatchesExactReference)
{
   constexpr Idx rows = 6, cols = 4;
   const std::vector<std::int64_t> indices{4, 0, -1};
   auto indices_d = ToDevice(indices);

   auto expectedFor = [&](auto rowScale) {
      std::vector<float> y;
      for (std::int64_t index : indices) {
         const Idx row = static_cast<Idx>(index < 0 ? index + static_cast<std::int64_t>(rows) : index);
         for (Idx c = 0; c < cols; ++c)
            y.push_back(static_cast<float>(GeneratorInt8Code(row * cols + c) * rowScale(row)));
      }
      return y;
   };

   SOFIE_ONNX_QDQ_GatherTable::Session<Gpu> perTensor("ONNX_QDQ_GatherTable_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(perTensor, indices.size() * cols, indices_d),
               expectedFor([](Idx) { return 0.0625; }), "per-tensor int8 table Gather");

   SOFIE_ONNX_QDQ_GatherTable_PerChannel::Session<Gpu> perRow(
      "ONNX_QDQ_GatherTable_PerChannel_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(perRow, indices.size() * cols, indices_d),
               expectedFor([](Idx row) { return std::ldexp(1.0, -3 - static_cast<int>(row % 2)); }),
               "per-row int8 table Gather");
}

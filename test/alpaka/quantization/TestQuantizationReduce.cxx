// CUDA tests for quantized reductions (ReduceMean, ReduceL2) fused by FusibleFloatHandler.
// Mirrors emit_quantized_reduce in QuantizedModelGenerator.py.

#include "QuantizationTestFixture.hxx"

#include "QDQ_ReduceMean_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_ReduceL2_FromONNX_GPU_ALPAKA.hxx"

TEST_F(QuantizationAlpakaTest, QDQReduceMeanMatchesExactReference)
{
   constexpr double scale = 0.125;
   std::vector<float> x(4 * 8);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 7 + 3) % 13) - 6.0f) * 0.25f;

   std::vector<float> expected(4);
   for (Idx r = 0; r < 4; ++r) {
      double sum = 0.0;
      for (Idx c = 0; c < 8; ++c)
         sum += EncodeInt8(x[r * 8 + c], scale) * scale;
      expected[r] = FakeQuantInt8(sum / 8.0, scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_ReduceMean::Session<Gpu> model("QDQ_ReduceMean_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 ReduceMean");
}

TEST_F(QuantizationAlpakaTest, FP16ReduceL2MatchesReference)
{
   std::vector<float> x(4 * 8);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 9) - 4.0f) * 0.5f;

   std::vector<float> expected(4);
   for (Idx r = 0; r < 4; ++r) {
      double sumSq = 0.0;
      for (Idx c = 0; c < 8; ++c) {
         const double v = RoundToFp16(x[r * 8 + c]);
         sumSq += v * v;
      }
      expected[r] = static_cast<float>(RoundToFp16(std::sqrt(sumSq)));
   }
   auto x_d = ToDevice(x);
   SOFIE_FP16_ReduceL2::Session<Gpu> model("FP16_ReduceL2_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinFp16Ulps(Infer<float>(model, expected.size(), x_d), expected, 1.0, "fp16 ReduceL2");
}

// CUDA tests for quantized pooling (MaxPool, GlobalAveragePool) fused by FusibleFloatHandler.
// Mirrors emit_quantized_pool in QuantizedModelGenerator.py.

#include "QuantizationTestFixture.hxx"

#include "QDQ_MaxPool_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_GlobalAvgPool_FromONNX_GPU_ALPAKA.hxx"

TEST_F(QuantizationAlpakaTest, QDQMaxPoolMatchesExactReference)
{
   constexpr double scale = 0.25;
   std::vector<float> x(2 * 4 * 4 * 4);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 7 + 3) % 17) - 8.0f) * 0.25f;
   // Force an all-negative 2x2 window so MaxPool's -INFINITY initialization is exercised.
   x[0] = -2.0f;
   x[1] = -1.5f;
   x[4] = -1.0f;
   x[5] = -0.5f;

   std::vector<float> expected(2 * 4 * 2 * 2);
   for (Idx nc = 0; nc < 8; ++nc) {
      for (Idx oh = 0; oh < 2; ++oh) {
         for (Idx ow = 0; ow < 2; ++ow) {
            double m = -1e30;
            for (Idx kh = 0; kh < 2; ++kh)
               for (Idx kw = 0; kw < 2; ++kw)
                  m = std::max(m, EncodeInt8(x[nc * 16 + (oh * 2 + kh) * 4 + (ow * 2 + kw)], scale) * scale);
            expected[nc * 4 + oh * 2 + ow] = FakeQuantInt8(m, scale);
         }
      }
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_MaxPool::Session<Gpu> model("QDQ_MaxPool_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 MaxPool");
}

TEST_F(QuantizationAlpakaTest, QDQGlobalAvgPoolMatchesExactReference)
{
   constexpr double scale = 0.25;
   std::vector<float> x(2 * 4 * 2 * 2);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 9) - 4.0f) * 0.25f;

   std::vector<float> expected(2 * 4);
   for (Idx nc = 0; nc < 8; ++nc) {
      double sum = 0.0;
      for (Idx s = 0; s < 4; ++s)
         sum += EncodeInt8(x[nc * 4 + s], scale) * scale;
      expected[nc] = FakeQuantInt8(sum / 4.0, scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_GlobalAvgPool::Session<Gpu> model("QDQ_GlobalAvgPool_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 GlobalAveragePool");
}

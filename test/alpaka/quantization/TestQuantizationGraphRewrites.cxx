// Graph rewrites the workflow performs around boundaries: reading an existing carrier across a
// Reshape, collapsing duplicate decodes, propagating carriers through data movement, and absorbing
// a decode into a round trip. Each fixture is built so the rewrite must not change a single value.

#include "QuantizationTestFixture.hxx"

#include "ONNX_QDQ_CarrierHandoff_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_DuplicateDecode_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_MovementCarrier_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_DecodeAbsorb_FromONNX_GPU_ALPAKA.hxx"

namespace {

// Values shared by the DuplicateDecode and MovementCarrier fixtures; their grids make
// quantization the identity, so the references are plain float arithmetic.
constexpr double kSmallInScale = 0.25, kSmallWeightScale = 0.125;

double SmallX(std::size_t i)
{
   return (static_cast<double>((i * 7 + 3) % 13) - 6.0) * kSmallInScale;
}
double SmallW(std::size_t i)
{
   return (static_cast<double>((i * 5 + 2) % 11) - 5.0) * kSmallWeightScale;
}
double SmallBias(std::size_t i)
{
   return static_cast<double>((i * 3 + 1) % 7) - 3.0;
}

} // namespace

// Two fake-quant boundaries on one grid split by a Reshape; the dense region reads the existing
// int8 carrier. Mirrors emit_onnx_qdq_carrierhandoff in QuantizedModelGenerator.py.
TEST_F(QuantizationAlpakaTest, QdqCarrierHandoffMatchesExactReference)
{
   constexpr Idx kM = 32 * 32, kK = 128, kN = 128;
   constexpr double kInScale = 0.0078125, kWeightScale = 0.0078125, kOutScale = 0.015625;

   auto weightValue = [](std::size_t k, std::size_t n) { return static_cast<int>((k * 23 + n * 11) % 13) - 6; };
   auto biasValue = [](std::size_t n) { return (static_cast<double>(n % 7) - 3.0) * kInScale * kWeightScale * 8.0; };
   auto inputValue = [](std::size_t i) { return static_cast<int>((i * 17 + 3) % 61) - 30; };

   std::vector<float> input(kM * kK);
   for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>(inputValue(i) * kInScale);

   // Both boundaries are on kInScale and the values are exactly representable, so the second
   // quantization is the identity and the accumulator is the integer dot product.
   std::vector<float> expected(kM * kN);
   for (std::size_t m = 0; m < kM; ++m)
      for (std::size_t n = 0; n < kN; ++n) {
         std::int32_t acc = 0;
         for (std::size_t k = 0; k < kK; ++k)
            acc += inputValue(m * kK + k) * weightValue(k, n);
         expected[m * kN + n] = FakeQuantInt8(acc * kInScale * kWeightScale + biasValue(n), kOutScale);
      }

   auto input_d = ToDevice(input);
   SOFIE_ONNX_QDQ_CarrierHandoff::Session<Gpu> model("ONNX_QDQ_CarrierHandoff_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), input_d), expected, "int8 carrier handoff");
}

// Per-consumer DequantizeLinear copies from a Q/DQ exporter collapse to one decode plus views.
// Same carrier and grid, so the comparison is bit for bit. Mirrors emit_duplicate_decodes.
TEST_F(QuantizationAlpakaTest, DuplicateDecodesCollapseWithoutChangingValues)
{
   constexpr Idx kN = 16;
   std::vector<float> input(kN), expected(kN);
   for (std::size_t i = 0; i < kN; ++i) {
      const double x = SmallX(i);
      input[i] = static_cast<float>(x);
      expected[i] = static_cast<float>(x * SmallW(i) + x * SmallW(i + 3) + (x + SmallBias(i)));
   }

   auto input_d = ToDevice(input);
   SOFIE_QDQ_DuplicateDecode::Session<Gpu> model("QDQ_DuplicateDecode_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, kN, input_d), expected, "collapsed duplicate decodes");
}

// Movement runs (Reshape, Transpose) rewire onto the carrier and the bracketing Q/DQ pairs are
// removed. Mirrors emit_movement_carrier.
TEST_F(QuantizationAlpakaTest, MovementCarrierPropagationMatchesExactReference)
{
   constexpr Idx kM = 8, kK = 32, kRows = 4, kCols = 64, kN = 4;

   std::vector<float> input(kM * kK);
   for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>(SmallX(i));

   // The Reshape and Transpose are pure data movement; the reference indexes the input directly.
   std::vector<float> expected(kCols * kN);
   for (std::size_t c = 0; c < kCols; ++c)
      for (std::size_t n = 0; n < kN; ++n) {
         double acc = SmallBias(n);
         for (std::size_t r = 0; r < kRows; ++r)
            acc += SmallX(r * kCols + c) * SmallW(r * kN + n);
         expected[c * kN + n] = static_cast<float>(acc);
      }

   auto input_d = ToDevice(input);
   SOFIE_QDQ_MovementCarrier::Session<Gpu> model("QDQ_MovementCarrier_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), input_d), expected, "carrier through Reshape / Transpose");
}

// The absorbed decode: one kernel spans the coarse grid's decode and the fine grid's round trip,
// so a wrong scale on either side shifts that whole branch. Mirrors emit_onnx_qdq_decodeabsorb.
TEST_F(QuantizationAlpakaTest, QdqDecodeAbsorbMatchesExactReference)
{
   constexpr Idx elements = 64 * 128;
   constexpr double kAct = 0.015625, kFine = 0.0078125;

   // Codes are multiples of four, so the crossing onto the coarse grid divides exactly and the
   // reference carries no rounding of its own; the saturation still fires on both ends.
   auto codeX = [](std::size_t i) { return 4 * (static_cast<int>((i * 13 + 5) % 33) - 16); };
   auto codeY = [](std::size_t i) { return 4 * (static_cast<int>((i * 7 + 3) % 13) - 6); };
   auto saturate = [](int v) { return v < -128 ? -128 : (v > 127 ? 127 : v); };

   std::vector<float> x(elements), y(elements), expectedChained(elements), expectedFine(elements);
   for (std::size_t i = 0; i < elements; ++i) {
      const int cx = codeX(i), cy = codeY(i);
      x[i] = static_cast<float>(cx * kAct);
      y[i] = static_cast<float>(cy * kAct);
      const int coarse = saturate((cx + cy) / 4);
      expectedChained[i] = static_cast<float>(saturate(4 * coarse + cx) * kAct);
      expectedFine[i] = static_cast<float>(saturate(8 * coarse) * kFine);
   }

   auto x_d = ToDevice(x);
   auto y_d = ToDevice(y);
   SOFIE_ONNX_QDQ_DecodeAbsorb::Session<Gpu> model("ONNX_QDQ_DecodeAbsorb_FromONNX_GPU_ALPAKA.dat");
   auto results = model.infer(x_d, y_d);
   ExpectExact(ReadBack<float>(results[1], elements), expectedFine, "the branch whose decode the round trip absorbed");
   // The branch that keeps the coarse carrier alive; the absorption leaves it unchanged.
   ExpectExact(ReadBack<float>(results[0], elements), expectedChained, "the branch reading the coarse carrier natively");
}

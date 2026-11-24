// Batched activation x activation MatMul on quantized codes: both operands are runtime tensors,
// B passes through a Transpose, and the output may be clipped or permuted. Ends with the attention
// chain, whose score MatMul reads two projections' codes through head permutations.

#include "QuantizationTestFixture.hxx"

#include "ONNX_QDQ_BatchedMatMul_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_BatchedMatMul_NarrowClip_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_BatchedMatMul_TransposedOutput_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_AttentionChain_FromONNX_GPU_ALPAKA.hxx"
#include "ONNX_QDQ_AttentionSoftmax_FromONNX_GPU_ALPAKA.hxx"

namespace {

// Mirrors emit_onnx_qdq_batchedmatmul and its _narrowclip / _transposedoutput variants in
// QuantizedModelGenerator.py: q[B,H,T,D] @ transpose(k)[B,H,D,T].
constexpr Idx kB = 32, kH = 8, kT = 32, kD = 16;
constexpr double kScaleA = 0.0078125, kScaleB = 0.00390625;

// Operand values in grid units, small enough that quantization never clamps; the accumulator is
// the exact integer dot product.
int AValue(std::size_t i)
{
   return static_cast<int>((i * 13 + 5) % 97) - 48;
}
int BValue(std::size_t i)
{
   return static_cast<int>((i * 29 + 11) % 83) - 41;
}

std::size_t OperandIndex(std::size_t b, std::size_t h, std::size_t t, std::size_t d)
{
   return ((b * kH + h) * kT + t) * kD + d;
}

std::vector<float> Operand(int (*value)(std::size_t), double scale)
{
   std::vector<float> values(kB * kH * kT * kD);
   for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<float>(value(i) * scale);
   return values;
}

// Returns the real scores sA * sB * alpha * sum_d A[b,h,m,d] * B[b,h,n,d], indexed [B,H,T,T].
// QuantizeLinear is elementwise, so quantizing before or after the Transpose agrees.
std::vector<double> Scores(double alpha)
{
   std::vector<double> scores(kB * kH * kT * kT);
   for (std::size_t b = 0; b < kB; ++b)
      for (std::size_t h = 0; h < kH; ++h)
         for (std::size_t m = 0; m < kT; ++m)
            for (std::size_t n = 0; n < kT; ++n) {
               std::int32_t acc = 0;
               for (std::size_t d = 0; d < kD; ++d)
                  acc += AValue(OperandIndex(b, h, m, d)) * BValue(OperandIndex(b, h, n, d));
               scores[((b * kH + h) * kT + m) * kT + n] = acc * kScaleA * kScaleB * alpha;
            }
   return scores;
}

} // namespace

class QuantizedBatchedMatMulTest : public QuantizationAlpakaTest {
protected:
   // Runs a batched fixture on the shared operands and returns its [B,H,T,T]-sized output.
   template <typename TModel>
   std::vector<float> Run(const char *weightFile)
   {
      auto a_d = ToDevice(Operand(&AValue, kScaleA));
      auto b_d = ToDevice(Operand(&BValue, kScaleB));
      TModel model(weightFile);
      return Infer<float>(model, kB * kH * kT * kT, a_d, b_d);
   }

   // The scores fake-quantized on `scale`, codes saturated to [lo, hi].
   static std::vector<float> Expected(double alpha, double scale, int lo, int hi)
   {
      const auto scores = Scores(alpha);
      std::vector<float> expected(scores.size());
      for (std::size_t i = 0; i < scores.size(); ++i)
         expected[i] = FakeQuantInt8(scores[i], scale, lo, hi);
      return expected;
   }
};

// A scalar Mul of 0.25 after the MatMul folds into the epilogue alpha.
constexpr double kAlpha = 0.25, kOutScale = 0.00048828125;

TEST_F(QuantizedBatchedMatMulTest, MatchesExactReference)
{
   ExpectExact(Run<SOFIE_ONNX_QDQ_BatchedMatMul::Session<Gpu>>("ONNX_QDQ_BatchedMatMul_FromONNX_GPU_ALPAKA.dat"),
               Expected(kAlpha, kOutScale, -128, 127), "batched activation x activation MatMul");
}

// An output Clip narrower than the int8 grid, folded into the output clamp.
TEST_F(QuantizedBatchedMatMulTest, NarrowOutputClipMatchesExactReference)
{
   ExpectExact(Run<SOFIE_ONNX_QDQ_BatchedMatMul_NarrowClip::Session<Gpu>>(
                  "ONNX_QDQ_BatchedMatMul_NarrowClip_FromONNX_GPU_ALPAKA.dat"),
               Expected(kAlpha, kOutScale, -64, 63), "batched MatMul with a narrow output clip");
}

// A Transpose on the output chain: the boundary behind it defines the grid, and the Transpose
// stays unabsorbed so the permutation is kept. No alpha here, so the output grid is 4x coarser.
TEST_F(QuantizedBatchedMatMulTest, TransposedOutputChainMatchesExactReference)
{
   constexpr double kOutScaleT = 0.001953125;
   // The graph permutes [B, H, T, T] -> [B, T, H, T] and flattens the tail, so the value computed
   // at (b, h, m, n) lands at [(b*T + m)*H*T + h*T + n].
   const auto scores = Expected(1.0, kOutScaleT, -128, 127);
   std::vector<float> expected(scores.size());
   for (std::size_t b = 0; b < kB; ++b)
      for (std::size_t h = 0; h < kH; ++h)
         for (std::size_t m = 0; m < kT; ++m)
            for (std::size_t n = 0; n < kT; ++n)
               expected[(b * kT + m) * kH * kT + h * kT + n] = scores[((b * kH + h) * kT + m) * kT + n];

   ExpectExact(Run<SOFIE_ONNX_QDQ_BatchedMatMul_TransposedOutput::Session<Gpu>>(
                  "ONNX_QDQ_BatchedMatMul_TransposedOutput_FromONNX_GPU_ALPAKA.dat"),
               expected, "batched MatMul with a Transpose on its output chain");
}

// The attention chain: two projections of one input, head permutations, and the score MatMul.
// The Transpose permutes codes, not floats, so a wrong index maps a code onto another element and
// the scores diverge. Mirrors emit_onnx_qdq_attentionchain in QuantizedModelGenerator.py.
TEST_F(QuantizationAlpakaTest, QdqAttentionChainMatchesExactReference)
{
   constexpr Idx kBatch = 8, kSeq = 64, kModel = 128, kHeads = 4, kHeadDim = 32;
   constexpr Idx kM = kBatch * kSeq;
   constexpr double kAct = 0.0078125, kWeight = 0.00390625, kScore = 0.0009765625;

   auto weightValue = [](std::size_t k, std::size_t n, int salt) {
      return static_cast<int>((k * 31 + n * 17 + salt) % 15) - 7;
   };

   std::vector<float> input(kM * kModel);
   std::vector<int> inputCodes(input.size());
   for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<float>((static_cast<int>(i * 13 + 5) % 65) - 32) * static_cast<float>(kAct);
      inputCodes[i] = EncodeInt8(input[i], kAct);
   }

   // Each projection's codes, clipped onto its output grid as the dense epilogue writes them.
   auto project = [&](int salt, int biasMod, double biasOffset) {
      std::vector<int> codes(kM * kModel);
      for (std::size_t m = 0; m < kM; ++m)
         for (std::size_t n = 0; n < kModel; ++n) {
            std::int64_t acc = 0;
            for (std::size_t k = 0; k < kModel; ++k)
               acc += static_cast<std::int64_t>(inputCodes[m * kModel + k]) * weightValue(k, n, salt);
            const double bias = (static_cast<double>(n % biasMod) - biasOffset) * kAct * kWeight * 4.0;
            codes[m * kModel + n] = EncodeInt8(static_cast<double>(acc) * kAct * kWeight + bias, kAct);
         }
      return codes;
   };
   const auto qCodes = project(0, 5, 2.0);
   const auto kCodes = project(5, 7, 3.0);

   // Both projections carry [B, T, heads, headDim]; the permutations pick heads from it.
   auto at = [&](const std::vector<int> &codes, std::size_t b, std::size_t t, std::size_t h, std::size_t d) {
      return codes[((b * kSeq + t) * kHeads + h) * kHeadDim + d];
   };
   std::vector<float> expected(kBatch * kHeads * kSeq * kSeq);
   for (std::size_t b = 0; b < kBatch; ++b)
      for (std::size_t h = 0; h < kHeads; ++h)
         for (std::size_t i = 0; i < kSeq; ++i)
            for (std::size_t j = 0; j < kSeq; ++j) {
               std::int64_t acc = 0;
               for (std::size_t d = 0; d < kHeadDim; ++d)
                  acc += static_cast<std::int64_t>(at(qCodes, b, i, h, d)) * at(kCodes, b, j, h, d);
               expected[((b * kHeads + h) * kSeq + i) * kSeq + j] =
                  FakeQuantInt8(static_cast<double>(acc) * kAct * kAct, kScore);
            }

   auto input_d = ToDevice(input);
   SOFIE_ONNX_QDQ_AttentionChain::Session<Gpu> model("ONNX_QDQ_AttentionChain_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), input_d), expected,
               "attention scores (codes permuted into the score MatMul)");
}

// The exporter-shaped attention block: Q/K projections (Gemm + bias), Clip + Q/DQ on the
// activation grid, head Reshape / Transpose with Q/DQ pairs between, the score MatMul clipped
// onto its grid, then a float Softmax. The scores are exact; the Softmax is compared with a
// relative tolerance (one score code moves p by ~1e-3 relative). Mirrors
// emit_onnx_qdq_attentionsoftmax in QuantizedModelGenerator.py.
TEST_F(QuantizationAlpakaTest, QdqAttentionSoftmaxMatchesReference)
{
   constexpr Idx kBatch = 8, kSeq = 64, kModel = 128, kHeads = 4, kHeadDim = 32;
   constexpr Idx kM = kBatch * kSeq;
   constexpr double kAct = 0x1p-7, kWeight = 0x1p-8, kScore = 0x1p-10;

   std::vector<float> input(kM * kModel);
   std::vector<int> inputCodes(input.size());
   for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<float>((static_cast<int>(i * 13 + 5) % 65) - 32) * static_cast<float>(kAct);
      inputCodes[i] = EncodeInt8(input[i], kAct);
   }

   // Gemm(x[512,128], W[128,128]) + bias, clipped to [-1, 127/128] (the int8 range) and encoded.
   auto project = [&](int weightOffset, int biasMod, double biasOffset) {
      std::vector<int> codes(kM * kModel);
      for (std::size_t m = 0; m < kM; ++m)
         for (std::size_t n = 0; n < kModel; ++n) {
            std::int64_t acc = 0;
            for (std::size_t k = 0; k < kModel; ++k)
               acc += static_cast<std::int64_t>(inputCodes[m * kModel + k]) *
                      (static_cast<int>(((k * kModel + n) * 2 + weightOffset) % 15) - 7);
            const double bias = (static_cast<double>(n % biasMod) - biasOffset) * 0x1p-13;
            codes[m * kModel + n] = EncodeInt8(static_cast<double>(acc) * kAct * kWeight + bias, kAct);
         }
      return codes;
   };
   const auto qCodes = project(0, 5, 2.0);
   const auto kCodes = project(5, 7, 3.0);

   // q heads are [B, T, H, Dh] -> [B, H, T, Dh]; k heads -> [B, H, Dh, T]; scores [B, H, T, T].
   auto at = [&](const std::vector<int> &codes, std::size_t b, std::size_t t, std::size_t h, std::size_t d) {
      return codes[((b * kSeq + t) * kHeads + h) * kHeadDim + d];
   };
   std::vector<float> expected(kBatch * kHeads * kSeq * kSeq);
   std::vector<double> row(kSeq);
   for (std::size_t b = 0; b < kBatch; ++b)
      for (std::size_t h = 0; h < kHeads; ++h)
         for (std::size_t i = 0; i < kSeq; ++i) {
            double rowMax = -1e300, sum = 0.0;
            for (std::size_t j = 0; j < kSeq; ++j) {
               std::int64_t acc = 0;
               for (std::size_t d = 0; d < kHeadDim; ++d)
                  acc += static_cast<std::int64_t>(at(qCodes, b, i, h, d)) * at(kCodes, b, j, h, d);
               row[j] = FakeQuantInt8(static_cast<double>(acc) * kAct * kAct, kScore);
               rowMax = std::max(rowMax, row[j]);
            }
            for (std::size_t j = 0; j < kSeq; ++j)
               sum += (row[j] = std::exp(row[j] - rowMax));
            for (std::size_t j = 0; j < kSeq; ++j)
               expected[((b * kHeads + h) * kSeq + i) * kSeq + j] = static_cast<float>(row[j] / sum);
         }

   auto input_d = ToDevice(input);
   SOFIE_ONNX_QDQ_AttentionSoftmax::Session<Gpu> model("ONNX_QDQ_AttentionSoftmax_FromONNX_GPU_ALPAKA.dat");
   ExpectClose(Infer<float>(model, expected.size(), input_d), expected, 1e-5, "attention probabilities");
}

#ifndef SOFIE_TEST_QUANTIZATION_FIXTURE
#define SOFIE_TEST_QUANTIZATION_FIXTURE

// Shared fixture for the quantization tests: runs generated sessions on the Alpaka CUDA backend and
// compares their outputs bit for bit with host references. The emitFromONNXAlpaka fixture step
// generates the session headers from test/input_models/quantized, which
// test/QuantizedModelGenerator.py writes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <alpaka/alpaka.hpp>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

using Idx = std::size_t;
using Dim = alpaka::DimInt<1>;
using Ext1D = alpaka::Vec<Dim, Idx>;
using Gpu = alpaka::TagGpuCudaRt;

// ---- host references ----------------------------------------------------------------------

inline double Clamp(double value, double lo, double hi)
{
   return value < lo ? lo : (value > hi ? hi : value);
}

// Returns the int8 code of `real` on a grid of `scale`: round to nearest even, saturate to
// [lo, hi]. Saturating the code equals clipping the real value to [lo * scale, hi * scale] first.
inline int EncodeInt8(double real, double scale, int lo = -128, int hi = 127)
{
   return static_cast<int>(Clamp(std::nearbyint(real / scale), lo, hi));
}

// Returns `real` after a QuantizeLinear / DequantizeLinear round trip on an int8 grid of `scale`.
inline float FakeQuantInt8(double real, double scale, int lo = -128, int hi = 127)
{
   return static_cast<float>(EncodeInt8(real, scale, lo, hi) * scale);
}

// ONNX QuantizeLinear with a zero point: saturate(round(real / scale) + zeroPoint) to [lo, hi].
inline int EncodeAffine(double real, double scale, int zeroPoint, int lo = -128, int hi = 127)
{
   return static_cast<int>(Clamp(std::nearbyint(real / scale) + zeroPoint, lo, hi));
}

// The generator's int8_codes(name, shape, seed): ((i * seed + 1) % 15) - 7.
inline int GeneratorInt8Code(std::size_t i, std::size_t seed = 3)
{
   return static_cast<int>((i * seed + 1) % 15) - 7;
}

// Rounds `value` onto the E4M3 (FLOAT8E4M3FN) grid, nearest even, saturating at +-448 as ONNX
// Cast and QuantizeLinear do by default. Written from the format, independently of the library's
// codec: 3 mantissa bits, normals from 2^-6, subnormal step 2^-9.
inline double RoundToE4M3(double value)
{
   if (value == 0.0)
      return value;
   const double magnitude = std::fabs(value);
   const int exponent = std::max(static_cast<int>(std::floor(std::log2(magnitude))), -6);
   const double quantum = std::ldexp(1.0, exponent - 3);
   const double rounded = std::min(std::nearbyint(magnitude / quantum) * quantum, 448.0);
   return value < 0.0 ? -rounded : rounded;
}

// Shape and flags of the deterministic dense layers (QuantizedModelGenerator.py, linear fixtures).
struct QuantizedLinearTest {
   Idx m;
   Idx k;
   Idx n;
   bool matMul;
   bool hasBias;
   bool perChannelWeight;
};

inline std::int8_t QuantizedLinearTestInputValue(Idx index)
{
   return static_cast<std::int8_t>(((index * 5 + index / 7) % 31) - 15);
}

inline std::int8_t QuantizedLinearTestWeightValue(Idx index, Idx n)
{
   return static_cast<std::int8_t>(((index * 3 + index / 11 + n) % 29) - 14);
}

inline std::vector<std::int8_t> MakeQuantizedLinearTestInput(const QuantizedLinearTest &test)
{
   std::vector<std::int8_t> input(test.m * test.k);
   for (Idx i = 0; i < input.size(); ++i)
      input[i] = QuantizedLinearTestInputValue(i);
   return input;
}

// Exact int8 output codes of the dense fixtures: int32 accumulation, scale sX*sW/sY of 4/128
// (per channel: 3..6 / 128), rounded and saturated.
inline std::vector<std::int8_t> MakeQuantizedLinearTestExpected(const QuantizedLinearTest &test,
                                                                const std::vector<std::int8_t> &input)
{
   std::vector<std::int8_t> output(test.m * test.n);
   constexpr int scaleNumerators[] = {3, 4, 5, 6};
   for (Idx row = 0; row < test.m; ++row) {
      for (Idx column = 0; column < test.n; ++column) {
         std::int32_t accumulator = 0;
         for (Idx inner = 0; inner < test.k; ++inner) {
            const Idx weightIndex = test.matMul ? inner * test.n + column : column * test.k + inner;
            accumulator += static_cast<std::int32_t>(input[row * test.k + inner]) *
                           static_cast<std::int32_t>(QuantizedLinearTestWeightValue(weightIndex, test.n));
         }
         if (test.hasBias)
            accumulator += static_cast<std::int32_t>((column * 3) % 17) - 8;
         const int scaleNumerator = test.perChannelWeight ? scaleNumerators[column % 4] : 4;
         output[row * test.n + column] =
            static_cast<std::int8_t>(EncodeInt8(static_cast<double>(accumulator) * scaleNumerator, 128.0));
      }
   }
   return output;
}

// Rounds `value` to IEEE binary16, nearest even, with magnitudes from 65520 overflowing to
// infinity (ONNX Cast to FLOAT16). Written from the format, independently of the library's codec:
// 10 mantissa bits, normals from 2^-14, subnormal step 2^-24.
inline double RoundToFp16(double value)
{
   if (value != value || value == 0.0)
      return value;
   const double magnitude = std::fabs(value);
   double rounded = std::numeric_limits<double>::infinity();
   if (magnitude < 65520.0) {
      const int exponent = std::max(static_cast<int>(std::floor(std::log2(magnitude))), -14);
      const double quantum = std::ldexp(1.0, exponent - 10);
      rounded = std::nearbyint(magnitude / quantum) * quantum;
   }
   return value < 0.0 ? -rounded : rounded;
}

// What an fp16 kernel stores for a result it accumulated in float: float, then fp16.
inline float Fp16Result(double value)
{
   return static_cast<float>(RoundToFp16(static_cast<float>(value)));
}

// IEEE binary16 bits of `value`, which must already be an fp16 value (RoundToFp16).
inline std::uint16_t Fp16Bits(double value)
{
   if (value != value)
      return 0x7E00u;
   const std::uint16_t sign = std::signbit(value) ? 0x8000u : 0x0000u;
   const double magnitude = std::fabs(value);
   if (std::isinf(magnitude))
      return static_cast<std::uint16_t>(sign | 0x7C00u);
   if (magnitude < 0x1p-14)
      return static_cast<std::uint16_t>(sign | static_cast<unsigned>(magnitude * 0x1p24));
   const int exponent = static_cast<int>(std::floor(std::log2(magnitude)));
   const auto mantissa = static_cast<unsigned>(std::ldexp(magnitude, 10 - exponent)) - 1024u;
   return static_cast<std::uint16_t>(sign | (static_cast<unsigned>(exponent + 15) << 10) | mantissa);
}

// The value of IEEE binary16 bits.
inline double Fp16Value(std::uint16_t bits)
{
   const double sign = (bits & 0x8000u) ? -1.0 : 1.0;
   const int exponent = (bits >> 10) & 0x1F;
   const int mantissa = bits & 0x3FF;
   if (exponent == 0x1F)
      return mantissa != 0 ? std::numeric_limits<double>::quiet_NaN() : sign * std::numeric_limits<double>::infinity();
   if (exponent == 0)
      return sign * std::ldexp(mantissa, -24);
   return sign * std::ldexp(1024 + mantissa, exponent - 25);
}

// One unit in the last place of fp16 at `value` (the spacing of the fp16 grid around it).
inline double Fp16Ulp(double value)
{
   const double magnitude = std::fabs(value);
   const int exponent = magnitude == 0.0 ? -14 : std::max(static_cast<int>(std::floor(std::log2(magnitude))), -14);
   return std::ldexp(1.0, exponent - 10);
}

// ---- fixture ------------------------------------------------------------------------------

class QuantizationAlpakaTest : public ::testing::Test {
protected:
   alpaka::PlatformCpu hostPlatform;
   alpaka::DevCpu host;
   alpaka::PlatformCudaRt platform;
   alpaka::DevCudaRt device;
   alpaka::Queue<alpaka::DevCudaRt, alpaka::NonBlocking> queue;

   QuantizationAlpakaTest()
      : host(alpaka::getDevByIdx(hostPlatform, 0u)), device(alpaka::getDevByIdx(platform, 0u)), queue(device)
   {
   }

   void SetUp() override { cudaDeviceSynchronize(); }

   void TearDown() override
   {
      alpaka::wait(queue);
      cudaDeviceSynchronize();
   }

   // Copies `values` into a new device buffer.
   template <typename T>
   auto ToDevice(const std::vector<T> &values)
   {
      const Idx size = values.size();
      auto host_h = alpaka::allocBuf<T, Idx>(host, Ext1D::all(size));
      std::copy(values.begin(), values.end(), alpaka::getPtrNative(host_h));
      auto device_d = alpaka::allocBuf<T, Idx>(device, Ext1D::all(size));
      alpaka::memcpy(queue, device_d, host_h);
      alpaka::wait(queue);
      return device_d;
   }

   // Waits for the sessions' work, then copies `count` elements of a device buffer back.
   template <typename T, typename TBuf>
   std::vector<T> ReadBack(TBuf &buffer, Idx count)
   {
      alpaka::wait(queue);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      auto host_h = alpaka::allocBuf<T, Idx>(host, Ext1D::all(count));
      alpaka::memcpy(queue, host_h, buffer);
      alpaka::wait(queue);
      const T *data = alpaka::getPtrNative(host_h);
      return std::vector<T>(data, data + count);
   }

   // Runs `model` on `inputs` and returns its single output, `count` elements of type T.
   template <typename T, typename TModel, typename... TInputs>
   std::vector<T> Infer(TModel &model, Idx count, TInputs &...inputs)
   {
      auto result = model.infer(inputs...);
      return ReadBack<T>(result, count);
   }

   // Expects `actual` to equal `expected` bit for bit. Counts every mismatch and reports the
   // first five, so a wrong kernel does not flood the log.
   template <typename T>
   static void ExpectExact(const std::vector<T> &actual, const std::vector<T> &expected, const std::string &what)
   {
      ASSERT_EQ(actual.size(), expected.size()) << what;
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < expected.size(); ++i) {
         if (actual[i] == expected[i])
            continue;
         if (++mismatches <= 5) {
            if constexpr (std::is_integral_v<T>)
               ADD_FAILURE() << what << ": at i=" << i << " got " << static_cast<long long>(actual[i])
                             << ", expected " << static_cast<long long>(expected[i]);
            else
               ADD_FAILURE() << what << ": at i=" << i << " got " << actual[i] << ", expected " << expected[i];
         }
      }
      EXPECT_EQ(mismatches, 0u) << what << ": " << mismatches << " of " << expected.size()
                                << " elements differ from the exact reference";
   }

   // Expects `actual` within a relative tolerance of `expected`, for outputs that pass through a
   // float operator (Softmax) after the quantized region. Same reporting as ExpectExact.
   static void ExpectClose(const std::vector<float> &actual, const std::vector<float> &expected, double relTol,
                           const std::string &what)
   {
      ASSERT_EQ(actual.size(), expected.size()) << what;
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < expected.size(); ++i) {
         if (std::fabs(actual[i] - expected[i]) <= relTol * std::fabs(expected[i]))
            continue;
         if (++mismatches <= 5)
            ADD_FAILURE() << what << ": at i=" << i << " got " << actual[i] << ", expected " << expected[i];
      }
      EXPECT_EQ(mismatches, 0u) << what << ": " << mismatches << " of " << expected.size()
                                << " elements outside relative tolerance " << relTol;
   }

   // Expects `actual` within `ulps` fp16 ulps of `expected`, for fp16 outputs of float operators
   // (LayerNormalization, Softmax) whose internal arithmetic the reference does not replicate.
   static void ExpectWithinFp16Ulps(const std::vector<float> &actual, const std::vector<float> &expected, double ulps,
                                    const std::string &what)
   {
      ASSERT_EQ(actual.size(), expected.size()) << what;
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < expected.size(); ++i) {
         if (std::fabs(static_cast<double>(actual[i]) - expected[i]) <= ulps * Fp16Ulp(expected[i]))
            continue;
         if (++mismatches <= 5)
            ADD_FAILURE() << what << ": at i=" << i << " got " << actual[i] << ", expected " << expected[i];
      }
      EXPECT_EQ(mismatches, 0u) << what << ": " << mismatches << " of " << expected.size()
                                << " elements more than " << ulps << " fp16 ulp from the reference";
   }

   // Runs a dense fixture with int8 code I/O against the exact reference.
   template <typename TModel>
   void RunQuantizedLinearInt8(const char *weightFile, const QuantizedLinearTest &test, const char *what)
   {
      const auto input = MakeQuantizedLinearTestInput(test);
      auto input_d = ToDevice(input);
      TModel model(weightFile);
      ExpectExact(Infer<std::int8_t>(model, test.m * test.n, input_d), MakeQuantizedLinearTestExpected(test, input),
                  what);
   }

   // Runs a dense fixture behind a float graph boundary (QONNX float I/O): feeds
   // codes * inputScale and expects codes * outputScale.
   template <typename TModel>
   void RunQuantizedLinearFloat(const char *weightFile, const QuantizedLinearTest &test, float inputScale,
                                float outputScale, const char *what)
   {
      const auto codes = MakeQuantizedLinearTestInput(test);
      std::vector<float> input(codes.size());
      for (Idx i = 0; i < codes.size(); ++i)
         input[i] = static_cast<float>(codes[i]) * inputScale;
      const auto expectedCodes = MakeQuantizedLinearTestExpected(test, codes);
      std::vector<float> expected(expectedCodes.size());
      for (Idx i = 0; i < expected.size(); ++i)
         expected[i] = static_cast<float>(expectedCodes[i]) * outputScale;

      auto input_d = ToDevice(input);
      TModel model(weightFile);
      ExpectExact(Infer<float>(model, expected.size(), input_d), expected, what);
   }
};

#endif // SOFIE_TEST_QUANTIZATION_FIXTURE

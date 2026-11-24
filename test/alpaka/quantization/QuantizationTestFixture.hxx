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

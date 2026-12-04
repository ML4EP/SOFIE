#include "TestAlpakaCommon.h"

#include "ConvRelu2DBias_GPU_ALPAKA.hxx"
#include "ConvRelu2DNoBias_GPU_ALPAKA.hxx"
#include "ConvRelu2DGrouped_GPU_ALPAKA.hxx"
#include "ConvRelu1DDepthwise_GPU_ALPAKA.hxx"
#include "ConvReluDynamic2D_GPU_ALPAKA.hxx"
#include "ConvReluMultiConsumer_GPU_ALPAKA.hxx"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {

std::vector<float> MakePattern(std::size_t n, float scale, float offset)
{
   std::vector<float> v(n);
   for (std::size_t i = 0; i < n; ++i) {
      int signedVal = static_cast<int>(i % 7) - 3;
      v[i] = static_cast<float>(signedVal) * scale + offset;
   }
   return v;
}

std::vector<float> RefConv2D(const std::vector<float> &X, const std::vector<float> &W,
                             const std::vector<float> &B, std::size_t N, std::size_t Cin,
                             std::size_t H, std::size_t Wi, std::size_t Cout, std::size_t group,
                             bool applyRelu)
{
   const std::size_t cinPerGroup = Cin / group;
   const std::size_t coutPerGroup = Cout / group;
   std::vector<float> Y(N * Cout * H * Wi, 0.0f);
   for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t g = 0; g < group; ++g) {
         for (std::size_t ocL = 0; ocL < coutPerGroup; ++ocL) {
            const std::size_t oc = g * coutPerGroup + ocL;
            for (std::size_t oh = 0; oh < H; ++oh) {
               for (std::size_t ow = 0; ow < Wi; ++ow) {
                  float acc = B.empty() ? 0.0f : B[oc];
                  for (std::size_t icL = 0; icL < cinPerGroup; ++icL) {
                     const std::size_t ic = g * cinPerGroup + icL;
                     for (int kh = 0; kh < 3; ++kh) {
                        for (int kw = 0; kw < 3; ++kw) {
                           int ih = static_cast<int>(oh) + kh - 1;
                           int iw = static_cast<int>(ow) + kw - 1;
                           if (ih >= 0 && ih < static_cast<int>(H) && iw >= 0 && iw < static_cast<int>(Wi)) {
                              float xv = X[((n * Cin + ic) * H + ih) * Wi + iw];
                              float wv = W[((oc * cinPerGroup + icL) * 3 + kh) * 3 + kw];
                              acc += xv * wv;
                           }
                        }
                     }
                  }
                  if (applyRelu && acc < 0.0f) acc = 0.0f;
                  Y[((n * Cout + oc) * H + oh) * Wi + ow] = acc;
               }
            }
         }
      }
   }
   return Y;
}

std::vector<float> RefDepthwiseConv1D(const std::vector<float> &X, const std::vector<float> &W,
                                      const std::vector<float> &B, std::size_t N, std::size_t C,
                                      std::size_t L, bool applyRelu)
{
   std::vector<float> Y(N * C * L, 0.0f);
   for (std::size_t n = 0; n < N; ++n) {
      for (std::size_t c = 0; c < C; ++c) {
         for (std::size_t ow = 0; ow < L; ++ow) {
            float acc = B.empty() ? 0.0f : B[c];
            for (int kw = 0; kw < 3; ++kw) {
               int iw = static_cast<int>(ow) + kw - 1;
               if (iw >= 0 && iw < static_cast<int>(L)) {
                  acc += X[(n * C + c) * L + iw] * W[c * 3 + kw];
               }
            }
            if (applyRelu && acc < 0.0f) acc = 0.0f;
            Y[(n * C + c) * L + ow] = acc;
         }
      }
   }
   return Y;
}

} // namespace

TEST_F(SofieAlpakaTest, ConvRelu2DFusedWithBias)
{
   auto input = MakePattern(2 * 3 * 5 * 5, 0.4f, 0.05f);
   auto W = MakePattern(4 * 3 * 3 * 3, 0.25f, -0.1f);
   std::vector<float> B = {-0.5f, 0.2f, -1.0f, 0.4f};
   auto expected = RefConv2D(input, W, B, 2, 3, 5, 5, 4, 1, true);

   auto input_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{input.size()}));
   std::copy(input.begin(), input.end(), alpaka::getPtrNative(input_h));
   auto input_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{input.size()}));
   alpaka::memcpy(queue, input_d, input_h);
   alpaka::wait(queue);

   auto result_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{expected.size()}));
   {
      SOFIE_ConvRelu2DBias::Session<TestTag> session("ConvRelu2DBias_GPU_ALPAKA.dat");
      auto result = session.infer(input_d);
      alpaka::wait(queue);
      alpaka::memcpy(queue, result_h, result);
      alpaka::wait(queue);
   }

   float *res = alpaka::getPtrNative(result_h);
   for (std::size_t i = 0; i < expected.size(); ++i)
      EXPECT_LE(std::abs(res[i] - expected[i]), DEFAULT_TOLERANCE) << "i=" << i;
}

TEST_F(SofieAlpakaTest, ConvRelu2DFusedNoBias)
{
   auto input = MakePattern(2 * 3 * 5 * 5, 0.4f, 0.05f);
   auto W = MakePattern(4 * 3 * 3 * 3, 0.25f, -0.1f);
   auto expected = RefConv2D(input, W, {}, 2, 3, 5, 5, 4, 1, true);

   auto input_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{input.size()}));
   std::copy(input.begin(), input.end(), alpaka::getPtrNative(input_h));
   auto input_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{input.size()}));
   alpaka::memcpy(queue, input_d, input_h);
   alpaka::wait(queue);

   auto result_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{expected.size()}));
   {
      SOFIE_ConvRelu2DNoBias::Session<TestTag> session("ConvRelu2DNoBias_GPU_ALPAKA.dat");
      auto result = session.infer(input_d);
      alpaka::wait(queue);
      alpaka::memcpy(queue, result_h, result);
      alpaka::wait(queue);
   }

   float *res = alpaka::getPtrNative(result_h);
   for (std::size_t i = 0; i < expected.size(); ++i)
      EXPECT_LE(std::abs(res[i] - expected[i]), DEFAULT_TOLERANCE) << "i=" << i;
}

TEST_F(SofieAlpakaTest, ConvRelu2DFusedGrouped)
{
   auto input = MakePattern(2 * 4 * 4 * 4, 0.35f, 0.0f);
   auto W = MakePattern(4 * 2 * 3 * 3, 0.2f, -0.05f);
   std::vector<float> B = {-0.3f, 0.5f, -0.7f, 0.1f};
   auto expected = RefConv2D(input, W, B, 2, 4, 4, 4, 4, 2, true);

   auto input_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{input.size()}));
   std::copy(input.begin(), input.end(), alpaka::getPtrNative(input_h));
   auto input_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{input.size()}));
   alpaka::memcpy(queue, input_d, input_h);
   alpaka::wait(queue);

   auto result_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{expected.size()}));
   {
      SOFIE_ConvRelu2DGrouped::Session<TestTag> session("ConvRelu2DGrouped_GPU_ALPAKA.dat");
      auto result = session.infer(input_d);
      alpaka::wait(queue);
      alpaka::memcpy(queue, result_h, result);
      alpaka::wait(queue);
   }

   float *res = alpaka::getPtrNative(result_h);
   for (std::size_t i = 0; i < expected.size(); ++i)
      EXPECT_LE(std::abs(res[i] - expected[i]), DEFAULT_TOLERANCE) << "i=" << i;
}

TEST_F(SofieAlpakaTest, ConvRelu1DDepthwiseFused)
{
   auto input = MakePattern(2 * 4 * 8, 0.5f, -0.05f);
   auto W = MakePattern(4 * 1 * 3, 0.3f, -0.1f);
   std::vector<float> B = {-0.2f, 0.4f, -0.6f, 0.1f};
   auto expected = RefDepthwiseConv1D(input, W, B, 2, 4, 8, true);

   auto input_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{input.size()}));
   std::copy(input.begin(), input.end(), alpaka::getPtrNative(input_h));
   auto input_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{input.size()}));
   alpaka::memcpy(queue, input_d, input_h);
   alpaka::wait(queue);

   auto result_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{expected.size()}));
   {
      SOFIE_ConvRelu1DDepthwise::Session<TestTag> session("ConvRelu1DDepthwise_GPU_ALPAKA.dat");
      auto result = session.infer(input_d);
      alpaka::wait(queue);
      alpaka::memcpy(queue, result_h, result);
      alpaka::wait(queue);
   }

   float *res = alpaka::getPtrNative(result_h);
   for (std::size_t i = 0; i < expected.size(); ++i)
      EXPECT_LE(std::abs(res[i] - expected[i]), DEFAULT_TOLERANCE) << "i=" << i;
}

TEST_F(SofieAlpakaTest, ConvReluDynamic2DFused)
{
   auto W = MakePattern(4 * 3 * 3 * 3, 0.25f, -0.1f);
   std::vector<float> B = {-0.5f, 0.2f, -1.0f, 0.4f};

   SOFIE_ConvReluDynamic2D::Session<TestTag> session("ConvReluDynamic2D_GPU_ALPAKA.dat", 3);
   for (std::size_t N : {std::size_t{1}, std::size_t{3}}) {
      auto input = MakePattern(N * 3 * 5 * 5, 0.4f, 0.05f);
      auto expected = RefConv2D(input, W, B, N, 3, 5, 5, 4, 1, true);

      auto input_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{input.size()}));
      std::copy(input.begin(), input.end(), alpaka::getPtrNative(input_h));
      auto input_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{input.size()}));
      alpaka::memcpy(queue, input_d, input_h);
      alpaka::wait(queue);

      auto result_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{expected.size()}));
      auto result = session.infer(N, input_d);
      alpaka::wait(queue);
      alpaka::memcpy(queue, result_h, result);
      alpaka::wait(queue);

      float *res = alpaka::getPtrNative(result_h);
      for (std::size_t i = 0; i < expected.size(); ++i)
         EXPECT_LE(std::abs(res[i] - expected[i]), DEFAULT_TOLERANCE) << "N=" << N << " i=" << i;
   }
}

TEST_F(SofieAlpakaTest, ConvReluMultiConsumerNotFused)
{
   auto input = MakePattern(1 * 2 * 4 * 4, 0.5f, 0.0f);
   auto W = MakePattern(2 * 2 * 3 * 3, 0.25f, -0.1f);
   std::vector<float> B = {-0.4f, 0.3f};
   auto convOut = RefConv2D(input, W, B, 1, 2, 4, 4, 2, 1, false);
   std::vector<float> expected(convOut.size());
   for (std::size_t i = 0; i < convOut.size(); ++i)
      expected[i] = convOut[i] + std::max(0.0f, convOut[i]);

   auto input_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{input.size()}));
   std::copy(input.begin(), input.end(), alpaka::getPtrNative(input_h));
   auto input_d = alpaka::allocBuf<float, Idx>(device, Ext1D::all(Idx{input.size()}));
   alpaka::memcpy(queue, input_d, input_h);
   alpaka::wait(queue);

   auto result_h = alpaka::allocBuf<float, Idx>(host, Ext1D::all(Idx{expected.size()}));
   {
      SOFIE_ConvReluMultiConsumer::Session<TestTag> session("ConvReluMultiConsumer_GPU_ALPAKA.dat");
      auto result = session.infer(input_d);
      alpaka::wait(queue);
      alpaka::memcpy(queue, result_h, result);
      alpaka::wait(queue);
   }

   float *res = alpaka::getPtrNative(result_h);
   for (std::size_t i = 0; i < expected.size(); ++i)
      EXPECT_LE(std::abs(res[i] - expected[i]), DEFAULT_TOLERANCE) << "i=" << i;
}

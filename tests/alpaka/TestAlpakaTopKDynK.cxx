#include "TestAlpakaCommon.h"

#include "TopKDynK_Axis0_Largest_GPU_ALPAKA.hxx"
#include "TopKDynK_Axis1_Smallest_GPU_ALPAKA.hxx"
#include "TopKDynK_LargeAxis_GPU_ALPAKA.hxx"
#include "TopKDynK_StaticAxis_GPU_ALPAKA.hxx"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace {

void RefTopK2D(const std::vector<float> &X, std::size_t rows, std::size_t cols, int axis,
               std::size_t k, bool largest, std::vector<float> &expVal, std::vector<int64_t> &expInd)
{
   auto cmp = [largest](const std::pair<float, int64_t> &a, const std::pair<float, int64_t> &b) {
      if (a.first != b.first)
         return largest ? (a.first > b.first) : (a.first < b.first);
      return a.second < b.second;
   };

   if (axis == 0) {
      const std::size_t effK = std::min(k, rows);
      expVal.assign(effK * cols, 0.0f);
      expInd.assign(effK * cols, 0);
      for (std::size_t c = 0; c < cols; ++c) {
         std::vector<std::pair<float, int64_t>> col(rows);
         for (std::size_t r = 0; r < rows; ++r)
            col[r] = {X[r * cols + c], static_cast<int64_t>(r)};
         std::sort(col.begin(), col.end(), cmp);
         for (std::size_t s = 0; s < effK; ++s) {
            expVal[s * cols + c] = col[s].first;
            expInd[s * cols + c] = col[s].second;
         }
      }
   } else {
      const std::size_t effK = std::min(k, cols);
      expVal.assign(rows * effK, 0.0f);
      expInd.assign(rows * effK, 0);
      for (std::size_t r = 0; r < rows; ++r) {
         std::vector<std::pair<float, int64_t>> row(cols);
         for (std::size_t c = 0; c < cols; ++c)
            row[c] = {X[r * cols + c], static_cast<int64_t>(c)};
         std::sort(row.begin(), row.end(), cmp);
         for (std::size_t s = 0; s < effK; ++s) {
            expVal[r * effK + s] = row[s].first;
            expInd[r * effK + s] = row[s].second;
         }
      }
   }
}

} // namespace

TEST_F(SofieAlpakaTest, TopKDynK_Axis0_ExactMatchCPUAndClamp)
{
   // Same input & expected output as CPU ONNX test TopKWithDynShapeK (N=5 -> K=4)
   const std::vector<float> input5 = {5, 1, 9, 2, 8, 3, 7, 4, 6, 0, 5, 5, 3, 3, 3};
   const std::vector<float> expVal5 = {7, 8, 9, 5, 5, 6, 3, 4, 5, 2, 3, 3};
   const std::vector<int64_t> expInd5 = {2, 1, 0, 0, 3, 2, 4, 2, 3, 1, 4, 1};

   SOFIE_TopKDynK_Axis0_Largest::Session<TestTag> session("", 5);

   // Call 1: N = 5 -> K = min(5, 4) = 4
   {
      auto in_d = makeDeviceBuf(host, device, queue, input5.data(), input5.size());
      auto [vals_d, inds_d] = session.infer(5, in_d);
      auto vals = toHost(host, queue, vals_d, expVal5.size());
      auto inds = toHost(host, queue, inds_d, expInd5.size());
      for (std::size_t i = 0; i < expVal5.size(); ++i) {
         EXPECT_LE(std::abs(vals[i] - expVal5[i]), DEFAULT_TOLERANCE) << "N=5 i=" << i;
         EXPECT_EQ(inds[i], expInd5[i]) << "N=5 i=" << i;
      }
   }

   // Call 2: N = 2 -> K = min(2, 4) = 2 (clamped to N, with ties)
   {
      const std::vector<float> input2 = {5.f, 5.f, -2.f, 5.f, 5.f, -2.f};
      std::vector<float> expVal2;
      std::vector<int64_t> expInd2;
      RefTopK2D(input2, 2, 3, 0, 4, true, expVal2, expInd2);

      auto in_d = makeDeviceBuf(host, device, queue, input2.data(), input2.size());
      auto [vals_d, inds_d] = session.infer(2, in_d);
      auto vals = toHost(host, queue, vals_d, expVal2.size());
      auto inds = toHost(host, queue, inds_d, expInd2.size());
      for (std::size_t i = 0; i < expVal2.size(); ++i) {
         EXPECT_LE(std::abs(vals[i] - expVal2[i]), DEFAULT_TOLERANCE) << "N=2 i=" << i;
         EXPECT_EQ(inds[i], expInd2[i]) << "N=2 i=" << i;
      }
   }
}

TEST_F(SofieAlpakaTest, TopKDynK_Axis1_SmallestWithTiesAndExtremes)
{
   const float hi = std::numeric_limits<float>::max();
   const float lo = std::numeric_limits<float>::lowest();
   const std::vector<float> input = {
      5.f,  5.f, 5.f,  5.f, 5.f,       // all equal -> indices must be 0, 1, 2
      hi,   lo,  0.f, -0.f, hi,        // extreme values + signed zero tie
      2.f, -1.f, 2.f, -1.f, 0.f        // repeated minima -> indices 1, 3, 4
   };

   std::vector<float> expVal;
   std::vector<int64_t> expInd;
   RefTopK2D(input, 3, 5, 1, 3, false, expVal, expInd);

   SOFIE_TopKDynK_Axis1_Smallest::Session<TestTag> session("", 5);
   auto in_d = makeDeviceBuf(host, device, queue, input.data(), input.size());
   auto [vals_d, inds_d] = session.infer(5, in_d);
   auto vals = toHost(host, queue, vals_d, expVal.size());
   auto inds = toHost(host, queue, inds_d, expInd.size());

   for (std::size_t i = 0; i < expVal.size(); ++i) {
      EXPECT_EQ(vals[i], expVal[i]) << "i=" << i;
      EXPECT_EQ(inds[i], expInd[i]) << "i=" << i;
   }
}

TEST_F(SofieAlpakaTest, TopKDynK_LargeAxis_MultiWarp)
{
   constexpr std::size_t R = 2, D = 2000;
   std::vector<float> input(R * D);
   for (std::size_t r = 0; r < R; ++r) {
      for (std::size_t c = 0; c < D; ++c) {
         // Deliberately inject periodic ties across warps
         input[r * D + c] = std::round(std::sin(c * 0.031f + r * 1.7f) * 20.0f) * 0.05f;
      }
   }

   std::vector<float> expVal;
   std::vector<int64_t> expInd;
   RefTopK2D(input, R, D, 1, 12, true, expVal, expInd);

   SOFIE_TopKDynK_LargeAxis::Session<TestTag> session("", D);
   auto in_d = makeDeviceBuf(host, device, queue, input.data(), input.size());
   auto [vals_d, inds_d] = session.infer(D, in_d);
   auto vals = toHost(host, queue, vals_d, expVal.size());
   auto inds = toHost(host, queue, inds_d, expInd.size());

   for (std::size_t i = 0; i < expVal.size(); ++i) {
      EXPECT_LE(std::abs(vals[i] - expVal[i]), DEFAULT_TOLERANCE) << "i=" << i;
      EXPECT_EQ(inds[i], expInd[i]) << "i=" << i;
   }
}

TEST_F(SofieAlpakaTest, TopKDynK_StaticAxis_VaryingRuntimeK)
{
   SOFIE_TopKDynK_StaticAxis::Session<TestTag> session("", 10);

   // Test N = 2 (K=1), N = 6 (K=5), N = 9 (K=8), N = 10 (K=min(9,8)=8)
   for (std::size_t N : {std::size_t{2}, std::size_t{6}, std::size_t{9}, std::size_t{10}}) {
      std::vector<float> input(N * 8);
      for (std::size_t r = 0; r < N; ++r)
         for (std::size_t c = 0; c < 8; ++c)
            input[r * 8 + c] = static_cast<float>((static_cast<int>((r * 3 + c * 5) % 7)) - 3);

      const std::size_t reqK = N - 1;
      std::vector<float> expVal;
      std::vector<int64_t> expInd;
      RefTopK2D(input, N, 8, 1, reqK, true, expVal, expInd);

      auto in_d = makeDeviceBuf(host, device, queue, input.data(), input.size());
      auto [vals_d, inds_d] = session.infer(N, in_d);
      auto vals = toHost(host, queue, vals_d, expVal.size());
      auto inds = toHost(host, queue, inds_d, expInd.size());
      for (std::size_t i = 0; i < expVal.size(); ++i) {
         EXPECT_LE(std::abs(vals[i] - expVal[i]), DEFAULT_TOLERANCE) << "N=" << N << " i=" << i;
         EXPECT_EQ(inds[i], expInd[i]) << "N=" << N << " i=" << i;
      }
   }

   // N = 1 -> K = 0: must not launch an invalid zero-sized kernel
   {
      const std::vector<float> input1(8, 1.0f);
      auto in_d = makeDeviceBuf(host, device, queue, input1.data(), input1.size());
      EXPECT_NO_THROW(static_cast<void>(session.infer(1, in_d)));
   }
}

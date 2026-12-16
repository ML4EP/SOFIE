// Host checks of the quantization codec's fp16 functions (RQuantization_Codec.hxx), which generated
// kernels copy verbatim. The reference is GCC's _Float16, whose conversions round to nearest even.

#include "SOFIE/quantization/spec/RQuantization_Codec.hxx"
#include "SOFIE/quantization/spec/RQuantization_CodeFormat.hxx"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"

namespace {

using SOFIE::QuantCodec::DecodeFp16;
using SOFIE::QuantCodec::EncodeFp16;
using SOFIE::QuantCodec::EncodeFp16Scaled;

std::uint16_t Bits(_Float16 h)
{
   return std::bit_cast<std::uint16_t>(h);
}

_Float16 Half(std::uint16_t bits)
{
   return std::bit_cast<_Float16>(bits);
}

// Expected encoding: _Float16's own, except that an exact -0.0 input encodes as +0 (the codec
// cannot see the sign of zero; negative values that round to zero keep their sign) and every NaN
// is the canonical quiet NaN.
std::uint16_t Expected(double value)
{
   if (value == 0.0)
      return 0x0000u;
   const _Float16 h = static_cast<_Float16>(value);
   if (std::isnan(static_cast<double>(h)))
      return 0x7E00u;
   return Bits(h);
}

} // namespace

TEST(QuantizationCodecFp16, DecodesEveryBitPattern)
{
   for (std::uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
      const double expected = static_cast<double>(Half(static_cast<std::uint16_t>(bits)));
      const double actual = DecodeFp16(static_cast<std::uint16_t>(bits));
      if (std::isnan(expected))
         ASSERT_TRUE(std::isnan(actual)) << "bits=0x" << std::hex << bits;
      else
         ASSERT_EQ(actual, expected) << "bits=0x" << std::hex << bits;
   }
}

// Every finite fp16 value, every midpoint between neighbours (the ties), and the doubles just
// either side of each midpoint.
TEST(QuantizationCodecFp16, EncodesValuesMidpointsAndNeighbours)
{
   for (std::uint32_t bits = 0; bits < 0x7C00u; ++bits) {
      for (double sign : {1.0, -1.0}) {
         const double value = sign * DecodeFp16(static_cast<std::uint16_t>(bits));
         ASSERT_EQ(EncodeFp16(value), Expected(value)) << "value=" << value;
         const double next = sign * DecodeFp16(static_cast<std::uint16_t>(bits + 1));   // 0x7C00 is +inf
         const double midpoint = std::isinf(next) ? sign * 65520.0 : (value + next) / 2.0;
         for (double probe : {midpoint, std::nextafter(midpoint, 0.0), std::nextafter(midpoint, midpoint * 2.0)})
            ASSERT_EQ(EncodeFp16(probe), Expected(probe)) << "probe=" << probe;
      }
   }
}

TEST(QuantizationCodecFp16, EncodesSpecialValues)
{
   EXPECT_EQ(EncodeFp16(65504.0), 0x7BFFu);
   EXPECT_EQ(EncodeFp16(65519.99), 0x7BFFu);
   EXPECT_EQ(EncodeFp16(65520.0), 0x7C00u);   // the overflow threshold rounds to infinity
   EXPECT_EQ(EncodeFp16(-1e9), 0xFC00u);
   EXPECT_EQ(EncodeFp16(std::numeric_limits<double>::infinity()), 0x7C00u);
   EXPECT_EQ(EncodeFp16(std::numeric_limits<double>::quiet_NaN()), 0x7E00u);
   EXPECT_EQ(EncodeFp16(0x1p-24), 0x0001u);    // smallest subnormal
   EXPECT_EQ(EncodeFp16(0x1p-25), 0x0000u);    // tie between 0 and 2^-24 rounds to even (0)
   EXPECT_EQ(EncodeFp16(3 * 0x1p-25), 0x0002u);  // tie between 1 and 2 subnormal steps rounds to 2
   EXPECT_EQ(EncodeFp16(-0.0), 0x0000u);
}

// The scaled encode rounds to float before fp16, as an fp32-accumulating kernel would.
TEST(QuantizationCodecFp16, ScaledEncodeRoundsThroughFloat)
{
   // 1 + 2^-11 + 2^-40 rounds to float as 1 + 2^-11 (an fp16 tie, to even: 1.0); a direct
   // double -> fp16 conversion would round up instead.
   const double value = 1.0 + 0x1p-11 + 0x1p-40;
   EXPECT_EQ(EncodeFp16Scaled(value, 1.0), 0x3C00u);
   EXPECT_EQ(EncodeFp16(value), 0x3C01u);
   for (int i = -2000; i <= 2000; ++i) {
      const double v = i * 0.0137 + i * i * 1e-7;
      ASSERT_EQ(EncodeFp16Scaled(v, 0.25), Expected(static_cast<double>(static_cast<float>(v / 0.25)))) << v;
   }
}

TEST(QuantizationCodecFp16, PacksAndUnpacksBitPatterns)
{
   const std::vector<double> codes{0.0, 1.0, 0x3C00, 0x7BFF, 0x7C00, 0x8001, 0xFFFF};
   const auto packed = SOFIE::PackCodes(SOFIE::ETensorType::FLOAT16, codes);
   EXPECT_EQ(SOFIE::UnpackCodes(SOFIE::ETensorType::FLOAT16, packed.get(), codes.size()), codes);
}

// Generated code gets exactly the codec functions it calls, with their callees.
TEST(QuantizationCodecFp16, SupportCodeCopiesTheCalledFunctions)
{
   const auto support = SOFIE::QuantCodecSupportCode("y = SOFIE::QuantCodec::EncodeFp16Scaled(v, 1.0);");
   EXPECT_NE(support.find("EncodeFp16Scaled("), std::string::npos);
   EXPECT_NE(support.find("std::uint16_t EncodeFp16(double"), std::string::npos);
   EXPECT_NE(support.find("RoundHalfEven("), std::string::npos);
   EXPECT_EQ(support.find("DecodeFp16("), std::string::npos);
   EXPECT_EQ(support.find("EncodeE4M3"), std::string::npos);
}

TEST(QuantizationCodecBf16, DecodesEveryBitPattern)
{
   static_assert(SOFIE::QuantCodec::DecodeBf16(0x0000u) == 0.0f);
   static_assert(SOFIE::QuantCodec::DecodeBf16(0x0001u) == 0x1p-133f);
   static_assert(SOFIE::QuantCodec::DecodeBf16(0x0080u) == 0x1p-126f);
   static_assert(SOFIE::QuantCodec::DecodeBf16(0x3F80u) == 1.0f);
   static_assert(SOFIE::QuantCodec::DecodeBf16(0xBF80u) == -1.0f);
   static_assert(SOFIE::QuantCodec::DecodeBf16(0x7F7Fu) == 0x1.fep127f);
   for (std::uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
      const float expected = std::bit_cast<float>(bits << 16);
      const float actual = SOFIE::QuantCodec::DecodeBf16(static_cast<std::uint16_t>(bits));
      if (std::isnan(expected))
         ASSERT_TRUE(std::isnan(actual));
      else
         ASSERT_EQ(std::bit_cast<std::uint32_t>(actual), bits << 16);
   }
}

TEST(QuantizationCodecBf16, EncodesValuesMidpointsAndNeighbours)
{
   static_assert(SOFIE::QuantCodec::EncodeBf16(0.0) == 0x0000u);
   static_assert(SOFIE::QuantCodec::EncodeBf16(-0.0) == 0x0000u);
   static_assert(SOFIE::QuantCodec::EncodeBf16(0x1p-133) == 0x0001u);
   static_assert(SOFIE::QuantCodec::EncodeBf16(0x1p-126) == 0x0080u);
   static_assert(SOFIE::QuantCodec::EncodeBf16(1.5) == 0x3FC0u);
   static_assert(SOFIE::QuantCodec::EncodeBf16(0x1.fep127) == 0x7F7Fu);
   static_assert(SOFIE::QuantCodec::EncodeBf16(0x1.ffp127) == 0x7F80u);
   static_assert(SOFIE::QuantCodec::EncodeBf16Scaled(2.0, 0.5) == 0x4080u);
   for (std::uint32_t bits = 0; bits < 0x7F80u; ++bits) {
      const double value = std::bit_cast<float>(bits << 16);
      const double next = bits == 0x7F7Fu ? 0x1p128 : std::bit_cast<float>((bits + 1) << 16);
      const double midpoint = (value + next) * 0.5;
      for (double sign : {1.0, -1.0}) {
         const auto signBits = sign < 0 ? 0x8000u : 0u;
         // Portable codec cannot see the sign of an exact -0.0 (same as EncodeFp16).
         const auto valueExpected = (bits == 0u) ? 0u : (signBits | bits);
         ASSERT_EQ(SOFIE::QuantCodec::EncodeBf16(sign * value), valueExpected);
         ASSERT_EQ(SOFIE::QuantCodec::EncodeBf16(sign * midpoint), signBits | (bits + (bits & 1u)));
         ASSERT_EQ(SOFIE::QuantCodec::EncodeBf16(sign * std::nextafter(midpoint, 0.0)), signBits | bits);
         ASSERT_EQ(SOFIE::QuantCodec::EncodeBf16(sign * std::nextafter(midpoint, INFINITY)), signBits | (bits + 1));
      }
   }
}

TEST(QuantizationCodecBf16, SpecialValuesAndScaledContract)
{
   using SOFIE::QuantCodec::EncodeBf16;
   using SOFIE::QuantCodec::EncodeBf16Scaled;
   EXPECT_EQ(EncodeBf16(-0.0), 0x0000u);
   EXPECT_EQ(EncodeBf16(-0x1p-134), 0x8000u);   // negative underflow to zero keeps sign
   EXPECT_EQ(EncodeBf16(0x1p-133), 1u);
   EXPECT_EQ(EncodeBf16(0x1p-134), 0u);
   EXPECT_EQ(EncodeBf16(0x1p-126), 0x80u);
   EXPECT_EQ(EncodeBf16(0x1.ffp127), 0x7F80u);
   EXPECT_EQ(EncodeBf16(-INFINITY), 0xFF80u);
   EXPECT_EQ(EncodeBf16(NAN), 0x7FC0u);
   const double value = std::nextafter(1.0 + 0x1p-8, INFINITY);
   EXPECT_EQ(EncodeBf16(value), 0x3F81u);
   EXPECT_EQ(EncodeBf16Scaled(value, 1.0), 0x3F80u);
   EXPECT_EQ(EncodeBf16Scaled(-0.0, 1.0), 0x0000u);
   EXPECT_EQ(EncodeBf16Scaled(2.0, 0.5), 0x4080u);
}

TEST(QuantizationCodecBf16, PacksCodesAndEmitsCodec)
{
   const std::vector<double> codes{0, 1, 0x3F80, 0x7F7F, 0x7F80, 0x8000, 0xFFFF};
   const auto packed = SOFIE::PackCodes(SOFIE::ETensorType::BFLOAT16, codes);
   EXPECT_EQ(SOFIE::UnpackCodes(SOFIE::ETensorType::BFLOAT16, packed.get(), codes.size()), codes);
   const auto spec = SOFIE::MakeBFloat16QuantSpec(1.0);
   EXPECT_EQ(spec.CodeType(), SOFIE::ETensorType::BFLOAT16);
   EXPECT_TRUE(SOFIE::HasKernelCodes(spec));
   const auto support = SOFIE::QuantCodecSupportCode("SOFIE::QuantCodec::EncodeBf16Scaled(v, 1.0)");
   EXPECT_NE(support.find("EncodeBf16(double"), std::string::npos);
   EXPECT_NE(support.find("RoundHalfEven("), std::string::npos);
   EXPECT_EQ(support.find("EncodeFp16("), std::string::npos);
   const auto decodeSupport = SOFIE::QuantCodecSupportCode("SOFIE::QuantCodec::DecodeBf16(c)");
   EXPECT_NE(decodeSupport.find("DecodeBf16(std::uint16_t"), std::string::npos);
   EXPECT_EQ(decodeSupport.find("DecodeFp16("), std::string::npos);
   EXPECT_EQ(decodeSupport.find("EncodeBf16("), std::string::npos);
}

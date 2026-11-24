#ifndef SOFIE_RQUANTIZATION_CODEC
#define SOFIE_RQUANTIZATION_CODEC

// Provides portable encode/decode of quantization codes as constexpr arithmetic with no vendor
// intrinsics. The same functions run on the host (constant folding at code-generation time) and in
// Alpaka kernels on every backend, through --expt-relaxed-constexpr on CUDA and natively on HIP and CPU.
//
// This file is also the source of the codec in generated code: the build embeds its text in the
// quantization library, and generation copies the guarded blocks the model calls (and the blocks
// those call) into the generated header, so generated code does not include SOFIE headers. Every
// function therefore sits in its own SOFIE_QUANT_CODEC_<Name> guard, which also lets several
// generated headers and this file share a translation unit.

#include <cmath>
#include <cstdint>

// Marks a codec function callable from host code and from GPU device code.
#ifndef SOFIE_QUANT_CODEC_FN
#if defined(__CUDACC__) || defined(__HIPCC__)
#define SOFIE_QUANT_CODEC_FN __host__ __device__ constexpr
#else
#define SOFIE_QUANT_CODEC_FN constexpr
#endif
#endif // SOFIE_QUANT_CODEC_FN

namespace SOFIE {
namespace QuantCodec {

#ifndef SOFIE_QUANT_CODEC_RoundHalfEven
#define SOFIE_QUANT_CODEC_RoundHalfEven
// Rounds half to even (the ONNX QuantizeLinear rounding) without <cmath>, which is not constexpr.
SOFIE_QUANT_CODEC_FN double RoundHalfEven(double value)
{
   const bool negative = value < 0.0;
   const double magnitude = negative ? -value : value;
   // Every double at or beyond 2^52 is an integer.
   if (!(magnitude < 4503599627370496.0))
      return value;
   const double floorMagnitude = static_cast<double>(static_cast<std::int64_t>(magnitude));
   const double fraction = magnitude - floorMagnitude;
   double rounded = floorMagnitude;
   if (fraction > 0.5 || (fraction == 0.5 && static_cast<std::int64_t>(floorMagnitude) % 2 != 0))
      rounded += 1.0;
   return negative ? -rounded : rounded;
}
#endif // SOFIE_QUANT_CODEC_RoundHalfEven

#ifndef SOFIE_QUANT_CODEC_Floor
#define SOFIE_QUANT_CODEC_Floor
SOFIE_QUANT_CODEC_FN double Floor(double value)
{
   const double truncated = static_cast<double>(static_cast<std::int64_t>(value));
   return truncated > value ? truncated - 1.0 : truncated;
}
#endif // SOFIE_QUANT_CODEC_Floor

#ifndef SOFIE_QUANT_CODEC_Truncate
#define SOFIE_QUANT_CODEC_Truncate
SOFIE_QUANT_CODEC_FN double Truncate(double value)
{
   return static_cast<double>(static_cast<std::int64_t>(value));
}
#endif // SOFIE_QUANT_CODEC_Truncate

#ifndef SOFIE_QUANT_CODEC_Round
#define SOFIE_QUANT_CODEC_Round
// Rounds with mode 0 = nearest-even, 1 = floor, 2 = truncate (the order of EQuantRounding).
SOFIE_QUANT_CODEC_FN double Round(double value, int rounding)
{
   return rounding == 1 ? Floor(value) : (rounding == 2 ? Truncate(value) : RoundHalfEven(value));
}
#endif // SOFIE_QUANT_CODEC_Round

#ifndef SOFIE_QUANT_CODEC_EncodeInteger
#define SOFIE_QUANT_CODEC_EncodeInteger
// Encodes onto the integer grid value = (code - zeroPoint) * scale, saturating to [codeMin, codeMax].
SOFIE_QUANT_CODEC_FN double EncodeInteger(double value, double scale, double zeroPoint, double codeMin, double codeMax,
                               int rounding = 0)
{
   double code = Round(value / scale, rounding) + zeroPoint;
   code = code < codeMin ? codeMin : code;
   return code > codeMax ? codeMax : code;
}
#endif // SOFIE_QUANT_CODEC_EncodeInteger

#ifndef SOFIE_QUANT_CODEC_DecodeInteger
#define SOFIE_QUANT_CODEC_DecodeInteger
SOFIE_QUANT_CODEC_FN double DecodeInteger(double code, double scale, double zeroPoint)
{
   return (code - zeroPoint) * scale;
}
#endif // SOFIE_QUANT_CODEC_DecodeInteger

#ifndef SOFIE_QUANT_CODEC_DecodeE4M3
#define SOFIE_QUANT_CODEC_DecodeE4M3
// Decodes an OCP E4M3 (e4m3fn) byte exactly (every E4M3 value is a float): 1 sign, 4 exponent
// (bias 7) and 3 mantissa bits, no infinities, S.1111.111 is NaN. The largest finite magnitude is
// 448. CUDA devices from compute capability 8.9 use the hardware conversion (cvt.rn.f16x2.e4m3x2,
// exact); define SOFIE_QUANT_CODEC_PORTABLE to force the portable arithmetic everywhere.
SOFIE_QUANT_CODEC_FN float DecodeE4M3(std::uint8_t bits)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(SOFIE_QUANT_CODEC_PORTABLE)
   unsigned halves;
   const unsigned short pair = bits;   // the low byte is the first element
   asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
   const unsigned short half = static_cast<unsigned short>(halves & 0xFFFFu);
   float result;
   asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(half));
   return result;
#else
   const double sign = (bits & 0x80u) ? -1.0 : 1.0;
   const unsigned exponent = (bits >> 3) & 0x0Fu;
   const unsigned mantissa = bits & 0x07u;
   if (exponent == 0x0Fu && mantissa == 0x07u)
      return static_cast<float>(NAN);
   // Subnormal: mantissa/8 * 2^-6.
   if (exponent == 0)
      return static_cast<float>(sign * static_cast<double>(mantissa) * (1.0 / 512.0));
   double power = 1.0;
   for (int e = 7; e < static_cast<int>(exponent); ++e)
      power *= 2.0;
   for (int e = static_cast<int>(exponent); e < 7; ++e)
      power *= 0.5;
   return static_cast<float>(sign * (1.0 + static_cast<double>(mantissa) / 8.0) * power);
#endif
}
#endif // SOFIE_QUANT_CODEC_DecodeE4M3

#ifndef SOFIE_QUANT_CODEC_EncodeE4M3
#define SOFIE_QUANT_CODEC_EncodeE4M3
// Encodes to E4M3 with round-to-nearest-even, saturating to the largest finite value (the ONNX
// saturate default and the __nv_fp8_e4m3 conversion). NaN encodes to NaN.
SOFIE_QUANT_CODEC_FN std::uint8_t EncodeE4M3(double value)
{
   if (value != value)
      return 0x7Fu;
   const std::uint8_t sign = value < 0.0 ? 0x80u : 0x00u;
   const double magnitude = value < 0.0 ? -value : value;
   if (magnitude >= 448.0)
      return static_cast<std::uint8_t>(sign | 0x7Eu);
   if (magnitude < 1.0 / 64.0) {
      // Subnormal range, step 2^-9. A rounded mantissa of 8 is exactly the smallest normal.
      const auto mantissa = static_cast<unsigned>(RoundHalfEven(magnitude * 512.0));
      return static_cast<std::uint8_t>(sign | mantissa);
   }
   // Normal range: finds e with 2^e <= magnitude < 2^(e+1), e in [-6, 8].
   int exponent = 0;
   double power = 1.0;
   while (magnitude >= 2.0 * power) {
      power *= 2.0;
      ++exponent;
   }
   while (magnitude < power) {
      power *= 0.5;
      --exponent;
   }
   auto mantissa = static_cast<unsigned>(RoundHalfEven(magnitude / power * 8.0));   // in [8, 16]
   if (mantissa == 16u) {
      mantissa = 8u;
      ++exponent;
   }
   // 1.875 * 2^8 = 480 is the NaN pattern, so values that round there saturate.
   if (exponent > 8 || (exponent == 8 && mantissa > 14u))
      return static_cast<std::uint8_t>(sign | 0x7Eu);
   return static_cast<std::uint8_t>(sign | (static_cast<unsigned>(exponent + 7) << 3) | (mantissa - 8u));
}
#endif // SOFIE_QUANT_CODEC_EncodeE4M3

#ifndef SOFIE_QUANT_CODEC_EncodeE4M3Scaled
#define SOFIE_QUANT_CODEC_EncodeE4M3Scaled
// Encodes onto a scaled E4M3 grid: divides in double, rounds to float (the value a float tensor
// holds), then applies the saturating encode. Every float8 encode in generated code, boundary or
// fused, uses this function. CUDA devices from compute capability 8.9 use the hardware conversion
// (cvt.rn.satfinite.e4m3x2.f32: nearest even, saturating to +-448, NaN to NaN), which agrees with
// EncodeE4M3 except that it keeps the sign of -0.0.
SOFIE_QUANT_CODEC_FN std::uint8_t EncodeE4M3Scaled(double value, double scale)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(SOFIE_QUANT_CODEC_PORTABLE)
   const float rounded = static_cast<float>(value / scale);
   unsigned short pair;   // the first source operand goes to the high byte
   asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(rounded));
   return static_cast<std::uint8_t>(pair & 0xFFu);
#else
   return EncodeE4M3(static_cast<double>(static_cast<float>(value / scale)));
#endif
}
#endif // SOFIE_QUANT_CODEC_EncodeE4M3Scaled

#ifndef SOFIE_QUANT_CODEC_DecodeFp16
#define SOFIE_QUANT_CODEC_DecodeFp16
// Decodes IEEE binary16 bits exactly (every fp16 value is a float): subnormals are
// mantissa * 2^-24, exponent 31 is inf / NaN. CUDA device code uses the hardware conversion
// (cvt.f32.f16), which gives the same values; define SOFIE_QUANT_CODEC_PORTABLE to force the
// portable arithmetic everywhere.
SOFIE_QUANT_CODEC_FN float DecodeFp16(std::uint16_t bits)
{
#if defined(__CUDA_ARCH__) && !defined(SOFIE_QUANT_CODEC_PORTABLE)
   float result;
   asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
   return result;
#else
   const double sign = (bits & 0x8000u) ? -1.0 : 1.0;
   const unsigned exponent = (bits >> 10) & 0x1Fu;
   const unsigned mantissa = bits & 0x3FFu;
   if (exponent == 0x1Fu)
      return mantissa != 0 ? static_cast<float>(NAN) : static_cast<float>(sign) * static_cast<float>(INFINITY);
   if (exponent == 0)
      return static_cast<float>(sign * static_cast<double>(mantissa) * (1.0 / 16777216.0));
   double power = 1.0;
   for (int e = 15; e < static_cast<int>(exponent); ++e)
      power *= 2.0;
   for (int e = static_cast<int>(exponent); e < 15; ++e)
      power *= 0.5;
   return static_cast<float>(sign * (1.0 + static_cast<double>(mantissa) / 1024.0) * power);
#endif
}
#endif // SOFIE_QUANT_CODEC_DecodeFp16

#ifndef SOFIE_QUANT_CODEC_EncodeFp16
#define SOFIE_QUANT_CODEC_EncodeFp16
// Encodes to IEEE binary16 with round-to-nearest-even. Magnitudes from 65520 (halfway past the
// largest finite 65504) overflow to infinity, as the ONNX Cast to FLOAT16 does; NaN encodes to
// the canonical quiet NaN. An exact -0.0 encodes as +0; negative values that round to zero keep
// their sign.
SOFIE_QUANT_CODEC_FN std::uint16_t EncodeFp16(double value)
{
   if (value != value)
      return 0x7E00u;
   const std::uint16_t sign = value < 0.0 ? 0x8000u : 0x0000u;
   const double magnitude = value < 0.0 ? -value : value;
   if (magnitude >= 65520.0)
      return static_cast<std::uint16_t>(sign | 0x7C00u);
   if (magnitude < 1.0 / 16384.0) {
      // Subnormal range, step 2^-24. A rounded mantissa of 1024 is exactly the smallest normal.
      const auto mantissa = static_cast<unsigned>(RoundHalfEven(magnitude * 16777216.0));
      return static_cast<std::uint16_t>(sign | mantissa);
   }
   // Normal range: finds e with 2^e <= magnitude < 2^(e+1), e in [-14, 15].
   int exponent = 0;
   double power = 1.0;
   while (magnitude >= 2.0 * power) {
      power *= 2.0;
      ++exponent;
   }
   while (magnitude < power) {
      power *= 0.5;
      --exponent;
   }
   auto mantissa = static_cast<unsigned>(RoundHalfEven(magnitude / power * 1024.0));   // in [1024, 2048]
   if (mantissa == 2048u) {
      mantissa = 1024u;
      ++exponent;
   }
   return static_cast<std::uint16_t>(sign | (static_cast<unsigned>(exponent + 15) << 10) | (mantissa - 1024u));
}
#endif // SOFIE_QUANT_CODEC_EncodeFp16

#ifndef SOFIE_QUANT_CODEC_EncodeFp16Scaled
#define SOFIE_QUANT_CODEC_EncodeFp16Scaled
// Encodes onto a scaled fp16 grid: divides in double, rounds to float (the value a float tensor
// holds, as an fp32-accumulating fp16 kernel produces), then rounds to fp16. CUDA device code
// uses the hardware conversion (cvt.rn.f16.f32: nearest even, overflow to infinity), which agrees
// with EncodeFp16 except that it keeps the sign of -0.0 and NaN payloads.
SOFIE_QUANT_CODEC_FN std::uint16_t EncodeFp16Scaled(double value, double scale)
{
#if defined(__CUDA_ARCH__) && !defined(SOFIE_QUANT_CODEC_PORTABLE)
   const float rounded = static_cast<float>(value / scale);
   std::uint16_t bits;
   asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(rounded));
   return bits;
#else
   return EncodeFp16(static_cast<double>(static_cast<float>(value / scale)));
#endif
}
#endif // SOFIE_QUANT_CODEC_EncodeFp16Scaled

} // namespace QuantCodec
} // namespace SOFIE

#endif // SOFIE_RQUANTIZATION_CODEC

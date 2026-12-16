#ifndef SOFIE_RQUANTIZATION
#define SOFIE_RQUANTIZATION

// Provides the quantization types base SOFIE uses: the per-tensor grid an operator decodes at its
// load or encodes at its store (ROperator::FuseDequantizedInput / FuseOutputOnGrid), and the
// generated code for those conversions. Frontends, specs, handlers and lowering live in the
// quantization library, core/inc/SOFIE/quantization/.
//
// The emitted code calls SOFIE::QuantCodec (quantization/spec/RQuantization_Codec.hxx). The
// quantization workflow copies the functions a model calls into its generated header, so the
// generated code includes no SOFIE header for them.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace SOFIE {

enum class EQuantizationRoundingMode { UNDEFINED = 0, ROUND = 1, FLOOR = 2, TRUNCATE = 3 };

enum class EQuantizationGranularity { UNDEFINED = 0, PerTensor = 1, PerChannel = 2, PerWeight = 3 };

// Returns a round-trippable literal. The default ostream precision truncates a scale to six
// significant digits, which shifts every quantized value.
inline std::string ExactDoubleLiteral(double value)
{
   std::ostringstream out;
   out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
   return out.str();
}

// Returns `value` as a C++ float literal.
// ExactDoubleLiteral prints 1.0 as "1", and "1f" does not compile, so ".0" is added
// when the number has no decimal point or exponent.
inline std::string FloatLiteral(double value)
{
   std::string literal = ExactDoubleLiteral(value);
   if (literal.find_first_of(".e") == std::string::npos)
      literal += ".0";
   return literal + "f";
}

// Kind of grid a fused boundary encodes onto. Integer and float8 grids share
// value = (code - zeroPoint) * scale and differ only in the set of codes.
enum class EQuantizationGridKind { Undefined = 0, Integer = 1, Float8E4M3 = 2, Float8E5M2 = 3, Float16 = 4 };

struct QuantizationGrid {
   EQuantizationGridKind kind = EQuantizationGridKind::Undefined;
   double scale = 1.0;
   std::int64_t zeroPoint = 0;   // Always 0 for float8 and fp16, which have no zero point.
   EQuantizationGranularity granularity = EQuantizationGranularity::PerTensor;
   EQuantizationRoundingMode rounding = EQuantizationRoundingMode::UNDEFINED;
   // Extremes of the representable code set: -128/127 for int8, -448/448 for E4M3,
   // -65504/65504 for fp16.
   double codeMin = 0.0;
   double codeMax = 0.0;

   bool IsDefined() const { return kind != EQuantizationGridKind::Undefined; }
   bool IsFloatingPoint() const
   {
      return kind == EQuantizationGridKind::Float8E4M3 || kind == EQuantizationGridKind::Float8E5M2 ||
             kind == EQuantizationGridKind::Float16;
   }
};

// Returns true for a per-tensor float grid without a zero point (E4M3 or fp16), which operators
// can decode at their load with FloatGridDecodeExpression.
inline bool IsPerTensorLoadDecodableFloatGrid(const QuantizationGrid &grid)
{
   return (grid.kind == EQuantizationGridKind::Float8E4M3 || grid.kind == EQuantizationGridKind::Float16) &&
          grid.granularity == EQuantizationGranularity::PerTensor && grid.zeroPoint == 0 && grid.scale > 0.0;
}

// Returns true for any per-tensor grid with a codec (Integer, E4M3, or fp16).
inline bool IsPerTensorLoadDecodableGrid(const QuantizationGrid &grid)
{
   if (grid.granularity != EQuantizationGranularity::PerTensor || !(grid.scale > 0.0))
      return false;
   return grid.kind == EQuantizationGridKind::Integer || IsPerTensorLoadDecodableFloatGrid(grid);
}

// Element count above which a folded quantization constant goes to the weight file; scale
// scalars, zero points and per-channel parameters fall below it and are embedded.
inline constexpr std::size_t kQuantizedFoldedConstantEmbedMaxLength = 4096;

// Implements the output-adopting hooks: the operator takes the boundary's output tensor in place
// of its own, which dead-code elimination removes.
inline void AdoptFusedOutputName(std::string &outputName, std::vector<std::string> &outputList,
                                 const std::string &adopted, const char *who)
{
   if (outputList.empty() || outputList[0] != outputName) {
      throw std::runtime_error(std::string("TMVA::SOFIE ") + who +
                               " cannot adopt a fused output: its output tensor list does not begin with " +
                               outputName);
   }
   outputName = adopted;
   outputList[0] = adopted;
}

// Returns the integer encode a QuantEncode boundary computes: round half to even, add the zero
// point, saturate to the code range.
inline std::string IntegerEncodeExpression(const std::string &valueExpr, const QuantizationGrid &grid)
{
   return "SOFIE::QuantCodec::EncodeInteger(static_cast<double>(" + valueExpr + "), " +
          ExactDoubleLiteral(grid.scale) + ", " + std::to_string(grid.zeroPoint) + ".0, " +
          ExactDoubleLiteral(grid.codeMin) + ", " + ExactDoubleLiteral(grid.codeMax) + ")";
}

// Returns the encode onto a floating-point grid: the scale division in double, rounded to float,
// then the fp16 encode (Float16) or the saturating E4M3 encode (float8).
inline std::string FloatGridEncodeExpression(const std::string &valueExpr, const QuantizationGrid &grid)
{
   const char *encode =
      grid.kind == EQuantizationGridKind::Float16 ? "EncodeFp16Scaled" : "EncodeE4M3Scaled";
   return std::string("SOFIE::QuantCodec::") + encode + "(static_cast<double>(" + valueExpr + "), " +
          ExactDoubleLiteral(grid.scale) + ")";
}

// Returns the unscaled decode of a floating-point grid's code, as a double.
inline std::string FloatGridDecodeExpression(const std::string &codeExpr, const QuantizationGrid &grid)
{
   if (grid.kind == EQuantizationGridKind::Float16)
      return "SOFIE::QuantCodec::DecodeFp16(static_cast<std::uint16_t>(" + codeExpr + "))";
   return "SOFIE::QuantCodec::DecodeE4M3(static_cast<std::uint8_t>(" + codeExpr + "))";
}

// Returns the scaled decode of any load-decodable per-tensor grid's code.
inline std::string GridDecodeExpression(const std::string &codeExpr, const QuantizationGrid &grid)
{
   if (grid.kind == EQuantizationGridKind::Integer)
      return "SOFIE::QuantCodec::DecodeInteger(static_cast<double>(" + codeExpr + "), " +
             ExactDoubleLiteral(grid.scale) + ", " + std::to_string(grid.zeroPoint) + ".0)";
   return "(" + FloatGridDecodeExpression(codeExpr, grid) + " * " + ExactDoubleLiteral(grid.scale) + ")";
}

// Emits a fused fake-quant boundary: an encode onto the grid and a decode straight back,
// declaring `resultVar` (a snapped float).
inline std::string FakeQuantRoundTripStatements(const std::string &resultVar, const std::string &valueExpr,
                                                const QuantizationGrid &grid, const std::string &indent)
{
   const std::string scale = ExactDoubleLiteral(grid.scale);
   if (grid.IsFloatingPoint())
      return indent + "float const " + resultVar + " = static_cast<float>(" +
             FloatGridDecodeExpression(FloatGridEncodeExpression(valueExpr, grid), grid) + " * " + scale + ");\n";
   return indent + "double const " + resultVar + " = SOFIE::QuantCodec::DecodeInteger(" +
          IntegerEncodeExpression(valueExpr, grid) + ", " + scale + ", " + std::to_string(grid.zeroPoint) +
          ".0);\n";
}

// Emits the encode-only counterpart, which writes the code instead of the snapped float.
inline std::string EncodeToGridStatements(const std::string &destExpr, const std::string &valueExpr,
                                          const QuantizationGrid &grid, const std::string &indent)
{
   const std::string code =
      grid.IsFloatingPoint() ? FloatGridEncodeExpression(valueExpr, grid) : IntegerEncodeExpression(valueExpr, grid);
   return indent + destExpr + " = static_cast<std::remove_reference_t<decltype(" + destExpr + ")>>(" + code +
          ");\n";
}

// Emits a store of `valueExpr` to `destExpr`, applying fused carrier encode or fake-quant snap.
inline std::string FusedStoreStatements(const std::string &destExpr, const std::string &valueExpr,
                                        const std::optional<QuantizationGrid> &carrierGrid,
                                        const std::optional<QuantizationGrid> &fakeQuantGrid,
                                        const std::string &indent)
{
   if (carrierGrid)
      return EncodeToGridStatements(destExpr, valueExpr, *carrierGrid, indent);
   if (fakeQuantGrid)
      return indent + "{\n" + FakeQuantRoundTripStatements("val_snapped", valueExpr, *fakeQuantGrid, indent + "   ") +
             indent + "   " + destExpr + " = static_cast<std::remove_reference_t<decltype(" + destExpr +
             ")>>(val_snapped);\n" + indent + "}\n";
   return indent + destExpr + " = " + valueExpr + ";\n";
}

} // namespace SOFIE

#endif // SOFIE_RQUANTIZATION

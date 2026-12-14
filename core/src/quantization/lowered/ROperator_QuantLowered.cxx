#include "SOFIE/quantization/lowered/ROperator_QuantLowered.hxx"

#include "SOFIE/RQuantization.hxx"
#include "SOFIE/quantization/spec/RQuantization_CodeFormat.hxx"

#include <cmath>

namespace SOFIE {

namespace {

// Full-range per-tensor E4M3 on a power-of-two scale, so a float multiply by 1 / scale is exact.
bool IsPowerOfTwoE4M3Grid(const QuantSpec &spec)
{
   const auto full = MakeFloat8QuantSpec(EQuantEncoding::FP8E4M3, 1.0);
   if (spec.encoding != EQuantEncoding::FP8E4M3 || !spec.IsPerTensor() || spec.ZeroPoint() != 0 ||
       spec.codeMin != full.codeMin || spec.codeMax != full.codeMax)
      return false;
   int exponent = 0;
   const double inverse = 1.0 / spec.Scale();
   return std::frexp(inverse, &exponent) == 0.5 && static_cast<double>(static_cast<float>(inverse)) == inverse;
}

} // namespace

std::string QuantLoadExpression(const QuantBinding &binding, const std::string &element)
{
   if (binding.form == EQuantForm::Codes && binding.spec)
      return QuantDecodeExpression(*binding.spec, element);
   return "static_cast<double>(" + element + ")";
}

QuantStorePlan QuantStorePlan::For(const QuantBinding &binding)
{
   QuantStorePlan plan;
   plan.form = binding.form == EQuantForm::Codes || binding.form == EQuantForm::Snapped ? binding.form
                                                                                         : EQuantForm::Float;
   if (plan.form != EQuantForm::Float)
      plan.spec = binding.spec;
   return plan;
}

std::string QuantStorePlan::StoreStatements(const std::string &valueVar, const std::string &dest,
                                            const std::string &indent, const std::string &residualElement) const
{
   std::string out;
   for (const auto &step : steps) {
      switch (step.kind) {
      case QuantEpilogueStep::Kind::Snap:
         out += indent + valueVar + " = " + QuantDecodeExpression(*step.spec, QuantEncodeExpression(*step.spec, valueVar)) +
                ";\n";
         break;
      case QuantEpilogueStep::Kind::Relu:
         out += indent + valueVar + " = " + valueVar + " < 0.0 ? 0.0 : " + valueVar + ";\n";
         break;
      case QuantEpilogueStep::Kind::Clamp: {
         const std::string lo = ExactDoubleLiteral(step.bounds.first), hi = ExactDoubleLiteral(step.bounds.second);
         out += indent + valueVar + " = " + valueVar + " < " + lo + " ? " + lo + " : (" + valueVar + " > " + hi + " ? " +
                hi + " : " + valueVar + ");\n";
         break;
      }
      case QuantEpilogueStep::Kind::Residual:
         if (residualElement.empty())
            throw std::logic_error("SOFIE quantization: a residual step in a kernel without a residual operand");
         out += indent + valueVar + " = " + valueVar + " + " + ExactDoubleLiteral(step.residualScale) + " * " +
                QuantLoadExpression(step.residual, residualElement) + ";\n";
         break;
      }
   }
   switch (form) {
   case EQuantForm::Codes:
      out += indent + dest + " = static_cast<std::remove_reference_t<decltype(" + dest + ")>>(" +
             QuantEncodeExpression(*spec, valueVar) + ");\n";
      break;
   case EQuantForm::Snapped:
      out += indent + dest + " = static_cast<float>(" + QuantDecodeExpression(*spec, QuantEncodeExpression(*spec, valueVar)) +
             ");\n";
      break;
   default:
      out += indent + dest + " = static_cast<float>(" + valueVar + ");\n";
      break;
   }
   return out;
}

const QuantEpilogueStep *QuantStorePlan::Residual() const
{
   for (const auto &step : steps)
      if (step.kind == QuantEpilogueStep::Kind::Residual)
         return &step;
   return nullptr;
}

bool QuantStorePlan::IsPlainCodes(ETensorType type) const
{
   if (form != EQuantForm::Codes || !spec)
      return false;
   // Unscaled fp16: the epilogue's float-to-half conversion (nearest even, overflow to infinity)
   // is EncodeFp16Scaled with scale 1.
   const bool unscaledFp16 = spec->encoding == EQuantEncoding::FP16 && type == ETensorType::FLOAT16 &&
                             spec->CodeType() == type && spec->IsPerTensor() && spec->Scale() == 1.0;
   // E4M3 on a power-of-two scale: the library's exact multiply by 1 / scale, then its saturating
   // nearest-even conversion, is EncodeE4M3Scaled.
   const bool pow2E4M3 = type == ETensorType::FLOAT8E4M3FN && spec->CodeType() == type && IsPowerOfTwoE4M3Grid(*spec);
   if (!unscaledFp16 && !pow2E4M3 && !IsFullRangeIntegerGrid(*spec, type))
      return false;
   // The encode re-snaps an absorbed pair on the same grid; a pair on another grid needs a separate snap.
   for (const auto &step : steps)
      if (step.kind != QuantEpilogueStep::Kind::Relu &&
          !(step.kind == QuantEpilogueStep::Kind::Snap && SameGrid(*step.spec, *spec)))
         return false;
   return true;
}

} // namespace SOFIE

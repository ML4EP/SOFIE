#include "SOFIE/quantization/lowered/ROperator_QuantLowered.hxx"

#include "SOFIE/RQuantization.hxx"
#include "SOFIE/quantization/spec/RQuantization_CodeFormat.hxx"

namespace SOFIE {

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
      case QuantEpilogueStep::Kind::LeakyRelu:
         out += indent + valueVar + " = " + valueVar + " < 0.0 ? " + ExactDoubleLiteral(step.alpha) + " * " + valueVar +
                " : " + valueVar + ";\n";
         break;
      case QuantEpilogueStep::Kind::Sigmoid:
         // In float, as the float Sigmoid operator computes it; `acc` is the absorbing kernel's.
         out += indent + valueVar + " = static_cast<double>(1.0f / (1.0f + SOFIE_DEVICE_exp(acc, -static_cast<float>(" +
                valueVar + "))));\n";
         break;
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
   if (!unscaledFp16 && !IsFullRangeIntegerGrid(*spec, type))
      return false;
   // The encode re-snaps an absorbed pair on the same grid; a pair on another grid needs a separate snap.
   for (const auto &step : steps)
      if (step.kind != QuantEpilogueStep::Kind::Relu &&
          !(step.kind == QuantEpilogueStep::Kind::Snap && SameGrid(*step.spec, *spec)))
         return false;
   return true;
}

} // namespace SOFIE

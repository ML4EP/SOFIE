#ifndef SOFIE_ROPERATOR_QUANTLOWERED
#define SOFIE_ROPERATOR_QUANTLOWERED

// Base class and load/store helpers for lowered quantized operators. Handlers build these
// operators after Initialize; they exist only in the lowered view and generate Alpaka code,
// with every matrix product emitted as a call on the session's sofieBLAS object (`blas`).

#include "SOFIE/ROperator.hxx"
#include "SOFIE/SOFIE_common.hxx"
#include "SOFIE/quantization/handlers/RQuantization_Handler.hxx"
#include "SOFIE/quantization/spec/RQuantization_Spec.hxx"

#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SOFIE {

// Returns the device expression that reads `element` of an operand binding as a double.
// Codes are decoded on their grid; plain and snapped floats are read unchanged.
std::string QuantLoadExpression(const QuantBinding &binding, const std::string &element);

// One step a lowered operator applies to its real value before the store: an operator it
// absorbed (a boundary pair's snap, Relu, Clip, LeakyRelu, Sigmoid, a residual Add) or one fused
// by the parser.
struct QuantEpilogueStep {
   enum class Kind { Snap, Relu, Clamp, Residual, LeakyRelu, Sigmoid };
   Kind kind = Kind::Relu;
   std::optional<QuantSpec> spec;            // Snap: the pair's grid
   std::pair<double, double> bounds{0, 0};   // Clamp: the constant bounds
   QuantBinding residual;                    // Residual: a tensor of the output's shape, read at
   double residualScale = 1.0;               // the output's index and added times this scale
   double alpha = 0.0;                       // LeakyRelu: the slope below zero

   static QuantEpilogueStep Snap(const QuantSpec &grid) { return {Kind::Snap, grid, {0, 0}, {}, 1.0}; }
   static QuantEpilogueStep Relu() { return {Kind::Relu, std::nullopt, {0, 0}, {}, 1.0}; }
   static QuantEpilogueStep Clamp(double lo, double hi) { return {Kind::Clamp, std::nullopt, {lo, hi}, {}, 1.0}; }
   static QuantEpilogueStep Residual(QuantBinding binding, double scale = 1.0)
   {
      return {Kind::Residual, std::nullopt, {0, 0}, std::move(binding), scale};
   }
   static QuantEpilogueStep LeakyRelu(double alpha) { return {Kind::LeakyRelu, std::nullopt, {0, 0}, {}, 1.0, alpha}; }
   static QuantEpilogueStep Sigmoid() { return {Kind::Sigmoid, std::nullopt, {0, 0}, {}, 1.0}; }
};

// Store recipe for a lowered operator's result. The arithmetic yields the real value `double v`;
// the plan applies the steps in order, then writes the output form (float / snapped / codes).
struct QuantStorePlan {
   std::vector<QuantEpilogueStep> steps;
   EQuantForm form = EQuantForm::Float;   // Float, Snapped or Codes
   std::optional<QuantSpec> spec;         // Output grid; set for Snapped and Codes

   // Returns the plan that writes `binding` with nothing absorbed.
   static QuantStorePlan For(const QuantBinding &binding);
   // Returns the statements that convert `valueVar` (a double) into the value stored in `dest`.
   // `residualElement` is the kernel's expression for the residual's element; required when a
   // step adds a residual.
   std::string StoreStatements(const std::string &valueVar, const std::string &dest, const std::string &indent,
                               const std::string &residualElement = "") const;
   // Returns the step that adds a residual, or null.
   const QuantEpilogueStep *Residual() const;
   // Returns true when the store is exactly "round(v / scale) saturated to `type`" (zero point 0,
   // full range, nearest-even), or the unscaled fp16 rounding of v, which a BLAS epilogue writing
   // `type` computes, after Relu steps and snaps on the output's own grid (both commute with that
   // rounding).
   bool IsPlainCodes(ETensorType type) const;
};

class ROperator_QuantLowered : public ROperator {
protected:
   static std::string Ptr(const std::string &tensor) { return "alpaka::getPtrNative(deviceBuf_" + tensor + ")"; }
   // Returns a typed null pointer expression, passed for an absent optional kernel operand.
   static std::string Null(const char *type) { return "static_cast<" + std::string(type) + " const *>(nullptr)"; }
   // Returns Ptr(tensor), or Null(type) when `tensor` is empty (the operand is absent).
   static std::string OrNull(const std::string &tensor, const char *type)
   {
      return tensor.empty() ? Null(type) : Ptr(tensor);
   }

   // Emits a compile-time check placed before a float8 BLAS call. SOFIE's codec writes OCP E4M3FN
   // bytes, which a FNUZ-only HIP target (sofieBLAS reports Fp8IsFnuz) decodes differently; the
   // check rejects such builds.
   std::string RequireOcpFloat8() const
   {
      return SP + "if constexpr (requires { std::remove_reference_t<decltype(blas)>::Fp8IsFnuz; })\n" + SP + SP +
             "static_assert(!std::remove_reference_t<decltype(blas)>::Fp8IsFnuz, \"SOFIE quantizes to OCP "
             "E4M3FN, but this HIP target uses the FNUZ float8 formats\");\n";
   }

   // Emits a 1D launch of one thread per element; the kernel takes (acc, args..., n).
   std::string Launch1D(const std::string &opName, const std::string &kernelInstance, std::size_t elements,
                        const std::string &args) const
   {
      std::stringstream out;
      out << SP << "{\n";
      out << SP << SP << "auto const workDiv = sofie_workdiv(Vec::all(Idx{" << elements << "}));\n";
      out << SP << SP << "alpaka::enqueue(queue, alpaka::createTaskKernel<Acc>(workDiv, " << kernelInstance << ", "
          << args << ", static_cast<std::size_t>(" << elements << ")));\n";
      out << SP << "}\n";
      (void)opName;
      return out.str();
   }

public:
   // No-op: handlers build lowered operators from an already initialized model.
   void Initialize(RModel &) override {}
   std::string Generate(std::string) override
   {
      throw std::runtime_error("SOFIE quantized operator " + fName +
                               " generates Alpaka code only; plain C++ generation keeps the float path");
   }
   std::vector<ETensorType> TypeInference(std::vector<ETensorType>) override { return {}; }
   std::vector<std::vector<size_t>> ShapeInference(std::vector<std::vector<size_t>>) override { return {}; }
};

} // namespace SOFIE

#endif // SOFIE_ROPERATOR_QUANTLOWERED

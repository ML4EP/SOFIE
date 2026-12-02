#ifndef SOFIE_ROPERATOR_QUANTIZEDELEMENTWISE
#define SOFIE_ROPERATOR_QUANTIZEDELEMENTWISE

// Quantized elementwise Add / Sub / Mul / Div on operands in any decided form (int8/uint8/float8 codes decoded
// on their own grid, floats read directly), computed in double and stored per a QuantStorePlan.
// Multidirectional broadcasting follows ROperator_BasicBinary: operand extents are right-aligned
// and a size-1 axis broadcasts through a zero stride.

#include "SOFIE/quantization/lowered/ROperator_QuantLowered.hxx"

#include <algorithm>

namespace SOFIE {

// The binary operation of a quantized elementwise operator.
enum class EQuantElementwiseOp { Add, Sub, Mul, Div };

// Returns the ONNX name of `op`.
inline const char *QuantElementwiseOpName(EQuantElementwiseOp op)
{
   switch (op) {
   case EQuantElementwiseOp::Add: return "Add";
   case EQuantElementwiseOp::Sub: return "Sub";
   case EQuantElementwiseOp::Mul: return "Mul";
   case EQuantElementwiseOp::Div: return "Div";
   }
   return "?";
}

class ROperator_QuantizedElementwise final : public ROperator_QuantLowered {
   EQuantElementwiseOp fOp;
   QuantBinding fA, fB;
   std::string fY;
   QuantStorePlan fStore;
   std::vector<std::size_t> fShapeA, fShapeB, fShapeY;

   // Returns the operation on the decoded operands `va` and `vb`.
   std::string Expression() const
   {
      switch (fOp) {
      case EQuantElementwiseOp::Add: return "va + vb";
      case EQuantElementwiseOp::Sub: return "va - vb";
      case EQuantElementwiseOp::Mul: return "va * vb";
      case EQuantElementwiseOp::Div: return "va / vb";
      }
      throw std::logic_error("SOFIE quantization: unknown elementwise operation");
   }

   // Returns the statements that read the operand elements `a` and `b`, apply the operation in
   // double and store the result in `dest` per the store plan.
   std::string ElementStatements(const std::string &a, const std::string &b, const std::string &dest,
                                 const std::string &indent) const
   {
      return indent + "double const va = " + QuantLoadExpression(fA, a) + ";\n" + indent +
             "double const vb = " + QuantLoadExpression(fB, b) + ";\n" + indent + "double v = " + Expression() +
             ";\n" + fStore.StoreStatements("v", dest, indent);
   }

public:
   ROperator_QuantizedElementwise(EQuantElementwiseOp op, QuantBinding a, QuantBinding b, std::string y, QuantStorePlan store,
                                  std::vector<std::size_t> shapeA, std::vector<std::size_t> shapeB,
                                  std::vector<std::size_t> shapeY)
      : fOp(op), fA(std::move(a)), fB(std::move(b)), fY(std::move(y)), fStore(std::move(store)),
        fShapeA(std::move(shapeA)), fShapeB(std::move(shapeB)), fShapeY(std::move(shapeY))
   {
      fInputTensorNames = {fA.tensor, fB.tensor};
      fOutputTensorNames = {fY};
   }

   // A step of a fused element-wise chain unless the store adds a residual (a third operand).
   bool IsElementwise() const override { return fStore.Residual() == nullptr; }

   // Returns this operator's statements as one expression of the stored type (codes, or float),
   // so a fused chain rounds exactly where this kernel does.
   std::string GetElementwiseExpr(const std::vector<std::string> &inputs) const override
   {
      const std::string type =
         fStore.form == EQuantForm::Codes ? ConvertTypeToString(fStore.spec->CodeType()) : std::string("float");
      std::string body = ElementStatements(inputs[0], inputs[1], "y", " ");
      std::replace(body.begin(), body.end(), '\n', ' ');
      return "[&] { " + type + " y;" + body + "return y; }()";
   }

   std::string Generate_GPU_Kernel_ALPAKA(std::string opName) override
   {
      opName = "op_" + opName;
      std::string op = "\n//------ QUANTIZED_ELEMENTWISE_KERNEL_ALPAKA " + opName + "\n";
      op += SP + "struct QuantizedElementwiseKernel_" + opName + " {\n";
      op += SP + SP + "template<typename TAcc, typename TA, typename TB, typename TOut>\n";
      op += SP + SP + "ALPAKA_FN_ACC void operator()(TAcc const & acc, TA const * a, TB const * b, TOut * y, "
                      "std::size_t const n) const {\n";
      op += SP + SP + SP + "auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += SP + SP + SP + "if (idx >= n) return;\n";
      op += ElementStatements("a[" + UTILITY::BroadcastOffsetExpression(fShapeA, fShapeY, "idx") + "]",
                              "b[" + UTILITY::BroadcastOffsetExpression(fShapeB, fShapeY, "idx") + "]", "y[idx]",
                              SP + SP + SP);
      op += SP + SP + "}\n" + SP + "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string opName) override
   {
      opName = "op_" + opName;
      return SP + "QuantizedElementwiseKernel_" + opName + " quantizedElementwiseKernel_" + opName + ";\n";
   }

   std::string Generate_GPU_ALPAKA(std::string opName) override
   {
      opName = "op_" + opName;
      return "\n//------ QUANTIZED_ELEMENTWISE " + opName + "\n" +
             Launch1D(opName, "quantizedElementwiseKernel_" + opName, ConvertShapeToLength(fShapeY),
                      Ptr(fA.tensor) + ", " + Ptr(fB.tensor) + ", " + Ptr(fY));
   }
};

} // namespace SOFIE

#endif // SOFIE_ROPERATOR_QUANTIZEDELEMENTWISE

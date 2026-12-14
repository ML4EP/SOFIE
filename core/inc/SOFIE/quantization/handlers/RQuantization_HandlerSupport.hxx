#ifndef SOFIE_RQUANTIZATION_HANDLERSUPPORT
#define SOFIE_RQUANTIZATION_HANDLERSUPPORT

// Helpers shared by the family handlers that need a QuantContext: declining a lowering, reading constants through the context, and the epilogue absorption
// walk after an arithmetic operator. Context-free helpers live in RQuantization_Utils.hxx.

#include "SOFIE/RModel.hxx"
#include "SOFIE/quantization/handlers/RQuantization_Handler.hxx"
#include "SOFIE/quantization/lowered/ROperator_QuantLowered.hxx"
#include "SOFIE/quantization/spec/RQuantization_CodeFormat.hxx"
#include "SOFIE/quantization/utils/RQuantization_Utils.hxx"

#include <optional>
#include <string>
#include <vector>

namespace SOFIE {

// Records why a lowering cannot proceed and returns false, so
// the driver pins the operator to float.
inline bool Decline(const QuantContext &ctx, const std::string &reason)
{
   ctx.report.Record("lower", ctx.op.op.Name(), reason);
   return false;
}

// Returns the model behind a context for reading initializer data
inline RModel &MutableModel(const QuantContext &ctx)
{
   return const_cast<RModel &>(ctx.Graph().Model());
}

template <typename T>
std::vector<T> ReadConstant(const QuantContext &ctx, const std::string &tensor)
{
   return MutableModel(ctx).GetTensorData<T>(tensor);
}

// Returns a constant's codes as whole numbers or raw bytes, whatever
// their storage type.
inline std::vector<double> ReadCodes(const QuantContext &ctx, const std::string &tensor)
{
   return ReadCodes(MutableModel(ctx), tensor);
}

// Epilogue an arithmetic operator absorbs after its single output `start`: a chain of steps,
// each the exclusive consumer of the previous tensor (QuantGraphView::FindExclusiveConsumer), in any order:
//   Encode -> Decode on one grid (a snap) | Relu | Clip (constant bounds) | LeakyRelu | Sigmoid |
//   Reshape (moves no element, so the flat index is unchanged) |
//   Add of a residual (with `residual` set; at most one),
// applied in graph order by the store. The chain ends at its last Relu, Clip, LeakyRelu, Sigmoid
// or residual Add, so nothing is absorbed without one: a trailing boundary pair is a form
// decision. The residual is
// the other operand of an Add, a runtime tensor of the same shape written before the absorbing
// operator runs; it becomes the absorption's side input, and its step names the tensor.
struct AbsorbedEpilogue {
   QuantAbsorption absorption;
   std::vector<QuantEpilogueStep> steps;
};
std::optional<AbsorbedEpilogue> FindAbsorbableEpilogue(const QuantContext &ctx, const std::string &start,
                                                       bool residual = false);

// Returns the store plan for an absorbing operator's output: the absorbed steps, then the
// decided form. A residual step reads side input k from `sideInputs[k]`, the decided bindings
// of the absorption's side inputs.
QuantStorePlan StorePlanFor(const QuantBinding &output, const std::optional<AbsorbedEpilogue> &epilogue,
                            const std::vector<QuantBinding> &sideInputs = {});

} // namespace SOFIE

#endif // SOFIE_RQUANTIZATION_HANDLERSUPPORT

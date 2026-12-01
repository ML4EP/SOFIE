#include "SOFIE/quantization/handlers/RQuantization_HandlerSupport.hxx"

#include "SOFIE/ROperator_BasicBinary.hxx"
#include "SOFIE/ROperator_Clip.hxx"
#include "SOFIE/ROperator_Relu.hxx"
#include "SOFIE/ROperator_Reshape.hxx"
#include "SOFIE/quantization/frontend/ROperator_QuantBoundary.hxx"

#include <stdexcept>

namespace SOFIE {

namespace {
// Returns the sole emitted reader of `tensor`, or null when it has several readers or is a
// graph output.
const ROperator *SoleReader(const QuantContext &ctx, const std::string &tensor, std::size_t &index)
{
   const auto &graph = ctx.Graph();
   const auto &readers = graph.Consumers(tensor);
   if (readers.size() != 1 || graph.IsGraphOutput(tensor))
      return nullptr;
   index = readers[0];
   return graph.Op(index);
}

// Returns the residual when `add` is an Add of `tensor` and a runtime tensor of the same shape
// that is written before the operator in `ctx` runs.
std::optional<std::string> ResidualOfAdd(const QuantContext &ctx, const ROperator *reader, const std::string &tensor)
{
   const auto *add = dynamic_cast<const ROperator_BasicBinary<float, EBasicBinaryOperator::Add> *>(reader);
   if (add == nullptr)
      return std::nullopt;
   const auto inputs = add->GetOpInputTensors();
   if (inputs.size() != 2 || inputs[0] == inputs[1])
      return std::nullopt;
   const std::string other(inputs[0] == tensor ? inputs[1] : inputs[0]);
   const auto &graph = ctx.Graph();
   if (graph.IsConstant(other) || graph.Shape(other) != graph.Shape(tensor))
      return std::nullopt;
   const auto producer = graph.Producer(other);
   if (producer && *producer >= ctx.op.index)
      return std::nullopt;
   return other;
}
} // namespace

std::optional<AbsorbedEpilogue> FindAbsorbableEpilogue(const QuantContext &ctx, const std::string &start,
                                                       bool residual)
{
   AbsorbedEpilogue chain;
   std::optional<AbsorbedEpilogue> absorbed;
   std::string tensor = start;
   std::size_t index = 0;
   for (const ROperator *reader = SoleReader(ctx, tensor, index); reader != nullptr;
        reader = SoleReader(ctx, tensor, index)) {
      bool ends = true;   // the chain may end after this step
      if (const auto *reshape = dynamic_cast<const ROperator_Reshape *>(reader)) {
         ends = false;
         chain.absorption.operators.push_back(index);
         tensor = reshape->GetOutputTensor();
      } else if (const auto *encode = dynamic_cast<const ROperator_QuantEncode *>(reader)) {
         // A boundary pair: an encode read only by a decode on the same grid.
         const std::size_t encodeIndex = index;
         const auto *decode =
            dynamic_cast<const ROperator_QuantDecode *>(SoleReader(ctx, encode->GetOutputTensor(), index));
         if (encode->IsView() || decode == nullptr || decode->IsView() || !SameGrid(encode->GetSpec(), decode->GetSpec()))
            break;
         ends = false;
         chain.steps.push_back(QuantEpilogueStep::Snap(encode->GetSpec()));
         chain.absorption.operators.push_back(encodeIndex);
         chain.absorption.operators.push_back(index);
         tensor = decode->GetOutputTensor();
      } else if (dynamic_cast<const ROperator_Relu<float> *>(reader) != nullptr) {
         chain.steps.push_back(QuantEpilogueStep::Relu());
         chain.absorption.operators.push_back(index);
         tensor = std::string(reader->GetOpOutputTensors()[0]);
      } else if (const auto *clip = dynamic_cast<const ROperator_Clip<float> *>(reader);
                 clip != nullptr && clip->ClipBoundsAreConstant()) {
         chain.steps.push_back(QuantEpilogueStep::Clamp(clip->ClipMin(), clip->ClipMax()));
         chain.absorption.operators.push_back(index);
         tensor = std::string(reader->GetOpOutputTensors()[0]);
      } else if (auto other = residual && chain.absorption.sideInputs.empty() ? ResidualOfAdd(ctx, reader, tensor)
                                                                              : std::nullopt) {
         QuantBinding side;
         side.tensor = *other;
         chain.steps.push_back(QuantEpilogueStep::Residual(side));
         chain.absorption.operators.push_back(index);
         chain.absorption.sideInputs.push_back(*other);
         tensor = std::string(reader->GetOpOutputTensors()[0]);
      } else {
         break;
      }
      if (ends) {
         chain.absorption.output = tensor;
         absorbed = chain;
      }
   }
   return absorbed;
}

QuantStorePlan StorePlanFor(const QuantBinding &output, const std::optional<AbsorbedEpilogue> &epilogue,
                            const std::vector<QuantBinding> &sideInputs)
{
   auto plan = QuantStorePlan::For(output);
   if (!epilogue)
      return plan;
   plan.steps = epilogue->steps;
   std::size_t side = 0;
   for (auto &step : plan.steps)
      if (step.kind == QuantEpilogueStep::Kind::Residual) {
         if (side >= sideInputs.size())
            throw std::logic_error("SOFIE quantization: an absorbed residual without a decided binding");
         step.residual = sideInputs[side++];
      }
   return plan;
}

} // namespace SOFIE

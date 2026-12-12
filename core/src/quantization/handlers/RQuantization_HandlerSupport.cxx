#include "SOFIE/quantization/handlers/RQuantization_HandlerSupport.hxx"

#include "SOFIE/ROperator_BasicBinary.hxx"
#include "SOFIE/ROperator_Clip.hxx"
#include "SOFIE/ROperator_LeakyRelu.hxx"
#include "SOFIE/ROperator_Relu.hxx"
#include "SOFIE/ROperator_Reshape.hxx"
#include "SOFIE/ROperator_Sigmoid.hxx"
#include "SOFIE/quantization/frontend/ROperator_QuantBoundary.hxx"

#include <stdexcept>

namespace SOFIE {

namespace {
// Returns the residual when `consumer` is an Add of `tensor` and a runtime tensor of the same shape
// that is written before the operator in `ctx` runs.
std::optional<std::string> ResidualOfAdd(const QuantContext &ctx, const ROperator *consumer, const std::string &tensor)
{
   const auto *add = dynamic_cast<const ROperator_BasicBinary<float, EBasicBinaryOperator::Add> *>(consumer);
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
   const auto &graph = ctx.Graph();
   AbsorbedEpilogue chain;
   std::optional<AbsorbedEpilogue> absorbed;
   std::string tensor = start;
   // Each step must be the exclusive consumer of the previous tensor: once absorbed, that tensor
   // is never written, so no other operator or graph output may read it.
   for (auto index = graph.FindExclusiveConsumer(tensor); index; index = graph.FindExclusiveConsumer(tensor)) {
      const ROperator *consumer = graph.Op(*index);
      bool ends = true;   // the chain may end after this step
      if (const auto *reshape = dynamic_cast<const ROperator_Reshape *>(consumer)) {
         ends = false;
         chain.absorption.operators.push_back(*index);
         tensor = reshape->GetOutputTensor();
      } else if (const auto *encode = dynamic_cast<const ROperator_QuantEncode *>(consumer)) {
         // A boundary pair: an encode whose exclusive consumer is a decode on the same grid.
         const auto decodeIndex = graph.FindExclusiveConsumer(encode->GetOutputTensor());
         const auto *decode =
            decodeIndex ? dynamic_cast<const ROperator_QuantDecode *>(graph.Op(*decodeIndex)) : nullptr;
         if (encode->IsView() || decode == nullptr || decode->IsView() || !SameGrid(encode->GetSpec(), decode->GetSpec()))
            break;
         ends = false;
         chain.steps.push_back(QuantEpilogueStep::Snap(encode->GetSpec()));
         chain.absorption.operators.push_back(*index);
         chain.absorption.operators.push_back(*decodeIndex);
         tensor = decode->GetOutputTensor();
      } else if (dynamic_cast<const ROperator_Relu<float> *>(consumer) != nullptr) {
         chain.steps.push_back(QuantEpilogueStep::Relu());
         chain.absorption.operators.push_back(*index);
         tensor = std::string(consumer->GetOpOutputTensors()[0]);
      } else if (const auto *clip = dynamic_cast<const ROperator_Clip<float> *>(consumer);
                 clip != nullptr && clip->ClipBoundsAreConstant()) {
         chain.steps.push_back(QuantEpilogueStep::Clamp(clip->ClipMin(), clip->ClipMax()));
         chain.absorption.operators.push_back(*index);
         tensor = std::string(consumer->GetOpOutputTensors()[0]);
      } else if (const auto *leaky = dynamic_cast<const ROperator_LeakyRelu<float> *>(consumer)) {
         chain.steps.push_back(QuantEpilogueStep::LeakyRelu(leaky->GetAlpha()));
         chain.absorption.operators.push_back(*index);
         tensor = std::string(consumer->GetOpOutputTensors()[0]);
      } else if (dynamic_cast<const ROperator_Sigmoid<float> *>(consumer) != nullptr) {
         chain.steps.push_back(QuantEpilogueStep::Sigmoid());
         chain.absorption.operators.push_back(*index);
         tensor = std::string(consumer->GetOpOutputTensors()[0]);
      } else if (auto other = residual && chain.absorption.sideInputs.empty() ? ResidualOfAdd(ctx, consumer, tensor)
                                                                              : std::nullopt) {
         QuantBinding side;
         side.tensor = *other;
         chain.steps.push_back(QuantEpilogueStep::Residual(side));
         chain.absorption.operators.push_back(*index);
         chain.absorption.sideInputs.push_back(*other);
         tensor = std::string(consumer->GetOpOutputTensors()[0]);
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

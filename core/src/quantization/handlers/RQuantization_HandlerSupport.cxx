#include "SOFIE/quantization/handlers/RQuantization_HandlerSupport.hxx"

#include "SOFIE/ROperator_BasicBinary.hxx"
#include "SOFIE/ROperator_Clip.hxx"
#include "SOFIE/ROperator_Relu.hxx"
#include "SOFIE/quantization/frontend/ROperator_QuantBoundary.hxx"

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

// Returns the residual when the sole reader of `tensor` (at `index`) is an Add of `tensor` and a
// runtime tensor of the same shape that is written before the operator in `ctx` runs.
std::optional<std::string> ResidualOfAdd(const QuantContext &ctx, const std::string &tensor, std::size_t &index)
{
   const auto *add =
      dynamic_cast<const ROperator_BasicBinary<float, EBasicBinaryOperator::Add> *>(SoleReader(ctx, tensor, index));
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
   AbsorbedEpilogue head;
   std::string headTensor = start;
   std::size_t index = 0;
   if (residual) {
      if (auto other = ResidualOfAdd(ctx, start, index)) {
         head.residual = *other;
         head.absorption.operators.push_back(index);
         head.absorption.sideInputs.push_back(*other);
         headTensor = std::string(ctx.Graph().Op(index)->GetOpOutputTensors()[0]);
      }
   }
   // The residual Add alone, for when the rest of the chain has no Relu or Clip.
   auto withHead = [&]() -> std::optional<AbsorbedEpilogue> {
      if (!head.residual)
         return std::nullopt;
      head.absorption.output = headTensor;
      return head;
   };
   AbsorbedEpilogue epilogue = head;
   std::string tensor = headTensor;

   // The output's own fake quant: an encode read only by a decode on the same grid.
   if (const auto *encode = dynamic_cast<const ROperator_QuantEncode *>(SoleReader(ctx, tensor, index))) {
      const std::size_t encodeIndex = index;
      const auto *decode = dynamic_cast<const ROperator_QuantDecode *>(SoleReader(ctx, encode->GetOutputTensor(), index));
      if (encode->IsView() || decode == nullptr || decode->IsView() || !SameGrid(encode->GetSpec(), decode->GetSpec()))
         return withHead();
      epilogue.snap = encode->GetSpec();
      epilogue.absorption.operators.push_back(encodeIndex);
      epilogue.absorption.operators.push_back(index);
      tensor = decode->GetOutputTensor();
   }

   for (int step = 0; step < 2; ++step) {
      const ROperator *reader = SoleReader(ctx, tensor, index);
      if (const auto *relu = dynamic_cast<const ROperator_Relu<float> *>(reader); relu != nullptr && !epilogue.relu) {
         epilogue.relu = true;
      } else if (const auto *clip = dynamic_cast<const ROperator_Clip<float> *>(reader);
                 clip != nullptr && !epilogue.clamp && clip->ClipBoundsAreConstant()) {
         epilogue.clamp = std::make_pair(static_cast<double>(clip->ClipMin()), static_cast<double>(clip->ClipMax()));
      } else {
         break;
      }
      epilogue.absorption.operators.push_back(index);
      tensor = std::string(reader->GetOpOutputTensors()[0]);
   }
   if (!epilogue.relu && !epilogue.clamp)
      return withHead();
   epilogue.absorption.output = tensor;
   return epilogue;
}

QuantStorePlan StorePlanFor(const QuantBinding &output, const std::optional<AbsorbedEpilogue> &epilogue)
{
   auto plan = QuantStorePlan::For(output);
   if (epilogue) {
      plan.snapBefore = epilogue->snap;
      plan.relu = epilogue->relu;
      plan.clamp = epilogue->clamp;
   }
   return plan;
}

} // namespace SOFIE

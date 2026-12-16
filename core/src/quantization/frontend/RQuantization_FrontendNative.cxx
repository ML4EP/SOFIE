#include "SOFIE/quantization/frontend/RQuantization_Frontend.hxx"

#include "SOFIE/RModel.hxx"
#include "SOFIE/ROperator_Cast.hxx"
#include "SOFIE/quantization/graph/RQuantization_Graph.hxx"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace SOFIE {

namespace {

bool IsNativeLowPrecision(ETensorType type)
{
   return IsFP8TensorType(type) || (type == ETensorType::FLOAT16 || type == ETensorType::BFLOAT16);
}

// Returns the parameters of a native low-precision tensor, which holds values directly: the
// format's own grid with scale 1.
QuantBoundaryParameters NativeLowPrecisionParameters(ETensorType type, const std::string &tensor)
{
   QuantBoundaryParameters params;
   params.scaleValue = 1.0;
   if (type == ETensorType::BFLOAT16) {
      params.encoding = EQuantEncoding::BF16;
      params.origin = "native BF16 tensor " + tensor;
      return params;
   }
   if (type == ETensorType::FLOAT16) {
      params.encoding = EQuantEncoding::FP16;
      params.origin = "native FP16 tensor " + tensor;
      return params;
   }
   if (type != ETensorType::FLOAT8E4M3FN)
      throw std::runtime_error("SOFIE native low-precision tensor " + tensor + " is " + ConvertTypeToString(type) +
                               "; only FLOAT8E4M3FN, FLOAT16 and BFLOAT16 have a codec");
   params.encoding = EQuantEncoding::FP8E4M3;
   params.origin = "native FP8 tensor " + tensor;
   return params;
}

const char *NativeName(ETensorType type)
{
   return type == ETensorType::FLOAT16 ? "fp16" : type == ETensorType::BFLOAT16 ? "bf16" : "fp8";
}

} // namespace

std::vector<std::unique_ptr<ROperator>> NativeLowPrecisionFrontend::Prepare(RModel &model,
                                                                            QuantModelAccess &access) const
{
   // Moves every float8 / fp16 initializer an operator reads behind a decode under its own name,
   // except those a Q/DQ or QONNX boundary reads: those are the boundary's codes (or zero
   // point), which its own frontend decodes on the boundary's grid.
   std::set<std::string> read, readByBoundary;
   for (std::size_t i = 0; i < access.OperatorCount(); ++i) {
      const auto &op = access.Operator(i);
      for (const auto &input : op.GetOpInputTensors())
         (op.IsQuantizationBoundary() ? readByBoundary : read).insert(std::string(input));
   }

   std::vector<std::unique_ptr<ROperator>> decodes;
   for (const auto &name : read) {
      // Only graph inputs and initializers have a type before Initialize.
      const bool input = access.IsGraphInput(name);
      if (!(input || model.IsInitializedTensor(name)) || !IsNativeLowPrecision(model.GetTensorType(name)))
         continue;
      const auto type = model.GetTensorType(name);
      if (readByBoundary.count(name) != 0)
         throw std::runtime_error("SOFIE low-precision initializer " + name +
                                  " is read both as quantization codes and as a native value");
      auto params = NativeLowPrecisionParameters(type, name);
      const std::string codes = name + "_codes";
      // A low-precision graph input keeps its declared type: the session takes its codes (uint16
      // fp16 / uint8 float8 bit patterns) under the renamed input, decoded for the readers.
      if (input) {
         if (model.IsDimInputTensor(name))
            throw std::runtime_error("SOFIE native " + ConvertTypeToString(type) + " graph input " + name +
                                     " has a dynamic shape, which low-precision inputs do not support yet");
         access.RenameGraphInput(name, codes);
      } else {
         access.RenameInitializer(name, codes);
      }
      decodes.push_back(std::make_unique<ROperator_QuantDecode>(codes, name, std::move(params)));
      decodes.back()->fName = std::string("native_") + NativeName(type) + "_decode_" + name;
   }
   return decodes;
}

std::optional<std::vector<std::unique_ptr<ROperator>>> NativeLowPrecisionFrontend::Translate(const ROperator &op,
                                                                                             RModel &model) const
{
   const auto *cast = dynamic_cast<const ROperator_Cast *>(&op);
   if (cast == nullptr)
      return std::nullopt;
   std::vector<std::unique_ptr<ROperator>> replacement;
   const auto &in = cast->GetInputTensor();
   const auto &out = cast->GetOutputTensor();
   if (IsNativeLowPrecision(cast->GetTargetType())) {
      // float -> float8 / fp16: encodes onto the format, then decodes for every reader. The
      // parser makes every implicit fp16 result an explicit Cast, so this is also where fp16
      // computations round (ONNX-exact).
      auto params = NativeLowPrecisionParameters(cast->GetTargetType(), out);
      replacement.push_back(std::make_unique<ROperator_QuantEncode>(in, out + "_codes", params));
      replacement.push_back(std::make_unique<ROperator_QuantDecode>(out + "_codes", out, std::move(params)));
      // A low-precision graph output keeps its declared type: the session returns the codes.
      QuantModelAccess access(model);
      const auto &outputs = access.GraphOutputs();
      if (std::find(outputs.begin(), outputs.end(), out) != outputs.end())
         access.ReplaceGraphOutput(out, out + "_codes");
      return replacement;
   }
   // A Cast to float stays an ordinary float cast: every float8 / fp16 value is already decoded.
   return std::nullopt;
}

} // namespace SOFIE

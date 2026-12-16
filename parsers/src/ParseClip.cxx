#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/operators/ROperator_Clip.hxx"
#include "onnx.hxx"

#include <limits>
#include <memory>

namespace SOFIE {

ParserFuncSignature ParseClip = [](RModelParser_ONNX &parser,
                                   const onnx::NodeProto &nodeproto) {

   if (nodeproto.input_size() < 1) {
      throw std::runtime_error(
         "SOFIE ONNX Parser Clip op has invalid input size " +
         std::to_string(nodeproto.input_size()) + " (expected 1, 2 or 3)");
   }

   if (!parser.IsRegisteredTensorType(nodeproto.input(0))) {
      throw std::runtime_error(
         "SOFIE ONNX Parser Clip op has input tensor " +
         nodeproto.input(0) + " but its type is not yet registered");
   }

   ETensorType input_type = parser.GetTensorType(nodeproto.input(0));

   std::string minName = (nodeproto.input_size() > 1) ?  nodeproto.input(1) : "";
   std::string maxName = (nodeproto.input_size() > 2) ? nodeproto.input(2) : "";

   if (!minName.empty() && parser.IsRegisteredTensorType(minName)) {
      if (parser.GetTensorType(minName) != input_type) {
         throw std::runtime_error(
            "SOFIE ONNX Parser Clip op: min tensor " + minName +
            " type " + ConvertTypeToString(parser.GetTensorType(minName)) +
            " does not match input type " + ConvertTypeToString(input_type));
      }
   }
   if (!maxName.empty() && parser.IsRegisteredTensorType(maxName)) {
      if (parser.GetTensorType(maxName) != input_type) {
         throw std::runtime_error(
            "SOFIE ONNX Parser Clip op: max tensor " + maxName +
            " type " + ConvertTypeToString(parser.GetTensorType(maxName)) +
            " does not match input type " + ConvertTypeToString(input_type));
      }
   }

   // Before opset 11 the bounds are given by the min and max attributes instead of inputs
   bool hasMinAttr = false;
   bool hasMaxAttr = false;
   float minAttr = 0;
   float maxAttr = 0;
   for (int i = 0; i < nodeproto.attribute_size(); i++) {
      const std::string &attribute_name = nodeproto.attribute(i).name();
      if (attribute_name == "min") {
         minAttr = nodeproto.attribute(i).f();
         hasMinAttr = true;
      } else if (attribute_name == "max") {
         maxAttr = nodeproto.attribute(i).f();
         hasMaxAttr = true;
      }
   }

   std::unique_ptr<ROperator> op;
   std::string output_name = nodeproto.output(0);

   auto makeClip = [&](auto typeTag) -> std::unique_ptr<ROperator> {
      using T = decltype(typeTag);
      if (hasMinAttr || hasMaxAttr) {
         // a missing bound means no clipping on that side
         T minVal = hasMinAttr ? static_cast<T>(minAttr) : std::numeric_limits<T>::lowest();
         T maxVal = hasMaxAttr ? static_cast<T>(maxAttr) : std::numeric_limits<T>::max();
         return std::make_unique<ROperator_Clip<T>>(nodeproto.input(0), output_name, minVal, maxVal);
      }
      return std::make_unique<ROperator_Clip<T>>(nodeproto.input(0), output_name, minName, maxName);
   };

   switch (input_type) {
   case ETensorType::FLOAT:
      op = makeClip(float{});
      break;
   case ETensorType::DOUBLE:
      op = makeClip(double{});
      break;
   case ETensorType::INT32:
      op = makeClip(int32_t{});
      break;
   case ETensorType::INT64:
      op = makeClip(int64_t{});
      break;
   default:
      throw std::runtime_error(
         "SOFIE - Unsupported - Clip Operator does not yet support "
         "input type " + ConvertTypeToString(input_type));
   }

   if (!parser.IsRegisteredTensorType(output_name)) {
      parser.RegisterTensorType(output_name, input_type);
   }

   return op;
};

}

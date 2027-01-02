#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/operators/ROperator_Resize.hxx"
#include "onnx.hxx"

namespace SOFIE {

// same function used to parse Resize and the older Upsample

ParserFuncSignature ParseResize = [](RModelParser_ONNX &parser, const onnx::NodeProto &nodeproto) {
   const std::string input_name = nodeproto.input(0);
   if (!parser.IsRegisteredTensorType(input_name))
      throw std::runtime_error("SOFIE ONNX Parser Resize op has input tensor " + input_name +
                               " but its type is not yet registered");
   const ETensorType input_type = parser.GetTensorType(input_name);

   RAttributes_Resize attr;
   std::string scales_name;
   std::string sizes_name;
   if (nodeproto.op_type() == "Upsample") {
      // Upsample(X, scales), equivalent to Resize with these modes
      attr.coordinate_transformation_mode = "asymmetric";
      attr.nearest_mode = "floor";
      if (nodeproto.input_size() > 1)
         scales_name = nodeproto.input(1);
   } else {
      // Resize(X, roi, scales, sizes). The roi is used only by tf_crop_and_resize, which is not supported
      if (nodeproto.input_size() < 3)
         throw std::runtime_error("SOFIE ONNX Parser Resize op is supported from opset 11");
      scales_name = nodeproto.input(2);
      if (nodeproto.input_size() > 3)
         sizes_name = nodeproto.input(3);
   }

   for (int i = 0; i < nodeproto.attribute_size(); i++) {
      const auto &attribute = nodeproto.attribute(i);
      const std::string &name = attribute.name();
      if (name == "mode")
         attr.mode = attribute.s();
      else if (name == "coordinate_transformation_mode")
         attr.coordinate_transformation_mode = attribute.s();
      else if (name == "nearest_mode")
         attr.nearest_mode = attribute.s();
      else if (name == "keep_aspect_ratio_policy")
         attr.keep_aspect_ratio_policy = attribute.s();
      else if (name == "antialias")
         attr.antialias = attribute.i();
      else if (name == "axes")
         attr.axes = {attribute.ints().begin(), attribute.ints().end()};
      else if (name == "scales")
         attr.scales = {attribute.floats().begin(), attribute.floats().end()};
      // the other attributes are used only by the modes which are not supported
   }

   const std::string output_name = nodeproto.output(0);
   std::unique_ptr<ROperator> op;
   switch (input_type) {
   case ETensorType::FLOAT:
      op.reset(new ROperator_Resize<float>(attr, input_name, scales_name, sizes_name, output_name));
      break;
   default:
      throw std::runtime_error("SOFIE - Unsupported - Operator Resize does not yet support input type " +
                               std::to_string(static_cast<int>(input_type)));
   }

   if (!parser.IsRegisteredTensorType(output_name))
      parser.RegisterTensorType(output_name, input_type);

   return op;
};

} // namespace SOFIE

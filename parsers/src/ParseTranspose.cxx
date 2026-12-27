#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/operators/ROperator_Transpose.hxx"
#include "onnx.hxx"
namespace SOFIE {

ParserFuncSignature ParseTranspose = [](RModelParser_ONNX &parser, const onnx::NodeProto &nodeproto) {
   ETensorType input_type;

   auto input_name = nodeproto.input(0);
   if (parser.IsRegisteredTensorType(input_name)) {
      input_type = parser.GetTensorType(input_name);
   } else {
      throw std::runtime_error("SOFIE ONNX Parser tranpose op has input tensor" + input_name +
                               " but its type is not yet registered");
   }


   std::string output_name = nodeproto.output(0);
   std::vector<int_t> attr_perm;

   if (nodeproto.attribute_size() == 1) {
      attr_perm.assign(nodeproto.attribute(0).ints().begin(), nodeproto.attribute(0).ints().end());
   }

   auto op = std::make_unique<ROperator_Transpose>(attr_perm, nodeproto.input(0), nodeproto.output(0));

   if (!parser.IsRegisteredTensorType(output_name)) {
      parser.RegisterTensorType(output_name, input_type);
   }

   return op;
};

ParserFuncSignature ParseDepthToSpace = [](RModelParser_ONNX &parser, const onnx::NodeProto &nodeproto) {
   auto input_name = nodeproto.input(0);
   if (!parser.IsRegisteredTensorType(input_name)) {
      throw std::runtime_error("SOFIE ONNX Parser DepthToSpace op has input tensor " + input_name +
                               " but its type is not yet registered");
   }

   bool has_blocksize = false;
   int64_t attr_blocksize = 0;
   std::string attr_mode = "DCR";
   for (int i = 0; i < nodeproto.attribute_size(); i++) {
      const auto &attribute = nodeproto.attribute(i);
      if (attribute.name() == "blocksize") {
         has_blocksize = true;
         attr_blocksize = attribute.i();
      } else if (attribute.name() == "mode") {
         attr_mode = attribute.s();
      }
   }
   if (!has_blocksize)
      throw std::runtime_error("SOFIE ONNX Parser DepthToSpace op has no blocksize attribute");
   if (attr_blocksize <= 0)
      throw std::runtime_error("SOFIE ONNX Parser DepthToSpace op has invalid blocksize " +
                               std::to_string(attr_blocksize) + ", it must be positive");
   if (attr_mode != "DCR" && attr_mode != "CRD")
      throw std::runtime_error("SOFIE ONNX Parser DepthToSpace op has invalid mode " + attr_mode +
                               ", it must be DCR or CRD");

   std::string output_name = nodeproto.output(0);
   auto op = std::make_unique<ROperator_Transpose>(attr_blocksize, attr_mode == "CRD", input_name, output_name);

   if (!parser.IsRegisteredTensorType(output_name)) {
      parser.RegisterTensorType(output_name, parser.GetTensorType(input_name));
   }

   return op;
};

} // namespace SOFIE


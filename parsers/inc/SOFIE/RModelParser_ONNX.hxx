#ifndef SOFIE_RMODELPARSER_ONNX
#define SOFIE_RMODELPARSER_ONNX

#include "SOFIE/RModel.hxx"

#include <memory>
#include <functional>
#include <unordered_map>
#include <unordered_set>

// forward declaration
namespace onnx {
class NodeProto;
class GraphProto;
class ModelProto;
} // namespace onnx


namespace SOFIE {

class RModelParser_ONNX;

using ParserFuncSignature =
   std::function<std::unique_ptr<ROperator>(RModelParser_ONNX & /*parser*/, const onnx::NodeProto & /*nodeproto*/)>;
using ParserFuseFuncSignature =
   std::function<std::unique_ptr<ROperator> (RModelParser_ONNX& /*parser*/, const onnx::NodeProto& /*firstnode*/, const onnx::NodeProto& /*secondnode*/)>;

inline ETensorType DenseLinearOutputTensorType(ETensorType inputType)
{
   return IsFP8TensorType(inputType) ? ETensorType::FLOAT : inputType;
}

class RModelParser_ONNX {
public:
   struct OperatorsMapImpl;

private:

   bool fVerbose = false;
   // Registered operators
   std::unique_ptr<OperatorsMapImpl> fOperatorsMapImpl;
   // Type of the tensors
   std::unordered_map<std::string, ETensorType> fTensorTypeMap;
   std::unordered_map<std::string, int> fOpsetVersionMap;
   // flag list of fused operators
   std::vector<bool> fFusedOperators;
   // Tensors whose ONNX type is FLOAT16. The type map records them as FLOAT, so every float
   // operator parser accepts them; the quantization workflow turns them into fp16 codes.
   std::unordered_set<std::string> fFloat16Tensors;

   // ONNX-exact fp16 rounding. Returns the (node, output) pairs whose ONNX type is FLOAT16 and
   // whose value an fp16 computation must round: ParseONNXGraph renames each such output y to
   // y_sofie_fp32 and adds Cast(y_sofie_fp32 -> y, to=FLOAT16) behind it.
   std::vector<std::pair<int, int>> Float16OutputsToRound(const onnx::GraphProto &graph) const;


public:
   // Register an ONNX operator in the standard/default ONNX domain
   void RegisterOperator(const std::string &name, ParserFuncSignature func);

   // Register an ONNX operator in an explicit domain. The standard ONNX domain is "".
   void RegisterOperator(const std::string &domain, const std::string &name, ParserFuncSignature func);

   // Check if the operator is registered in the standard/default ONNX domain
   bool IsRegisteredOperator(const std::string &name);

   // Check if the operator is registered in an explicit domain
   bool IsRegisteredOperator(const std::string &domain, const std::string &name);

   // List of registered operators (in alphabetical order)
   std::vector<std::string> GetRegisteredOperators();

   // Set the type of the tensor
   void RegisterTensorType(const std::string & /*name*/, ETensorType /*type*/);

   // Check if the type of the tensor is registered
   bool IsRegisteredTensorType(const std::string & /*name*/);

   // True when the tensor's ONNX type is FLOAT16 (registered as FLOAT, see fFloat16Tensors)
   bool IsFloat16Tensor(const std::string &name) const;

   // check verbosity
   bool Verbose() const {
      return fVerbose;
   }

   // Get the type of the tensor
   ETensorType GetTensorType(const std::string &name);

   // Get imported ONNX opset version for a domain. Returns -1 if absent.
   int GetOpsetVersion(const std::string &domain) const;

   // Parse the index'th node from the ONNX graph
   std::unique_ptr<ROperator> ParseOperator(const size_t /*index*/, const onnx::GraphProto & /*graphproto*/,
                                            const std::vector<size_t> & /*nodes*/, const std::vector<int> & /* children */);

   // check a graph for missing operators
   void CheckGraph(const onnx::GraphProto & g, int & level, std::map<std::string, int> & missingOperators);

   // parse the ONNX graph
   void ParseONNXGraph(RModel & model, const onnx::GraphProto & g, std::string  name = "");

   std::unique_ptr<onnx::ModelProto> LoadModel(std::string filename);

public:

   RModelParser_ONNX() noexcept;

   RModel Parse(std::string filename, bool verbose = false);

   // check the model for missing operators - return false in case some operator implementation is missing
   bool CheckModel(std::string filename, bool verbose = false);

   ~RModelParser_ONNX();
};

} // namespace SOFIE


#endif // SOFIE_RMODELPARSER_ONNX

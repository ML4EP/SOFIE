#include "SOFIE/RModelParser_ONNX.hxx"
#ifdef SOFIE_WITH_QUANTIZATION
#include "SOFIE/quantization/integration/RQuantization_Workflow.hxx"
#endif
#include "onnx_proto3.pb.h"

#include <stdexcept>
#include <string>
#include <memory>
#include <cassert>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include "SOFIE/SOFIE_common.hxx"


namespace SOFIE {

// Declaration of operators
// Unary operators
extern ParserFuncSignature ParseSqrt;
extern ParserFuncSignature ParseReciprocal;
extern ParserFuncSignature ParseNeg;
extern ParserFuncSignature ParseExp;
extern ParserFuncSignature ParseLog;
extern ParserFuncSignature ParseSin;
extern ParserFuncSignature ParseCos;
extern ParserFuncSignature ParseAbs;
extern ParserFuncSignature ParseSoftplus;
extern ParserFuncSignature ParseAtan;
extern ParserFuncSignature ParseFloor;

// Binary operators
extern ParserFuncSignature ParseAdd;
extern ParserFuncSignature ParseSub;
extern ParserFuncSignature ParseMul;
extern ParserFuncSignature ParseDiv;
extern ParserFuncSignature ParsePow;
// Nary operators
extern ParserFuncSignature ParseMax;
extern ParserFuncSignature ParseMin;
extern ParserFuncSignature ParseMean;
extern ParserFuncSignature ParseSum;
//Comparision Operators
extern ParserFuncSignature ParseEq;
extern ParserFuncSignature ParseLess;
extern ParserFuncSignature ParseLessEq;
extern ParserFuncSignature ParseGreater;
extern ParserFuncSignature ParseGreaterEq;
//Is Operators
extern ParserFuncSignature ParseIsInf;
extern ParserFuncSignature ParseIsNaN;
extern ParserFuncSignature ParseNot;
extern ParserFuncSignature ParseClip;
// Reduce operators
extern ParserFuncSignature ParseReduceMean;
extern ParserFuncSignature ParseReduceSum;
extern ParserFuncSignature ParseReduceSumSquare;
extern ParserFuncSignature ParseReduceProd;
extern ParserFuncSignature ParseReduceL2;
extern ParserFuncSignature ParseReduceMax;
// Others
extern ParserFuncSignature ParseBatchNormalization;
extern ParserFuncSignature ParseConstant;
extern ParserFuncSignature ParseTranspose;
extern ParserFuncSignature ParseRelu;
extern ParserFuncSignature ParseTanh;
extern ParserFuncSignature ParseConv;
extern ParserFuncSignature ParseConvTranspose;
extern ParserFuncSignature ParseLeakyRelu;
extern ParserFuncSignature ParseSelu;
extern ParserFuncSignature ParseSigmoid;
extern ParserFuncSignature ParseGemm;
#ifdef SOFIE_WITH_QUANTIZATION
extern ParserFuncSignature ParseQONNXQuant;
extern ParserFuncSignature ParseQuantizeLinear;
extern ParserFuncSignature ParseDequantizeLinear;
#else
// Built with SOFIE_WITH_QUANTIZATION=OFF: the quantization operators are still named, so a
// quantized model fails with the reason instead of an unknown operator.
static ParserFuncSignature ParseQuantizationUnavailable =
   [](RModelParser_ONNX &, const onnx::NodeProto &nodeproto) -> std::unique_ptr<ROperator> {
   throw std::runtime_error("SOFIE ONNX operator " + nodeproto.op_type() +
                            " needs quantization support, but SOFIE was built with "
                            "SOFIE_WITH_QUANTIZATION=OFF");
};
static ParserFuncSignature &ParseQONNXQuant = ParseQuantizationUnavailable;
static ParserFuncSignature &ParseQuantizeLinear = ParseQuantizationUnavailable;
static ParserFuncSignature &ParseDequantizeLinear = ParseQuantizationUnavailable;
#endif
extern ParserFuncSignature ParseRNN;
extern ParserFuncSignature ParseLSTM;
extern ParserFuncSignature ParsePool;
extern ParserFuncSignature ParseReshape;
extern ParserFuncSignature ParseSlice;
extern ParserFuncSignature ParseGRU;
extern ParserFuncSignature ParseIdentity;
extern ParserFuncSignature ParseSoftmax;
extern ParserFuncSignature ParseConcat;
extern ParserFuncSignature ParseCast;
extern ParserFuncSignature ParseExpand;
extern ParserFuncSignature ParseShape;
extern ParserFuncSignature ParseMatMul;
extern ParserFuncSignature ParseLayerNormalization;
extern ParserFuncSignature ParseGather;
extern ParserFuncSignature ParseGatherND;
extern ParserFuncSignature ParseErf;
extern ParserFuncSignature ParseElu;
extern ParserFuncSignature ParseEyeLike;
extern ParserFuncSignature ParseRange;
extern ParserFuncSignature ParseTopK;
extern ParserFuncSignature ParseTile;
extern ParserFuncSignature ParseSplit;
extern ParserFuncSignature ParseIf;
extern ParserFuncSignature ParsePad;
extern ParserFuncSignature ParseWhere;
extern ParserFuncSignature ParseEinsum;
extern ParserFuncSignature ParseRandom;
extern ParserFuncSignature ParseScatterElements;
extern ParserFuncSignature ParseScatterND;
extern ParserFuncSignature ParseTrilu;
extern ParserFuncSignature ParseAnd;
extern ParserFuncSignature ParseOr;
extern ParserFuncSignature ParseXor;
extern ParserFuncSignature ParseBitwiseAnd;
extern ParserFuncSignature ParseBitwiseOr;
extern ParserFuncSignature ParseBitwiseXor;
extern ParserFuncSignature ParseBitwiseNot;
extern ParserFuncSignature ParseRMSNorm;
extern ParserFuncSignature ParseGroupNorm;
extern ParserFuncSignature ParseCumSum;
extern ParserFuncSignature ParseSDPA;
extern ParserFuncSignature ParseMambaScan;
extern ParserFuncSignature ParseRWKVWKV6;
extern ParserFuncSignature ParseGriffinRGLRU;
// Declaration of fused operators
extern ParserFuseFuncSignature ParseFuseConvAdd;
extern ParserFuseFuncSignature ParseFuseGemmRelu;
extern ParserFuseFuncSignature ParseFuseBatchnormRelu;
extern ParserFuseFuncSignature ParseFuseConvTransposeAdd;
extern ParserFuseFuncSignature ParseFuseMatMulAdd;

namespace {

std::string NormalizeONNXDomain(const std::string &domain)
{
   // ONNX's default operator set is normally encoded with an empty domain.
   // Just treat the explicit ai.onnx spelling as the same standard domain if it appears.
   return (domain.empty() || domain == "ai.onnx") ? std::string{} : domain;
}

std::string FormatQualifiedOperatorName(const std::string &domain, const std::string &opType)
{
   const std::string normalizedDomain = NormalizeONNXDomain(domain);
   return normalizedDomain.empty() ? opType : normalizedDomain + "::" + opType;
}

void PopulateOpsetVersionMap(const onnx::ModelProto &model, std::unordered_map<std::string, int> &opsetVersionMap)
{
   opsetVersionMap.clear();
   for (int i = 0; i < model.opset_import_size(); ++i) {
      const auto &opset = model.opset_import(i);
      opsetVersionMap[NormalizeONNXDomain(opset.domain())] = static_cast<int>(opset.version());
   }
}

} // namespace

// Definition of  RModelParser_ONNX::OperatorsMap
struct RModelParser_ONNX::OperatorsMapImpl {
   struct OperatorKey {
      std::string fDomain;
      std::string fOpType;

      bool operator==(const OperatorKey &other) const
      {
         return fDomain == other.fDomain && fOpType == other.fOpType;
      }
   };

   struct OperatorKeyHash {
      std::size_t operator()(const OperatorKey &key) const
      {
         const std::size_t h1 = std::hash<std::string>{}(key.fDomain);
         const std::size_t h2 = std::hash<std::string>{}(key.fOpType);
         return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
      }
   };

   static OperatorKey MakeKey(const std::string &domain, const std::string &opType)
   {
      return {NormalizeONNXDomain(domain), opType};
   }

   // Registered operators keyed by ONNX domain and operator type.
   std::unordered_map<OperatorKey, ParserFuncSignature, OperatorKeyHash> fOperatorsMap;
};

// helper function to get initialized tensor data
template<typename T>
struct ExtractDataFromTP {
};
// trait function to extract data from TensorProto
template<>
struct ExtractDataFromTP<float> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      tensor->mutable_float_data()->ExtractSubrange(0, tensor->float_data_size(),
                                                            static_cast<float *>(data));
   }
};
template<>
struct ExtractDataFromTP<double> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      tensor->mutable_double_data()->ExtractSubrange(0, tensor->double_data_size(),
                                                            static_cast<double *>(data));
   }
};
template<>
struct ExtractDataFromTP<int32_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      tensor->mutable_int32_data()->ExtractSubrange(0, tensor->int32_data_size(),
                                                            static_cast<int32_t *>(data));
   }
};
template<>
struct ExtractDataFromTP<int8_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      auto *out = static_cast<int8_t *>(data);
      for (int i = 0; i < tensor->int32_data_size(); ++i)
         out[i] = static_cast<int8_t>(tensor->int32_data(i));
   }
};
template<>
struct ExtractDataFromTP<uint8_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      auto *out = static_cast<uint8_t *>(data);
      for (int i = 0; i < tensor->int32_data_size(); ++i)
         out[i] = static_cast<uint8_t>(tensor->int32_data(i));
   }
};
template<>
struct ExtractDataFromTP<int16_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      auto *out = static_cast<int16_t *>(data);
      for (int i = 0; i < tensor->int32_data_size(); ++i)
         out[i] = static_cast<int16_t>(tensor->int32_data(i));
   }
};
template<>
struct ExtractDataFromTP<uint16_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      auto *out = static_cast<uint16_t *>(data);
      for (int i = 0; i < tensor->int32_data_size(); ++i)
         out[i] = static_cast<uint16_t>(tensor->int32_data(i));
   }
};
template<>
struct ExtractDataFromTP<uint32_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      auto *out = static_cast<uint32_t *>(data);
      for (int i = 0; i < tensor->uint64_data_size(); ++i)
         out[i] = static_cast<uint32_t>(tensor->uint64_data(i));
   }
};
template<>
struct ExtractDataFromTP<int64_t> {
   static void Copy(onnx::TensorProto * tensor, void * data) {
      tensor->mutable_int64_data()->ExtractSubrange(0, tensor->int64_data_size(),
                                                            static_cast<int64_t *>(data));
   }
};
// Reverse the bytes of a trivially-copyable value (used on big-endian hosts).
// ONNX raw_data is always stored in little-endian order.
template <typename T>
static T bswap_value(T value) noexcept {
   static_assert(std::is_trivially_copyable_v<T>);
   std::array<char, sizeof(T)> bytes;
   std::memcpy(bytes.data(), &value, sizeof(T));
   std::reverse(bytes.begin(), bytes.end());
   T result;
   std::memcpy(&result, bytes.data(), sizeof(T));
   return result;
}

template<typename T>
std::shared_ptr<void> GetInitializedTensorData(onnx::TensorProto * tensorproto, size_t length) {
   std::cout<<"Getting Initialized Tensor data for tensor " << tensorproto->name() << " of type " << tensorproto->data_type() << " and length " << length << std::endl;
   std::shared_ptr<void> data(malloc(length * sizeof(T)), free);

   if (!tensorproto->raw_data().empty()) {
      std::memcpy(data.get(), tensorproto->raw_data().c_str(), length * sizeof(T));
      if constexpr (std::endian::native != std::endian::little) {
         T *ptr = static_cast<T *>(data.get());
         for (std::size_t k = 0; k < length; ++k)
            ptr[k] = bswap_value(ptr[k]);
      }
   } else {
      ExtractDataFromTP<T>::Copy(tensorproto, data.get());
   }
   return data;
}

// Constructor of the parser
RModelParser_ONNX::RModelParser_ONNX() noexcept : fOperatorsMapImpl(std::make_unique<OperatorsMapImpl>()) {
   // Register operators
   // Unary operators
   RegisterOperator("Sqrt", ParseSqrt);
   RegisterOperator("Reciprocal", ParseReciprocal);
   RegisterOperator("Neg", ParseNeg);
   RegisterOperator("Exp", ParseExp);
   RegisterOperator("Log", ParseLog);
   RegisterOperator("Sin", ParseSin);
   RegisterOperator("Cos", ParseCos);
   RegisterOperator("Abs", ParseAbs);
   RegisterOperator("Softplus", ParseSoftplus);
   RegisterOperator("Atan", ParseAtan);
   RegisterOperator("Floor", ParseFloor);
   
   // Binary operators
   RegisterOperator("Add", ParseAdd);
   RegisterOperator("Sub", ParseSub);
   RegisterOperator("Mul", ParseMul);
   RegisterOperator("Div", ParseDiv);
   RegisterOperator("Pow", ParsePow);
   // Nary operators
   RegisterOperator("Max", ParseMax);
   RegisterOperator("Min", ParseMin);
   RegisterOperator("Mean", ParseMean);
   RegisterOperator("Sum", ParseSum);
   //Comparision Operators
   RegisterOperator("Equal", ParseEq);
   RegisterOperator("Less", ParseLess);
   RegisterOperator("LessOrEqual", ParseLessEq);
   RegisterOperator("Greater", ParseGreater);
   RegisterOperator("GreaterOrEqual", ParseGreaterEq);
   // Is / Not operators
   RegisterOperator("IsInf", ParseIsInf);
   RegisterOperator("IsNaN", ParseIsNaN);
   RegisterOperator("Not", ParseNot);
   RegisterOperator("Clip", ParseClip);
   // Reduce operators
   RegisterOperator("ReduceMean", ParseReduceMean);
   RegisterOperator("ReduceSum", ParseReduceSum);
   RegisterOperator("ReduceSumSquare", ParseReduceSumSquare);
   RegisterOperator("ReduceProd", ParseReduceProd);
   RegisterOperator("ReduceL2", ParseReduceL2);
   RegisterOperator("ReduceMax", ParseReduceMax);
   // Others
   RegisterOperator("BatchNormalization", ParseBatchNormalization);
   RegisterOperator("Constant", ParseConstant);
   RegisterOperator("ConstantOfShape", ParseConstant);
   RegisterOperator("Cast", ParseCast);
   RegisterOperator("Concat", ParseConcat);
   RegisterOperator("Conv", ParseConv);
   RegisterOperator("ConvTranspose", ParseConvTranspose);
   RegisterOperator("Gemm", ParseGemm);
   RegisterOperator("QuantizeLinear", ParseQuantizeLinear);
   RegisterOperator("DequantizeLinear", ParseDequantizeLinear);
   RegisterOperator("qonnx.custom_op.general", "Quant", ParseQONNXQuant);
   RegisterOperator("GRU", ParseGRU);
   RegisterOperator("Identity", ParseIdentity);
   RegisterOperator("LeakyRelu", ParseLeakyRelu);
   RegisterOperator("LSTM", ParseLSTM);
   RegisterOperator("AveragePool", ParsePool);
   RegisterOperator("GlobalAveragePool", ParsePool);
   RegisterOperator("MaxPool", ParsePool);
   RegisterOperator("Relu", ParseRelu);
   RegisterOperator("Reshape", ParseReshape);
   RegisterOperator("Flatten", ParseReshape);
   RegisterOperator("Squeeze", ParseReshape);
   RegisterOperator("Unsqueeze", ParseReshape);
   RegisterOperator("RNN", ParseRNN);
   RegisterOperator("Selu", ParseSelu);
   RegisterOperator("Shape", ParseShape);
   RegisterOperator("Sigmoid", ParseSigmoid);
   RegisterOperator("Slice", ParseSlice);
   RegisterOperator("Softmax", ParseSoftmax);
   RegisterOperator("Tanh", ParseTanh);
   RegisterOperator("Transpose", ParseTranspose);
   RegisterOperator("MatMul", ParseMatMul);
   RegisterOperator("LayerNormalization", ParseLayerNormalization);
   RegisterOperator("Expand", ParseExpand);
   RegisterOperator("Gather", ParseGather);
   RegisterOperator("GatherND", ParseGatherND);
   RegisterOperator("Erf", ParseErf);
   RegisterOperator("Elu", ParseElu);
   RegisterOperator("EyeLike", ParseEyeLike);
   RegisterOperator("Range", ParseRange);
   RegisterOperator("TopK", ParseTopK);
   RegisterOperator("Tile", ParseTile);
   RegisterOperator("Split", ParseSplit);
   RegisterOperator("If", ParseIf);
   RegisterOperator("Pad", ParsePad);
   RegisterOperator("Where", ParseWhere);
   RegisterOperator("Einsum", ParseEinsum);
   RegisterOperator("RandomNormal", ParseRandom);
   RegisterOperator("RandomNormalLike", ParseRandom);
   RegisterOperator("RandomUniform", ParseRandom);
   RegisterOperator("RandomUniformLike", ParseRandom);
   RegisterOperator("ScatterElements", ParseScatterElements);
   RegisterOperator("ScatterND", ParseScatterND);
   RegisterOperator("Trilu", ParseTrilu);
   // Logical operators
   RegisterOperator("And", ParseAnd);
   RegisterOperator("Or", ParseOr);
   RegisterOperator("Xor", ParseXor);
   // Bitwise operators
   RegisterOperator("BitwiseAnd", ParseBitwiseAnd);
   RegisterOperator("BitwiseOr", ParseBitwiseOr);
   RegisterOperator("BitwiseXor", ParseBitwiseXor);
   RegisterOperator("BitwiseNot", ParseBitwiseNot);

   RegisterOperator("RMSNorm", ParseRMSNorm);
   RegisterOperator("GroupNormalization", ParseGroupNorm);
   RegisterOperator("CumSum", ParseCumSum);
   RegisterOperator("ScaledDotProductAttention", ParseSDPA);
   // The recurrent-scan operators are custom ops living in the com.sofie domain.
   RegisterOperator("com.sofie", "MambaScan", ParseMambaScan);
   RegisterOperator("com.sofie", "RWKV_WKV6", ParseRWKVWKV6);
   RegisterOperator("com.sofie", "GriffinRGLRU", ParseGriffinRGLRU);
}

// Destructor of the parser
RModelParser_ONNX::~RModelParser_ONNX() = default;

void RModelParser_ONNX::RegisterOperator(const std::string &name, ParserFuncSignature func)
{
   RegisterOperator("", name, std::move(func));
}

void RModelParser_ONNX::RegisterOperator(const std::string &domain, const std::string &name, ParserFuncSignature func)
{
   fOperatorsMapImpl->fOperatorsMap[RModelParser_ONNX::OperatorsMapImpl::MakeKey(domain, name)] = std::move(func);
}

bool RModelParser_ONNX::IsRegisteredOperator(const std::string &name)
{
   return IsRegisteredOperator("", name);
}

bool RModelParser_ONNX::IsRegisteredOperator(const std::string &domain, const std::string &name)
{
   return fOperatorsMapImpl->fOperatorsMap.find(RModelParser_ONNX::OperatorsMapImpl::MakeKey(domain, name)) !=
          fOperatorsMapImpl->fOperatorsMap.end();
}

std::vector<std::string> RModelParser_ONNX::GetRegisteredOperators()
{
   std::vector<std::string> ops;
   ops.reserve(fOperatorsMapImpl->fOperatorsMap.size());
   for (auto &it : fOperatorsMapImpl->fOperatorsMap) {
      ops.emplace_back(FormatQualifiedOperatorName(it.first.fDomain, it.first.fOpType));
   }
   // return sorted list in alphabetical order
   std::sort(ops.begin(), ops.end());
   return ops;
}

void RModelParser_ONNX::RegisterTensorType(const std::string &name, ETensorType type)
{
   fTensorTypeMap[UTILITY::Clean_name(name)] = type;
}

std::vector<std::pair<int, int>> RModelParser_ONNX::LowPrecisionOutputsToRound(const onnx::GraphProto &graph, ETensorType type) const
{
   const int kType = static_cast<int>(type);
   std::unordered_set<std::string> lowPrecision;
   for (const auto &input : graph.input())
      if (input.type().tensor_type().elem_type() == kType)
         lowPrecision.insert(input.name());
   for (const auto &initializer : graph.initializer())
      if (initializer.data_type() == kType)
         lowPrecision.insert(initializer.name());
   // A subgraph also reads low-precision tensors of its enclosing graphs, registered in the type map.
   auto registeredLowPrecision = [&](const std::string &name) {
      const auto it = fTensorTypeMap.find(UTILITY::Clean_name(name));
      return it != fTensorTypeMap.end() && it->second == type;
   };
   auto isLowPrecision = [&](const std::string &name) {
      return !name.empty() && (lowPrecision.count(name) != 0 || registeredLowPrecision(name));
   };
   const bool anyRegisteredLowPrecision = std::any_of(fTensorTypeMap.begin(), fTensorTypeMap.end(),
                                              [type](const auto &entry) { return entry.second == type; });
   if (lowPrecision.empty() && !anyRegisteredLowPrecision) {
      bool castsToLowPrecision = false;
      for (const auto &node : graph.node())
         for (const auto &attribute : node.attribute())
            castsToLowPrecision |= node.op_type() == "Cast" && attribute.name() == "to" && attribute.i() == kType;
      if (!castsToLowPrecision)
         return {};
   }

   // Operators whose outputs are not of the input element type T.
   static const std::unordered_set<std::string> kNonFloatOutputs{
      "Shape", "Size", "ArgMax", "ArgMin", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Not",
      "And", "Or", "Xor", "IsNaN", "IsInf", "QuantizeLinear", "DynamicQuantizeLinear", "NonZero",
      "NonMaxSuppression"};
   // Data movement the quantization workflow carries lowPrecision codes through unchanged, so their
   // results keep the input's lowPrecision grid. Every other low-precision result gets a Cast, including exact
   // ones such as Relu or Max: rounding them again changes nothing, and the Cast gives their
   // readers lowPrecision codes (an lowPrecision GEMM after a Relu, for example).
   static const std::unordered_set<std::string> kMovesLowPrecisionCodes{"Reshape", "Transpose", "Squeeze", "Unsqueeze",
                                                                "Flatten"};
   auto isFloatOutput = [](const std::string &op, int output) {
      // TopK indices, MaxPool indices and the Dropout mask are integer / bool outputs.
      return output == 0 || (op != "TopK" && op != "MaxPool" && op != "Dropout");
   };

   // A node is classified once every input it reads from this graph's nodes is classified; ONNX
   // requires topological order, but the repeated sweep does not rely on it.
   std::unordered_set<std::string> produced, classified;
   for (const auto &node : graph.node())
      for (const auto &output : node.output())
         produced.insert(output);
   auto ready = [&](const onnx::NodeProto &node) {
      for (const auto &input : node.input())
         if (!input.empty() && produced.count(input) != 0 && classified.count(input) == 0)
            return false;
      return true;
   };

   // A low-precision graph output always ends in a Cast, even behind an exact operator: the quantization
   // workflow delivers that Cast's lowPrecision codes as the output, keeping its declared type.
   std::unordered_set<std::string> graphOutputs;
   for (const auto &output : graph.output())
      graphOutputs.insert(output.name());

   // A MatMul read only by an Add of a constant bias (every dim 1 but the last) is not rounded:
   // the parser then fuses the pair into one Gemm whose result is rounded once, as ONNX Runtime
   // computes it, instead of rounding the product and again the sum.
   std::unordered_map<std::string, int> readers;
   for (const auto &node : graph.node())
      for (const auto &input : node.input())
         ++readers[input];
   std::unordered_set<std::string> biasConstants;
   for (const auto &initializer : graph.initializer()) {
      bool rowVector = initializer.dims_size() > 0;
      for (int d = 0; d + 1 < initializer.dims_size(); ++d)
         rowVector &= initializer.dims(d) == 1;
      if (rowVector)
         biasConstants.insert(initializer.name());
   }
   std::unordered_set<std::string> biasedProducts;
   for (const auto &node : graph.node()) {
      if (node.op_type() != "Add" || node.input_size() != 2)
         continue;
      for (int i = 0; i < 2; ++i)
         if (biasConstants.count(node.input(1 - i)) != 0)
            biasedProducts.insert(node.input(i));
   }
   auto fusesIntoGemm = [&](const onnx::NodeProto &node, const std::string &output) {
      return node.op_type() == "MatMul" && biasedProducts.count(output) != 0 && readers[output] == 1 &&
             graphOutputs.count(output) == 0;
   };

   // A GEMM result read only by an Add of a runtime tensor, a residual, is not rounded either: the
   // quantization workflow adds the residual in the GEMM epilogue and rounds the sum once (with a
   // bias, cuBLASLt rounds the sum with the residual, then adds the bias and rounds again). A GEMM
   // result is a bias-free MatMul (the parser fuses it and the Add into one Gemm with the residual
   // as C), a Gemm node, or the bias Add of a MatMul that fuses into one. The residual must not
   // itself be such a result, so that only one operand of the Add skips its rounding.
   std::unordered_set<std::string> initializers;
   for (const auto &initializer : graph.initializer())
      initializers.insert(initializer.name());
   std::unordered_set<std::string> gemmResults;
   for (const auto &node : graph.node()) {
      if (node.output_size() == 0)
         continue;
      const auto &output = node.output(0);
      if (node.op_type() == "Gemm" || (node.op_type() == "MatMul" && !fusesIntoGemm(node, output)))
         gemmResults.insert(output);
      if (node.op_type() == "Add")
         for (const auto &other : graph.node())
            if (other.op_type() == "MatMul" && other.output_size() > 0 && fusesIntoGemm(other, other.output(0)) &&
                std::find(node.input().begin(), node.input().end(), other.output(0)) != node.input().end())
               gemmResults.insert(output);
   }
   std::unordered_set<std::string> residualSums;
   for (const auto &node : graph.node()) {
      if (node.op_type() != "Add" || node.input_size() != 2 || node.input(0) == node.input(1))
         continue;
      for (int i = 0; i < 2; ++i) {
         const auto &product = node.input(i), &residual = node.input(1 - i);
         if (gemmResults.count(product) != 0 && gemmResults.count(residual) == 0 &&
             initializers.count(residual) == 0)
            residualSums.insert(product);
      }
   }
   auto addsResidual = [&](const std::string &output) {
      return residualSums.count(output) != 0 && readers[output] == 1 && graphOutputs.count(output) == 0;
   };

   std::vector<std::pair<int, int>> toRound;
   std::vector<bool> visited(graph.node_size(), false);
   for (bool progressed = true; progressed;) {
      progressed = false;
      for (int n = 0; n < graph.node_size(); ++n) {
         const auto &node = graph.node(n);
         if (visited[n] || !ready(node))
            continue;
         visited[n] = progressed = true;
         for (const auto &output : node.output())
            classified.insert(output);
         const std::string &op = node.op_type();
         if (op == "Cast") {
            for (const auto &attribute : node.attribute())
               if (attribute.name() == "to" && attribute.i() == kType)
                  lowPrecision.insert(node.output(0));
            continue;
         }
         if (op == "CastLike") {
            if (node.input_size() > 1 && isLowPrecision(node.input(1)))
               lowPrecision.insert(node.output(0));
            continue;
         }
         bool readsLowPrecision = false;
         for (const auto &input : node.input())
            readsLowPrecision |= isLowPrecision(input);
         if (!readsLowPrecision || kNonFloatOutputs.count(op) != 0)
            continue;
         for (int o = 0; o < node.output_size(); ++o) {
            const std::string &output = node.output(o);
            if (output.empty() || !isFloatOutput(op, o))
               continue;
            lowPrecision.insert(output);
            // An output already renamed by a previous rewrite has its Cast behind it.
            const bool rounded = output.size() > 11 && output.compare(output.size() - 11, 11, "_sofie_fp32") == 0;
            if (!rounded && !fusesIntoGemm(node, output) && !addsResidual(output) &&
                (kMovesLowPrecisionCodes.count(op) == 0 || graphOutputs.count(output) != 0))
               toRound.emplace_back(n, o);
         }
      }
   }
   return toRound;
}

bool RModelParser_ONNX::IsRegisteredTensorType(const std::string &name)
{
   return fTensorTypeMap.find(UTILITY::Clean_name(name)) != fTensorTypeMap.end();
}

ETensorType RModelParser_ONNX::GetTensorType(const std::string &name)
{
   return fTensorTypeMap[UTILITY::Clean_name(name)];
}

int RModelParser_ONNX::GetOpsetVersion(const std::string &domain) const
{
   auto it = fOpsetVersionMap.find(NormalizeONNXDomain(domain));
   return it == fOpsetVersionMap.end() ? -1 : it->second;
}

// Parse an operator
std::unique_ptr<ROperator>
RModelParser_ONNX::ParseOperator(const size_t i, const onnx::GraphProto &graphproto, const std::vector<size_t> &nodes, const std::vector<int> & children)
{
   if (i >= nodes.size())
      throw std::runtime_error("TMVA::SOFIE - Error in parsing ordered operators " + std::to_string(i) + " is >=  " + std::to_string(nodes.size()));
   int idx = nodes[i];
   const auto &nodeproto = graphproto.node(idx);
   const std::string op_type = nodeproto.op_type();
   const std::string op_domain = NormalizeONNXDomain(nodeproto.domain());
   if (fVerbose)
      std::cout << "Parsing operator " << FormatQualifiedOperatorName(op_domain, op_type) << std::endl;

   // skip already fused operators
   if (fFusedOperators[idx]) return nullptr;

   // Enforce homogeneous BFLOAT16 operands on ops whose individual parsers only inspect input(0)
   // (ParseBasicBinary already enforces type equality across its operands).
   if (op_domain.empty() && (op_type == "MatMul" || op_type == "Gemm" || op_type == "Conv")) {
      bool hasBf16 = false;
      for (const auto &input : nodeproto.input())
         hasBf16 |= IsRegisteredTensorType(input) && GetTensorType(input) == ETensorType::BFLOAT16;
      if (hasBf16) {
         for (const auto &input : nodeproto.input())
            if (!input.empty() && IsRegisteredTensorType(input) && GetTensorType(input) != ETensorType::BFLOAT16)
               throw std::runtime_error("SOFIE " + op_type + " has incompatible BFLOAT16 operand types");
      }
   }

   // try to fuse with following operator in case it is not last one.
   // Parser fusions are defined only for standard ONNX operators.
   if (op_domain.empty() && children.size() == 1) {
      int idx2 = children.front();
      if (op_type == "MatMul") {
        // Fuse MatMul and Add
         if (idx2 < graphproto.node_size() && graphproto.node(idx2).op_type() == "Add") {
            const auto &addnode = graphproto.node(idx2);
            const bool matmulBf16 =
               IsRegisteredTensorType(nodeproto.input(0)) && GetTensorType(nodeproto.input(0)) == ETensorType::BFLOAT16;
            for (const auto &input : addnode.input()) {
               if (input == nodeproto.output(0) || input.empty() || !IsRegisteredTensorType(input))
                  continue;
               const bool biasBf16 = GetTensorType(input) == ETensorType::BFLOAT16;
               if (matmulBf16 != biasBf16)
                  throw std::runtime_error("SOFIE MatMul+Add has incompatible BFLOAT16 operand types");
            }
            fFusedOperators[idx2] = true;
            return ParseFuseMatMulAdd(*this, graphproto.node(idx), addnode);
         }
         else {
            return ParseMatMul(*this, graphproto.node(idx));
         }
      } else if (nodeproto.op_type() == "Conv" || nodeproto.op_type() == "ConvTranspose") {
      // Fuse Conv or ConvTranspose without bias and Add
         if (idx2 < graphproto.node_size() && graphproto.node(idx2).op_type() == "Add") {
            if (nodeproto.op_type() == "Conv") {
               fFusedOperators[idx2] = true;
               return ParseFuseConvAdd(*this, graphproto.node(idx), graphproto.node(idx2));
            } else {
               fFusedOperators[idx2] = true;
               return ParseFuseConvTransposeAdd(*this, graphproto.node(idx), graphproto.node(idx2));
            }
         }
      } else if (nodeproto.op_type() == "Gemm") {
         // Fuse Gemm with activation operators
         if (idx2 < graphproto.node_size() && graphproto.node(idx2).op_type() == "Relu") {
            fFusedOperators[idx2] = true;
            return ParseFuseGemmRelu(*this, graphproto.node(idx), graphproto.node(idx2));
         }
      } else if (nodeproto.op_type() == "BatchNormalization") {
         if (idx2 < graphproto.node_size() && graphproto.node(idx2).op_type() == "Relu") {
            fFusedOperators[idx2] = true;
            return ParseFuseBatchnormRelu(*this, graphproto.node(idx), graphproto.node(idx2));
         }
      }
   }



   const auto op_key = RModelParser_ONNX::OperatorsMapImpl::MakeKey(op_domain, op_type);
   auto it = fOperatorsMapImpl->fOperatorsMap.find(op_key);
   if (it == fOperatorsMapImpl->fOperatorsMap.end()) {
      const std::string qualifiedName = FormatQualifiedOperatorName(op_domain, op_type);
      std::cout << "operator " << qualifiedName << " is not supported" << std::endl;
      throw std::runtime_error("TMVA::SOFIE Operator type " + qualifiedName + " is not yet supported");
   }
   if (fVerbose) {
      std::cout << "\tCreating operator " << FormatQualifiedOperatorName(op_domain, op_type) << std::endl;
   }
   return it->second(*this, nodeproto);
}

// Parse a model
RModel RModelParser_ONNX::Parse(std::string filename, bool verbose)
{
   fVerbose = verbose;

#ifdef SOFIE_WITH_QUANTIZATION
   // A no-op once the library's static registrar has run; the call itself keeps the linker
   // (--as-needed) from dropping SOFIE_quantization, without which the registrar never runs.
   InstallQuantizationWorkflow();
#endif

   fTensorTypeMap.clear();
   fOpsetVersionMap.clear();

   auto model = LoadModel(filename);
   if (!model)
      throw std::runtime_error("TMVA::SOFIE - Failed to load onnx file " + filename);

   PopulateOpsetVersionMap(*model, fOpsetVersionMap);

   const onnx::GraphProto &graph = model->graph(); // not a memory leak. model freed automatically at the end.


   std::time_t ttime = std::time(0);
   std::tm *gmt_time = std::gmtime(&ttime);
   std::string parsetime(std::asctime(gmt_time));

   // get name of model (filename without directory name)
   char sep = '/';
#ifdef _WIN32
   sep = '\\';
#endif
   size_t isep = filename.rfind(sep, filename.length());
   std::string filename_nodir = filename;
   if (isep != std::string::npos) {
      filename_nodir = (filename.substr(isep + 1, filename.length() - isep));
   }

   RModel rmodel(filename_nodir, parsetime);
   ParseONNXGraph(rmodel, graph, filename_nodir);
   return rmodel;
}

std::unique_ptr<onnx::ModelProto> RModelParser_ONNX::LoadModel(std::string filename) {

   GOOGLE_PROTOBUF_VERIFY_VERSION;
   auto model = std::make_unique<onnx::ModelProto>();

   std::fstream input(filename, std::ios::in | std::ios::binary);
   if (!model->ParseFromIstream(&input)) {
      std::cerr << "TMVA::SOFIE - Failed to open onnx file " <<  filename << std::endl;
      return std::unique_ptr<onnx::ModelProto>();
   }

   // ONNX version is ir_version()  - model_version() returns 0
   if (fVerbose) {
      std::cout << "ONNX Version " << model->ir_version() << std::endl;
   }
   google::protobuf::ShutdownProtobufLibrary();
   return model;

}

void RModelParser_ONNX::CheckGraph(const onnx::GraphProto & graph, int & level, std::map<std::string, int> & missingOperators) {
   if (fVerbose)
      std::cout << "\n" << graph.name() << " Graph operator list\n";
   for (int i = 0; i < graph.node_size(); i++) {
      const auto & node = graph.node(i);
      const std::string opType =  node.op_type();
      const std::string opDomain = NormalizeONNXDomain(node.domain());
      const std::string qualifiedName = FormatQualifiedOperatorName(opDomain, opType);
      if (fVerbose) {
         std::cout << "\tOperator " << i << " : " << qualifiedName << " (" << node.name() << "), " << graph.node(i).input_size()
                      << " inputs : {";
            for (int j = 0; j < graph.node(i).input_size(); j++) {
               std::cout << graph.node(i).input(j);
               if (j < graph.node(i).input_size() - 1)
                  std::cout << ", ";
            }
         std::cout << " }" << std::endl;
      }
      // check if operator exists
      if (!IsRegisteredOperator(opDomain, opType))
         missingOperators[qualifiedName] = level;
      // see if sub-graph exists as node attributes
      for (int j = 0; j < node.attribute_size(); j++) {
         const auto & attribute = node.attribute(j);
         if (attribute.has_g()) {
            const auto & subGraph = attribute.g();
            level += 1;
            CheckGraph(subGraph, level, missingOperators);
         }
      }
   }
}

bool RModelParser_ONNX::CheckModel(std::string filename, bool verbose) {

   fVerbose = verbose;
   fOpsetVersionMap.clear();
   auto model = LoadModel(filename);
   if (!model) return false;

   PopulateOpsetVersionMap(*model, fOpsetVersionMap);

   const onnx::GraphProto &graph = model->graph();
    // Initial operator order
   if (fVerbose)
      std::cout << "\nModel operator list " << model->producer_name() << "\n";

   std::map<std::string, int> missingOperators;
   int level = 1;
   CheckGraph(graph, level, missingOperators);

   if (!missingOperators.empty()) {
      std::cout << "List of missing operators for model loaded from file " << filename << std::endl;
      for (auto & op : missingOperators) {
         std::cout << op.first << "  " << op.second << std::endl;
      }
      return false;
   }
   std::cout << "All operators in the loaded model are supported!\n";
   return true;
}

void RModelParser_ONNX::ParseONNXGraph(RModel & rmodel, const onnx::GraphProto & graph, std::string  graphName)
{
   bool verbose = fVerbose;

   if (graphName.empty())
      graphName = graph.name();

#ifdef SOFIE_WITH_QUANTIZATION
   // Make each FP16/BF16 result rounding explicit before the workflow lowers it.
   // Make that rounding explicit as Casts, which the quantization workflow lowers into the
   // producing kernels' stores.
   for (const auto type : {ETensorType::FLOAT16, ETensorType::BFLOAT16}) {
      if (const auto toRound = LowPrecisionOutputsToRound(graph, type); !toRound.empty()) {
         onnx::GraphProto rounded = graph;
         for (const auto &[n, o] : toRound) {
            auto *producer = rounded.mutable_node(n);
            const std::string output = producer->output(o);
            const std::string unrounded = output + "_sofie_fp32";
            const std::string producerName = producer->name().empty() ? output : producer->name();
            producer->set_output(o, unrounded);
            auto *cast = rounded.add_node();
            cast->set_op_type("Cast");
            cast->set_name(producerName + (type == ETensorType::FLOAT16 ? "_sofie_fp16_round" : "_sofie_bf16_round"));
            cast->add_input(unrounded);
            cast->add_output(output);
            auto *to = cast->add_attribute();
            to->set_name("to");
            to->set_type(onnx::AttributeProto::INT);
            to->set_i(static_cast<int>(type));
         }
         if (verbose)
            std::cout << "Rounding " << toRound.size() << " low-precision results through explicit Casts\n";
         ParseONNXGraph(rmodel, rounded, graphName);
         return;
      }
   }
#else
   // The operator parsers create float operators for FLOAT16 / BFLOAT16 inputs; only the
   // quantization workflow stores those tensors as 16-bit codes, so without it they are rejected
   // here rather than generating float code over 16-bit data.
   {
      auto isLowPrecisionFloat = [](int t) { return t == static_cast<int>(ETensorType::FLOAT16) ||
                                                    t == static_cast<int>(ETensorType::BFLOAT16); };
      bool usesLowPrecisionFloat = false;
      for (const auto &input : graph.input())
         usesLowPrecisionFloat |= isLowPrecisionFloat(input.type().tensor_type().elem_type());
      for (const auto &initializer : graph.initializer())
         usesLowPrecisionFloat |= isLowPrecisionFloat(initializer.data_type());
      for (const auto &node : graph.node())
         for (const auto &attribute : node.attribute())
            usesLowPrecisionFloat |= node.op_type() == "Cast" && attribute.name() == "to" &&
                                     isLowPrecisionFloat(attribute.i());
      if (usesLowPrecisionFloat)
         throw std::runtime_error("TMVA::SOFIE - graph " + graphName +
                                  " has FLOAT16 or BFLOAT16 tensors, which need SOFIE built with SOFIE_WITH_QUANTIZATION=ON");
   }
#endif

   if (verbose)
      std::cout << "\nParsing Graph - " << graphName << std::endl;

   std::unordered_set<std::string> initializer_names;
   for (int i = 0; i < graph.initializer_size(); i++) {
      initializer_names.insert(graph.initializer(i).name());
   }

   if (verbose)
      std::cout << "Parsing model inputs...." << std::endl;
   /// Loop on model inputs
   for (int i = 0; i < graph.input_size(); i++) {
      RegisterTensorType(graph.input(i).name(),
                         static_cast<ETensorType>(graph.input(i).type().tensor_type().elem_type()));

      if (verbose)
         std::cout << "\tgraph input " << i << " name " << graph.input(i).name() << " type "
                   << graph.input(i).type().tensor_type().elem_type() << std::endl;

      if (initializer_names.find(graph.input(i).name()) != initializer_names.end())
         continue;

      // input data node is not a weight node (has no initializer)
      const onnx::ValueInfoProto &valueinfoproto = graph.input(i);
      std::string input_name = valueinfoproto.name();

      ETensorType type = static_cast<ETensorType>(valueinfoproto.type().tensor_type().elem_type());

      std::vector<Dim> fShape;
      bool existParam = false;
      if (!valueinfoproto.type().tensor_type().has_shape())
         throw std::runtime_error("TMVA::SOFIE data node with no shape restrictions is not supported yet");
      for (int j = 0; j < valueinfoproto.type().tensor_type().shape().dim_size(); j++) {
         Dim dim;
         if (valueinfoproto.type().tensor_type().shape().dim(j).value_case() ==
             onnx::TensorShapeProto_Dimension::ValueCase::kDimValue) {
             int dim_value = valueinfoproto.type().tensor_type().shape().dim(j).dim_value();
             dim.dim = dim_value;
             // case input dim is -1 - set a parametric shape
             if (dim_value < 0) {
               dim.isParam = true;
               existParam = true;
               dim.param = UTILITY::Clean_name(input_name) + "_size";
             }
         } else if (valueinfoproto.type().tensor_type().shape().dim(j).value_case() ==
                    onnx::TensorShapeProto_Dimension::ValueCase::kDimParam) {
            dim.isParam = true;
            existParam = true;
            dim.param = valueinfoproto.type().tensor_type().shape().dim(j).dim_param();
         } else {
            throw std::runtime_error("TMVA::SOFIE ONNX file error: Valueinfoproto " + input_name +
                                     " has neither dim_value nor dim_param! \n");
         }
         fShape.push_back(dim);
      }
      if (valueinfoproto.type().tensor_type().shape().dim_size() == 0) {
         Dim dim;
         dim.dim = 1;
         fShape.push_back(dim);
      } // in case this TensorShapeProto has no dimension message: ONNX IR defines this to be a scalar

      if (!existParam) {
         std::vector<size_t> fShape_sizet;
         for (auto &j : fShape) {
            fShape_sizet.push_back(j.dim);
         }

         rmodel.AddInputTensorInfo(input_name, type, fShape_sizet);
      } else {
         rmodel.AddInputTensorInfo(input_name, type, fShape);
      }
      rmodel.AddInputTensorName(input_name); // store also names in given order
   }

   std::map<std::string, int> allInitializedTensors;

   if (verbose)
      std::cout << "\nParsing graph initializer list and fill model initialized tensors" << std::endl;

   for (int i = 0; i < graph.initializer_size(); i++) {
      onnx::TensorProto *tensorproto = const_cast<onnx::TensorProto *>(&graph.initializer(i));
      std::vector<std::size_t> shape;
      std::size_t fLength = 1;
      for (int j = 0; j < tensorproto->dims_size(); j++) {
         shape.push_back(tensorproto->dims(j));
         fLength *= tensorproto->dims(j);
      }
      // in case of scalars keep an empty shape but with length =1

      std::string input_name = graph.initializer(i).name();

      if (verbose)
         std::cout << "\t initializer " << i << " name " << input_name << " type " << graph.initializer(i).data_type()
                   << std::endl;

      // register also the initialized tensors
      auto tensor_type = static_cast<ETensorType>(graph.initializer(i).data_type());
      RegisterTensorType(input_name, tensor_type);

      switch (tensor_type) {
      case ETensorType::FLOAT: {
         std::shared_ptr<void> data = GetInitializedTensorData<float>(tensorproto, fLength);
         if (verbose) std::cout << "add FLOAT initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::FLOAT, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::DOUBLE: {
         std::shared_ptr<void> data = GetInitializedTensorData<double>(tensorproto, fLength);
         if (verbose) std::cout << "add DOUBLE initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::DOUBLE, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::INT8: {
         std::shared_ptr<void> data = GetInitializedTensorData<int8_t>(tensorproto, fLength);
         if (verbose) std::cout << "add INT8 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::INT8, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::UINT8: {
         std::shared_ptr<void> data = GetInitializedTensorData<uint8_t>(tensorproto, fLength);
         if (verbose) std::cout << "add UINT8 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::UINT8, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::FLOAT8E4M3FN:
      case ETensorType::FLOAT8E4M3FNUZ:
      case ETensorType::FLOAT8E5M2:
      case ETensorType::FLOAT8E5M2FNUZ:
      case ETensorType::FLOAT8E8M0: {
         std::shared_ptr<void> data = GetInitializedTensorData<uint8_t>(tensorproto, fLength);
         if (verbose) std::cout << "add FP8 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, tensor_type, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::BFLOAT16:
      case ETensorType::FLOAT16: {
         if (tensor_type == ETensorType::BFLOAT16) {
            if (tensorproto->data_location() == onnx::TensorProto::EXTERNAL)
               throw std::runtime_error("SOFIE BFLOAT16 external initializers are not supported");
            if ((!tensorproto->raw_data().empty() && tensorproto->raw_data().size() != fLength * sizeof(uint16_t)) ||
                (tensorproto->raw_data().empty() && static_cast<size_t>(tensorproto->int32_data_size()) != fLength))
               throw std::runtime_error("SOFIE BFLOAT16 initializer has an invalid payload size");
            for (const auto value : tensorproto->int32_data())
               if (value < 0 || value > 0xFFFF)
                  throw std::runtime_error("SOFIE BFLOAT16 initializer contains invalid bits");
         }
         // 16-bit floating-point bit patterns; the quantization workflow's native frontend decodes them.
         std::shared_ptr<void> data = GetInitializedTensorData<uint16_t>(tensorproto, fLength);
         if (verbose)
            std::cout << "add " << (tensor_type == ETensorType::BFLOAT16 ? "BFLOAT16" : "FLOAT16")
                      << " initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, tensor_type, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::INT16: {
         std::shared_ptr<void> data = GetInitializedTensorData<int16_t>(tensorproto, fLength);
         if (verbose) std::cout << "add INT16 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::INT16, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::UINT16: {
         std::shared_ptr<void> data = GetInitializedTensorData<uint16_t>(tensorproto, fLength);
         if (verbose) std::cout << "add UINT16 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::UINT16, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::INT32: {
         std::shared_ptr<void> data = GetInitializedTensorData<int32_t>(tensorproto, fLength);
         if (verbose) std::cout << "add INT32 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::INT32, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::UINT32: {
         std::shared_ptr<void> data = GetInitializedTensorData<uint32_t>(tensorproto, fLength);
         if (verbose) std::cout << "add UINT32 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::UINT32, shape, data);
         allInitializedTensors[input_name] = i;
         break;
      }
      case ETensorType::INT64: {
         std::shared_ptr<void> data = GetInitializedTensorData<int64_t>(tensorproto, fLength);
         if (verbose) std::cout << "add INT64 initialized tensor " << input_name << " shape " << ConvertShapeToString(shape) << std::endl;
         rmodel.AddInitializedTensor(input_name, ETensorType::INT64, shape, data);
         allInitializedTensors[input_name] = i;
         std::cout<<"Printing initialized values for tensor: "<<input_name;
         int64_t* rawData = static_cast<int64_t*>(data.get());

         for (size_t i = 0; i < fLength; ++i) {
            std::cout << rawData[i] << " ";
         }
         std::cout << std::endl;
         break;
      }
      default:
         throw std::runtime_error("Data type in weight tensor " + graph.initializer(i).name() + " not supported!\n");
      }
   }

   // Initial operator order
   if (verbose) {
      std::cout << "\nGraph operator list (ONNX order)\n";
      for (int i = 0; i < graph.node_size(); i++) {
         std::cout << "\tOperator " << i << " : " << graph.node(i).op_type() << " , " << graph.node(i).input_size()
                   << " inputs : {";
         for (int j = 0; j < graph.node(i).input_size(); j++) {
            std::cout << graph.node(i).input(j);
            if (j < graph.node(i).input_size() - 1)
               std::cout << ", ";
         }
         std::cout << " }" << std::endl;
      }
   }

   // make order of nodes:
   if (verbose)
      std::cout << "\n***********************\nRe-Order graph operator list\n*************************\n";
   std::vector<size_t> nodesOrder;
   nodesOrder.reserve(graph.node_size());
   std::vector<bool> foundNodes(graph.node_size());

   // Pre-compute the set of all tensor names that belong to THIS graph:
   // graph inputs, initializers, and node outputs.  A tensor is an "outer-scope
   // reference" (from an enclosing graph) only if it is NOT in this set.
   std::unordered_set<std::string> graphLocalTensors;
   for (int i = 0; i < graph.input_size(); i++)
      graphLocalTensors.insert(graph.input(i).name());
   for (int i = 0; i < graph.initializer_size(); i++)
      graphLocalTensors.insert(graph.initializer(i).name());
   for (int i = 0; i < graph.node_size(); i++)
      for (int j = 0; j < graph.node(i).output_size(); j++)
         graphLocalTensors.insert(graph.node(i).output(j));

   // loop at graph inputs
   std::map<std::string, int> allInputs;
   for (int i = 0; i < graph.input_size(); i++) {
      allInputs[graph.input(i).name()] = -1;
   }
   do {
      auto psize = nodesOrder.size();
      for (int i = 0; i < graph.node_size(); i++) {
         if (foundNodes[i])
            continue;
         // check if all input exists add to list
         bool existInputs = true;
         int input_size = graph.node(i).input_size();
         // special case for Reshape where shape is input and not a weight tensor
         if (fVerbose)
            std::cout << "Checking input of  Node " << i << " : " << graph.node(i).name() << std::endl;
         for (int j = 0; j < input_size; j++) {
            std::string name = graph.node(i).input(j);
            // skip empty names
            if (!name.empty()) {
               // A tensor is available if it is: a graph input/previously computed node output
               // (allInputs), an initializer (allInitializedTensors), or an outer-scope tensor
               // referenced from a subgraph.  Outer-scope means: registered in the parser's type
               // map AND not produced by any node/input/initializer of the current graph.  The
               // second condition prevents cross-model contamination from prior parsing passes.
               bool isOuterScope = !graphLocalTensors.count(name) && IsRegisteredTensorType(name);
               bool available = (allInputs.find(name) != allInputs.end() ||
                                 allInitializedTensors.find(name) != allInitializedTensors.end() ||
                                 isOuterScope);
               existInputs &= available;
               if (fVerbose) {
                  std::cout << "\t\t input " << name << " "
                     << bool(allInputs.find(name) != allInputs.end()) << "  " <<
                     bool(allInitializedTensors.find(name) != allInitializedTensors.end()) << "  " <<
                     bool(isOuterScope) << "  "
                     << existInputs << std::endl;
               }
            }
         }
         if (!existInputs) {
            if (fVerbose) {
               std::cout << "skip node " << graph.node(i).op_type() << "  " << graph.node(i).name() << " inputs are not existing ";
               for (int j = 0; j < input_size; j++) {
                  std::cout << graph.node(i).input(j) << " ";
               }
               std::cout << std::endl;
            }
            continue;
         }

         // adding node to the currectly ordered list
         if (verbose)
            std::cout << "===> New node " << graph.node(i).op_type() << "  " << graph.node(i).name() << " order " << i << std::endl;

         nodesOrder.push_back(i);
         foundNodes[i] = true;
         // register the outputs
         for (int j = 0; j < graph.node(i).output_size(); j++) {
            if (fVerbose) std::cout << "\toutput : " << graph.node(i).output(j) << std::endl;
            allInputs[graph.node(i).output(j)] = i;
         }
      }
      // no increment in nodes - something wrong
      if (nodesOrder.size() == psize) {
         int ilast = nodesOrder.back();
         std::cout << "cannot find a new node after " << graph.node(ilast).op_type() << " " << graph.node(ilast).name() << std::endl;
         throw std::runtime_error("TMVA::SOFIE - cannot find a new node ");
      }
   } while ((int)nodesOrder.size() < graph.node_size());


   // find list of children for each operator (used for fusing oiperators)
   std::vector<std::vector<int>> nodesChildren(graph.node_size());

   for (int k = 0; k < graph.node_size(); k++) {
      int i = nodesOrder[k];
      // compute the number of output for the operators
      if (graph.node(i).output_size() > 0) nodesChildren[i].reserve(graph.node(i).output_size());
      for (const auto& output_name : graph.node(i).output()) {
         // loop on all nodes
         for (int l = k; l < graph.node_size(); l++) {
            int j = nodesOrder[l];
            for (const auto& input_name : graph.node(j).input()) {
               if (input_name == output_name)
                  nodesChildren[i].push_back(j);
            }
         }
      }
   }

   // print lit of order operators with list of inputs and list of children nodes
   if (verbose) {
      std::cout << "\nGraph operator list (re-ordered)\n";
      for (int k = 0; k < graph.node_size(); k++) {
         int i = nodesOrder[k];
         std::cout << "\tOperator " << i << " : " << graph.node(i).op_type() << " , " << graph.node(i).name() << " input tensors : {";
            for (int j = 0; j < graph.node(i).input_size(); j++) {
            std::cout << graph.node(i).input(j);
            if (j < graph.node(i).input_size() - 1)
               std::cout << ", ";
         }
         std::cout << " } ";
         std::cout << " children : {";
         for ( const auto & ichild : nodesChildren[i]) {
            std::cout << " [ " << ichild << " " << graph.node(ichild).op_type() << " , " << graph.node(ichild).name() << "]";
         }
         std::cout << "}" << std::endl;
      }
   }

   // fill model with operators
   if (verbose) {
      std::cout << "Fill RModel with operators...\n";
   }

   // we have to record order of node execution separately to
   // account for fused operators.
   // Save and restore fFusedOperators around the parsing loop so that
   // recursive ParseONNXGraph calls (for If/Loop subgraphs) do not
   // corrupt the parent graph's fused-operator bookkeeping.
   auto savedFusedOperators = std::move(fFusedOperators);
   size_t node_order_exec = 0;
   fFusedOperators = std::vector<bool>(graph.node_size(), false);
   for (int i = 0; i < graph.node_size(); i++) {
      std::string op_type = graph.node(nodesOrder[i]).op_type();

      if (verbose) {
         std::cout << "\t" << i << "  " << nodesOrder[i] << " parsing operator " << op_type << std::endl;
      }

      std::unique_ptr<ROperator> op = ParseOperator(i, graph, nodesOrder, nodesChildren[nodesOrder[i]]);
      if (!op) {
         if (verbose) {
            std::cout << "\t\tskipping operator since it is fused with previous one" << std::endl;
         }
         // for skipping the fused nodes like Add after MatMul
         continue;
      }
      // assign operator name for profiling
      const auto &nodeproto = graph.node(nodesOrder[i]);
      op->fName = nodeproto.name();
      if (op->fName.empty()) {
         op->fName = nodeproto.op_type() + "_" + std::to_string(i);
      }
      rmodel.AddOperator(std::move(op), node_order_exec++);
   }

   // Restore the parent graph's fFusedOperators (may have been saved as empty
   // for the top-level call, which is fine — we're done with the loop).
   fFusedOperators = std::move(savedFusedOperators);

   std::vector<std::string> outputnames;
   if (verbose)
      std::cout << "\nParsing Graph output list\n";
   for (int i = 0; i < graph.output_size(); i++) {
      if (verbose)
         std::cout << "\toutput " << i << " name " << graph.output(i).name() << std::endl;
      outputnames.push_back(graph.output(i).name());
   }
   rmodel.AddOutputTensorNameList(outputnames);

   return;
}

} // namespace SOFIE

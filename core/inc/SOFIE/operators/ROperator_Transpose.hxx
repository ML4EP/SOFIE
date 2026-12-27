#ifndef SOFIE_ROPERATOR_TRANSPOSE
#define SOFIE_ROPERATOR_TRANSPOSE

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator_ALPAKA.hxx"
#include "SOFIE/RModel.hxx"

#include <sstream>
#include <cassert>


namespace SOFIE{



class ROperator_Transpose final : public ROperator_ALPAKA
{

private:

   std::vector<int64_t> fAttrPerm;
   int64_t fBlockSize = 0;       // (for DepthToSpace) zero for a plain Transpose
   bool fColumnRowDepth = false; // (for DepthToSpace) true for mode CRD, false for mode DCR

   std::string fNX;
   std::string fNY;
   std::vector<Dim> fShapeX;
   std::vector<Dim> fShapeY;
   std::string fChannelParam;    // (for DepthToSpace) number of channels, if it is parametric
   bool fDynamicOutput = false;
   ETensorType fType = ETensorType::FLOAT;

public:

   ROperator_Transpose(){}
   ROperator_Transpose(std::vector<int64_t> attr_perm, std::string nameData, std::string nameOutput):
      fAttrPerm(attr_perm), fNX(UTILITY::Clean_name(nameData)), fNY(UTILITY::Clean_name(nameOutput)) {
            fInputTensorNames = { fNX };
            fOutputTensorNames = { fNY };
   }

   // for DepthToSpace, which is a Transpose of the input seen as a 6D tensor
   ROperator_Transpose(int64_t blockSize, bool columnRowDepth, std::string nameData, std::string nameOutput):
      ROperator_Transpose(std::vector<int64_t>{}, nameData, nameOutput) {
            fBlockSize = blockSize;
            fColumnRowDepth = columnRowDepth;
   }

   // DepthToSpace: replace fShapeX with its 6D view, set the matching permutation and return the 4D output shape
   std::vector<Dim> InitializeDepthToSpace() {
      if (fShapeX.size() != 4)
         throw std::runtime_error("SOFIE DepthToSpace Op - input tensor " + fNX + " must be 4D, but its shape is " +
                                  ConvertDimShapeToString(fShapeX));
      const size_t b = fBlockSize;
      const Dim n = fShapeX[0], c = fShapeX[1], h = fShapeX[2], w = fShapeX[3];
      if (!c.isParam && c.dim % (b * b) != 0)
         throw std::runtime_error("SOFIE DepthToSpace Op - number of channels " + c.GetVal() + " of input tensor " +
                                  fNX + " is not divisible by the squared blocksize " + std::to_string(b * b));

      auto timesBlock = [b](const Dim &d) {
         return d.isParam ? Dim{"(" + d.param + " * " + std::to_string(b) + ")", static_cast<size_t>(-1)} : Dim{d.dim * b};
      };
      if (c.isParam)
         fChannelParam = c.param;
      const Dim depth = c.isParam ? Dim{"(" + c.param + " / " + std::to_string(b * b) + ")", static_cast<size_t>(-1)}
                                  : Dim{c.dim / (b * b)};
      if (fColumnRowDepth) {
         fShapeX = {n, depth, Dim{b}, Dim{b}, h, w};
         fAttrPerm = {0, 1, 4, 2, 5, 3};
      } else {
         fShapeX = {n, Dim{b}, Dim{b}, depth, h, w};
         fAttrPerm = {0, 3, 4, 1, 5, 2};
      }
      return {n, depth, timesBlock(h), timesBlock(w)};
   }

   // DepthToSpace: a parametric number of channels can only be checked at run time
   std::string GenerateChannelCheck() const {
      if (fChannelParam.empty()) return "";
      const std::string b2 = std::to_string(fBlockSize * fBlockSize);
      return "if (" + fChannelParam + " % " + b2 + " != 0)\n" +
             "throw std::runtime_error(\"SOFIE DepthToSpace Op - number of channels of input tensor " + fNX +
             " is not divisible by the squared blocksize " + b2 + "\");\n";
   }


   template<class T>
   void ProcessInitializedTensor(RModel& model, const std::vector<Dim> &outputShape) {
      auto shapeX = ConvertShapeToInt(fShapeX);
      auto shapeY = ConvertShapeToInt(fShapeY);
      fIsOutputConstant = true;

      auto inStrides = UTILITY::ComputeStrideFromShape(shapeX);
      auto outStrides = UTILITY::ComputeStrideFromShape(shapeY);
      size_t length = ConvertShapeToLength(shapeY);
      auto inputData = static_cast<T *>(model.GetInitializedTensorData(fNX).get());
      size_t dim = fShapeX.size();
      std::vector<size_t> outputIdx(dim);
      std::vector<T> outputData(length);
      for (size_t i = 0; i < length; i++) {
         outputIdx[0] = i / outStrides[0];
         for (size_t j = 1; j < dim; j++) {
            outputIdx[j] = (i % outStrides[j - 1]) / outStrides[j];
         }
         size_t inputIndex = 0;
         for (size_t j = 0; j < dim; j++) {
            int k = std::find(fAttrPerm.begin(), fAttrPerm.end(), j) - fAttrPerm.begin();
            inputIndex += outputIdx[k] * inStrides[j];
         }
         outputData[i] = inputData[inputIndex];
      }
      model.AddConstantTensor<T>(fNY, ConvertShapeToInt(outputShape), outputData.data());
      if (model.Verbose()) {
         std::cout << "Transpose: output is a constant tensor " << ConvertDimShapeToString(outputShape) << " : "
                   << ConvertValuesToString(outputData) << std::endl;
      }
   }

   bool SupportsStridedInput() const override { return fBlockSize == 0; }

   void Initialize(RModel& model) override {
      if (model.CheckIfTensorAlreadyExist(fNX) == false){
         std::cout<<"Input tensor for transpose: "<<fNX<<'\n';
         throw std::runtime_error("SOFIE Tranpose Op Input Tensor is not found in model");
      }
      fShapeX = model.GetDimTensorShape(fNX);
      fHasStridedInput = model.IsStridedInputTensor(fNX) && !fShapeX.empty();
      std::vector<Dim> outputShape;
      if (fBlockSize > 0)
         outputShape = InitializeDepthToSpace();
      if (fAttrPerm.empty()){
         fAttrPerm.reserve(fShapeX.size());
         for (int i = fShapeX.size() - 1; i >= 0; i--){
            fAttrPerm.push_back(i);
         }
      }

      if (fAttrPerm.size() != fShapeX.size() )
         throw std::runtime_error("SOFIE Tranpose Op - Invalid axes attributes");

      fShapeY.resize(fAttrPerm.size());
      for (size_t i = 0; i < fAttrPerm.size(); i++){
         fShapeY[i] = fShapeX[fAttrPerm[i]];
      }
      if (fBlockSize == 0)
         outputShape = fShapeY;

      if (model.IsInitializedTensor(fNX) ) {
         auto type = model.GetTensorType(fNX);
         switch(type) {
            case ETensorType::FLOAT:
               ProcessInitializedTensor<float>(model, outputShape);
               break;
            case ETensorType::INT64:
               ProcessInitializedTensor<int64_t>(model, outputShape);
               break;
            case ETensorType::BOOL:
               ProcessInitializedTensor<uint8_t>(model, outputShape);
               break;
            case ETensorType::UINT8:
               ProcessInitializedTensor<uint8_t>(model, outputShape);
               break;
            default:
               std::cout << "Transpose - no support for initialized tensor of type " << ConvertTypeToString(type) << std::endl;
         }
         return;
      }
      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), outputShape);
      fDynamicOutput = model.IsDynamicTensor(fNY);
      fType = model.GetTensorType(fNX);
      if (model.Verbose()) {
         std::cout << "Transpose ---> " << fNY << " " <<  ConvertDimShapeToString(outputShape) << std::endl;
      }
   }

   std::string Generate(std::string opName) override {
      if (fIsOutputConstant) return "";  //no op for constant tensors
      opName = "op_" + opName;
      if (fShapeX.empty() || fShapeY.empty()){
         throw std::runtime_error("SOFIE Transpose Op called to Generate without being initialized first");
      }
      auto stridesX = UTILITY::ComputeStrideFromShape(fShapeX);
      auto stridesY = UTILITY::ComputeStrideFromShape(fShapeY);

      auto intShapeX = ConvertShapeToInt(fShapeX);
      size_t rank = fShapeX.size();
      bool isDynamic = (intShapeX.empty() && rank > 0);

      std::string constQualifier = (isDynamic) ? "const" : "constexpr";

      std::stringstream out;

      out << "///------- Transpose operator " << opName << ConvertDimShapeToString(fShapeX)
                  << " --> " << ConvertDimShapeToString(fShapeY) << std::endl;


      out << GenerateChannelCheck();
      out << "{\n";
      if (fHasStridedInput) {
         // input strides given to the Session
         out << GenerateInputStrideArray(opName + "_strX", fNX, fShapeX);
      } else {
         out << "// Pre-baked input strides (row-major)\n";
         out << constQualifier << " size_t " << opName << "_strX[] = {";
         for (size_t i = 0; i < rank; ++i)
            out << stridesX[i] << (i + 1 < rank ? ", " : "");
         out << "};\n";
      }

      out << "// Pre-baked output strides (row-major)\n";
      out << constQualifier << " size_t " << opName << "_strY[] = {";
      for (size_t i = 0; i < rank; ++i)
         out << stridesY[i] << (i + 1 < rank ? ", " : "");
      out << "};\n\n";

      // the inner stride of a strided input is only known at run time: no contiguous copy of the inner block
      bool innerContiguous = !fHasStridedInput && (fAttrPerm.back() == (int64_t) (rank - 1));
      size_t outerRank    = innerContiguous ? rank - 1 : rank;
      size_t  innerSize    = innerContiguous ? (isDynamic ? 0 : intShapeX[fAttrPerm[rank - 1]])
                             : 1;

      if (innerContiguous && !isDynamic && innerSize > 1) {
         out << "// Fast path: last permuted axis is contiguous in source\n";
         out << "// Inner " << innerSize << " elements copied with pointer arithmetic\n";

         EmitNestedLoops(out, outerRank, fShapeY);

         out << "size_t src_off = ";
         for (size_t i = 0; i < outerRank; ++i) {
            out << "idx_" << i << " * " << opName << "_strX["
                << fAttrPerm[i] << "]";
            if (i + 1 < outerRank) out << " + ";
         }
         out << ";\n";

         out << "size_t dst_off = ";
         for (size_t i = 0; i < outerRank; ++i) {
            out << "idx_" << i << " * " << opName << "_strY[" << i << "]";
            if (i + 1 < outerRank) out << " + ";
         }
         out << ";\n";

         out << "std::copy(tensor_" << fNX << " + src_off, "
             << "tensor_" << fNX << " + src_off + " << innerSize << ", "
             << "tensor_" << fNY << " + dst_off);\n";

         CloseNestedLoops(out, outerRank);

      } else {

         out << "// General N-D transpose\n";

         EmitNestedLoops(out, rank, fShapeY);

         out << "size_t src_idx = ";
         for (size_t i = 0; i < rank; ++i) {
            out << "idx_" << i << " * " << opName << "_strX[" << fAttrPerm[i] << "]";
            if (i + 1 < rank) out << " + ";
         }
         out << ";\n";

         out << "size_t dst_idx = ";
         for (size_t i = 0; i < rank; ++i) {
            out << "idx_" << i << " * " << opName << "_strY[" << i << "]";
            if (i + 1 < rank) out << " + ";
         }
         out << ";\n";

         out << "tensor_" << fNY << "[dst_idx] = "
             << "tensor_" << fNX << "[src_idx];\n";

         CloseNestedLoops(out, rank);

      }

      out << "}\n";
      return out.str();
   }


   std::string Generate_GPU_Kernel_ALPAKA(std::string OpName, const std::vector<std::string> &dynParamNames) override {
      if (fIsOutputConstant) return "";
      std::string op;
      OpName = "op_" + OpName;

      const auto &dimShapeData = fShapeX;
      const auto &dimShapeOutput = fShapeY;
      const size_t rank = dimShapeData.size();

      op = "\n//------ TRANSPOSE_KERNEL_ALPAKA\n";
      op += "struct TransposeKernel_" + OpName + " {\n";
      op += "template<typename TAcc, typename T>\n";
      op += "ALPAKA_FN_ACC void operator()(TAcc const& acc, T const* input, T* output,";
      for (auto &p : dynParamNames)
         op += "const std::size_t " + p + ",";
      if (fHasStridedInput)
         op += "sofie_strided_layout<" + std::to_string(rank) + "> const layoutX,";
      op += "const std::size_t totalElements) const {\n";
      op += "auto const idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += "if (idx >= totalElements) return;\n";
      op += "std::size_t input_idx = 0;\n";
      op += "std::size_t remaining = idx;\n";
      op += "std::size_t coord;\n";

      auto inputStrides  = UTILITY::ComputeStrideFromShape(dimShapeData);
      auto outputStrides = UTILITY::ComputeStrideFromShape(dimShapeOutput);

      for (size_t k = 0; k < rank; k++) {
         op += "coord = remaining / ("
               + outputStrides[k].GetVal() + ");\n";
         op += "remaining = remaining - coord * ("
               + outputStrides[k].GetVal() + ");\n";
         op += "input_idx += coord * ("
               + (fHasStridedInput ? "layoutX.stride[" + std::to_string(fAttrPerm[k]) + "]"
                                   : inputStrides[fAttrPerm[k]].GetVal()) + ");\n";
      }

      op += "output[idx] = input[input_idx];\n";
      op += "}\n";
      op += "};\n";

      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string OpName) override {
      if (fIsOutputConstant) return "";
      return "TransposeKernel_op_" + OpName + " transposeKernel_" + OpName + ";\n";
   }

   std::string Generate_GPU_ALPAKA(std::string OpName, const std::vector<std::string> &dynParamNames) override {
      if (fIsOutputConstant) return "";
      const auto &dimShapeData = fShapeX;
      const auto &dimShapeOutput = fShapeY;
      if (dimShapeOutput.empty())
         throw std::runtime_error("SOFIE Operator Transpose called to Generate without being initialized first");

      std::string length = ConvertDimShapeToLength(dimShapeOutput);
      std::string inputBuffer = "deviceBuf_" + fNX;
      std::string outputBuffer = "deviceBuf_" + fNY;

      std::stringstream out;
      out << "\n//------ TRANSPOSE_GPU_ALPAKA\n";
      out << GenerateChannelCheck();

      if (fDynamicOutput && !IsOutputPooled(fNY)) {
         out << outputBuffer << " = alpaka::allocBuf<"
             << ConvertTypeToString(fType) << ", Idx>(devAcc, Ext1D::all(Idx{"
             << "static_cast<Idx>(" << length << ")}));\n";
      }

      if (fHasStridedInput)
         out << GenerateStridedBroadcastLayout("op_" + OpName + "_X", fNX, fShapeX, fShapeX.size(), fShapeX);

      out << "auto const elementsPerThread_" << fNY << " = Vec::all(static_cast<Idx>(1));\n";
      out << "auto const elementsPerGrid_" << fNY << " = Vec::all(Idx{" << length << "});\n";
      out << "auto const workDiv_" << fNY << " = sofie_workdiv(elementsPerGrid_" << fNY << ");\n";
      out << "auto task_" << OpName << " = alpaka::createTaskKernel<Acc>(workDiv_" << fNY
         << ", transposeKernel_" << OpName << ", alpaka::getPtrNative(" << inputBuffer
         << "), alpaka::getPtrNative(" << outputBuffer << ")";
      for (auto &p : dynParamNames)
         out << ", static_cast<std::size_t>(" << p << ")";
      if (fHasStridedInput)
         out << ", layout_op_" << OpName << "_X";
      out << ", static_cast<Idx>(" << length << "));\n";
      out << "alpaka::enqueue(queue, task_" << OpName << ");\n";
      return out.str();
   }

   EFusionMappingType GetFusionMappingType() const override
   {
      if (fIsOutputConstant || fHasStridedInput || fAttrPerm.empty() || fBlockSize > 0)
         return EFusionMappingType::Unsupported;

      return EFusionMappingType::Shuffle;
   }

   bool SupportsFusionTypes(const std::vector<ETensorType> &inputTypes, ETensorType outputType) const override
   {
      return inputTypes.size() == 1 && inputTypes[0] == outputType;
   }

   std::string GetFusionExpr(const std::vector<std::string> &inputs) const override
   {
      if (GetFusionMappingType() != EFusionMappingType::Shuffle || inputs.size() != 1)
         return "";

      return inputs[0];
   }

   std::string GetFusionInputIndexExpr(size_t inputIndex, const std::string &outputIndex,
                                    const std::vector<Dim> &inputShape,
                                    const std::vector<Dim> &outputShape) const override
   {
      if (inputIndex != 0 || GetFusionMappingType() != EFusionMappingType::Shuffle)
         return "";

      if (inputShape.size() != outputShape.size() || fAttrPerm.size() != outputShape.size())
         return "";

      const auto inputStrides = UTILITY::ComputeStrideFromShape(inputShape);
      const auto outputStrides = UTILITY::ComputeStrideFromShape(outputShape);

      std::string expression;

      for (size_t outputAxis = 0; outputAxis < outputShape.size(); ++outputAxis) {
         const auto inputAxisValue = fAttrPerm[outputAxis];

         if (inputAxisValue < 0 || static_cast<size_t>(inputAxisValue) >= inputShape.size())
            return "";

         const size_t inputAxis = static_cast<size_t>(inputAxisValue);

         if (!expression.empty())
            expression += " + ";

         expression += "(((" + outputIndex + ") / " + outputStrides[outputAxis].GetVal() + ") % " +
              outputShape[outputAxis].GetVal() + ") * " +
              inputStrides[inputAxis].GetVal();
      }

      return "(" + expression + ")";
   }

};

}//SOFIE


#endif //SOFIE_ROPERATOR_TRANSPOSE

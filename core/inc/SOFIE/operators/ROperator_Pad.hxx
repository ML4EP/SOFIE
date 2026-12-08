#ifndef SOFIE_ROPERATOR_Pad
#define SOFIE_ROPERATOR_Pad

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator_ALPAKA.hxx"
#include "SOFIE/RModel.hxx"

#include <algorithm>
#include <sstream>

namespace SOFIE{

template <typename T>
class ROperator_Pad final : public ROperator_ALPAKA
{
public:
   enum EMode { kConstant, kReflect, kEdge, kWrap };
private:

   std::string fNX;
   std::string fNP;
   std::string fNCV;
   std::string fNAX;
   std::string fNY;
   T fConstantValue;
   EMode fMode;
   std::vector<Dim> fInputShape;
   std::vector<Dim> fOutputShape;
   std::vector<std::pair<int64_t, int64_t>> fPads;
   std::string fType;
   bool fHasDynamicPaddedAxis = false;  // true if any output dim is a "(param +/- pad)" expression

public:

   ROperator_Pad(){}
   ROperator_Pad(const std::string & nameX, const std::string & nameP,  const std::string & nameCV,
                 const std::string & nameAX, const std::string & nameY, const std::string & mode) :
      fNX(UTILITY::Clean_name(nameX)), fNP(UTILITY::Clean_name(nameP)),
      fNCV(UTILITY::Clean_name(nameCV)), fNAX(UTILITY::Clean_name(nameAX)),
      fNY(UTILITY::Clean_name(nameY))
      {
         fMode = kConstant;
         if (mode == "constant")
            fMode = kConstant;
         else if (mode == "reflect")
            fMode = kReflect;
         else if (mode == "edge")
            fMode = kEdge;
         else if (mode == "wrap")
            fMode = kWrap;
         
         fInputTensorNames = { fNX };
         fOutputTensorNames = { fNY };
      }

   void Initialize(RModel& model) override {
      if (model.CheckIfTensorAlreadyExist(fNX) == false){   //input must be a graph input, or already initialized intermediate tensor
         throw std::runtime_error("SOFIE Pad Op Input Tensor is not found in model");
      }

      fInputShape = model.GetDimTensorShape(fNX);
      fHasStridedInput = model.IsStridedInputTensor(fNX) && !fInputShape.empty();

      if (fMode != EMode::kConstant) {
         throw std::runtime_error("SOFIE Pad Op supports now only Constant mode");
      }

      // get pads data
      int64_t * padsData = nullptr;
      size_t padsLength = 0;
      if (model.IsInitializedTensor(fNP)) {
         padsData = static_cast<int64_t*>(model.GetInitializedTensorData(fNP).get());
         padsLength = ConvertShapeToLength(model.GetTensorShape(fNP));
      } else {
         throw std::runtime_error("SOFIE Pad Op supports now only initialized Pads data");
      }
      // get constant value
      fConstantValue = 0;
      if (!fNCV.empty()) {
         if (model.IsInitializedTensor(fNCV)) {
            T * cData = static_cast<T*>(model.GetInitializedTensorData(fNCV).get());
            fConstantValue = cData[0];
         } else {
            throw std::runtime_error("SOFIE Pad Op supports now only initialized Constant Value  data");
         }
      }
      std::vector<int64_t> axes;
      if (!fNAX.empty()) {
         if (model.IsInitializedTensor(fNAX)) {
            auto shape = model.GetTensorShape(fNAX);
            if (shape.size() != 1) {
               throw std::runtime_error("SOFIE Pad Op: Axes tensor must be 1D");
            }
            size_t nax = shape[0];
            // switch types
            if (model.GetTensorType(fNAX) == ETensorType::INT64) {
               auto data = static_cast<int64_t*>(model.GetInitializedTensorData(fNAX).get());
               axes = std::vector<int64_t>(data, data + nax);
            } else if (model.GetTensorType(fNAX) == ETensorType::INT32) {
               auto data = static_cast<int32_t*>(model.GetInitializedTensorData(fNAX).get());
               axes.resize(nax);
               for (size_t i = 0; i < nax; i++)
                  axes[i] = data[i];
            } else {
               throw std::runtime_error("SOFIE Pad Op invalid input Axes type");
            }
         } else {
            throw std::runtime_error("SOFIE Pad Op supports now only initialized Axes data");
         }
      } else {
         axes.resize(fInputShape.size());
         for (size_t i = 0; i < fInputShape.size(); i++) {
            axes[i] = static_cast<int64_t>(i);
         }
      }

      const size_t rank = fInputShape.size();
      const size_t axesSize = axes.size();
      if (padsLength != 2 * axesSize) {
         throw std::runtime_error("SOFIE Pad Op : Pads tensor length (" + std::to_string(padsLength) +
                                  ") does not match 2 * axes length (" + std::to_string(2 * axesSize) + ")");
      }

      fOutputShape = fInputShape;
      fPads.assign(rank, {0, 0});
      std::vector<bool> seenAxis(rank, false);
      for (size_t j = 0; j < axesSize; j++) {
         int64_t ax = axes[j];
         if (ax < 0)
            ax += static_cast<int64_t>(rank);
         if (ax < 0 || static_cast<size_t>(ax) >= rank) {
            throw std::runtime_error("SOFIE Pad Op : axis " + std::to_string(axes[j]) +
                                     " out of range for input rank " + std::to_string(rank));
         }
         const size_t axisIdx = static_cast<size_t>(ax);
         if (seenAxis[axisIdx]) {
            throw std::runtime_error("SOFIE Pad Op : duplicate axis " + std::to_string(axisIdx));
         }
         seenAxis[axisIdx] = true;
         fPads[axisIdx].first = padsData[j];
         fPads[axisIdx].second = padsData[axesSize + j];
         int64_t padSum = fPads[axisIdx].first + fPads[axisIdx].second;
         if (!fInputShape[axisIdx].isParam) {
            int64_t outDim = static_cast<int64_t>(fInputShape[axisIdx].dim) + padSum;
            if (outDim < 0)
               throw std::runtime_error("SOFIE Pad Op : invalid Pads values");
            fOutputShape[axisIdx] = Dim{static_cast<size_t>(outDim)};
         } else if (padSum != 0) {
            // dynamic dimension: build a symbolic expression for the padded size
            std::string expr = "(" + fInputShape[axisIdx].param + (padSum >= 0 ? " + " : " - ")
                              + std::to_string(std::abs(padSum)) + ")";
            fOutputShape[axisIdx] = Dim{expr, size_t(-1)};
            fHasDynamicPaddedAxis = true;
         }
         // else: dynamic dimension with no padding on this axis, output dim == input dim
      }

      fType = ConvertTypeToString(model.GetTensorType(fNX));
      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fOutputShape);

      if (model.Verbose()) {
         std::cout << "initializing Pad operator with pads ..  : ";
         for (auto & p : fPads)
            std::cout << "{ " << p.first << " , " << p.second << "} ";
         std::cout << std::endl;
         std::cout <<  "Pad: " << fNX << " " << ConvertDimShapeToString(fInputShape) << " -> " << fNY << " with shape " << ConvertDimShapeToString(fOutputShape)
                  << std::endl;
      }

   }


   bool SupportsStridedInput() const override { return true; }

   std::string Generate(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fOutputShape.empty()){
         throw std::runtime_error("SOFIE Operator Pad called to Generate without being initialized first");
      }
      std::stringstream out;
      auto inputStride = UTILITY::ComputeStrideFromShape(fInputShape);
      auto outStride = UTILITY::ComputeStrideFromShape(fOutputShape);
      out << "\n//------ Pad\n";
      if (fHasStridedInput) {
         // input read through the strides given to the Session
         const std::string name = "strX_" + OpName;
         out << GenerateInputStrideArray(name, fNX, fInputShape);
         for (size_t k = 0; k < fInputShape.size(); k++)
            inputStride[k] = Dim{name + "[" + std::to_string(k) + "]", static_cast<size_t>(-1)};
      }
      // fill first output tensor with the constant values
      std::string length = ConvertDimShapeToLength(fOutputShape);
      int dims = static_cast<int>(fOutputShape.size());
      out << "std::fill(tensor_" << fNY << ", tensor_" << fNY << " + " << length << ", "
          << fConstantValue << ");\n";

      // Compute valid input index bounds [start[i], end[i]) per dimension so both
      // positive padding and negative padding (cropping) stay strictly in bounds.
      std::vector<std::string> startExpr(dims), endExpr(dims);
      bool emptyCopy = false;
      for (int i = 0; i < dims; i++) {
         int64_t startVal = std::max<int64_t>(0, -fPads[i].first);
         startExpr[i] = std::to_string(startVal);
         if (!fInputShape[i].isParam && !fOutputShape[i].isParam) {
            int64_t endVal = std::min<int64_t>(static_cast<int64_t>(fInputShape[i].dim),
                                               static_cast<int64_t>(fOutputShape[i].dim) - fPads[i].first);
            if (fOutputShape[i].dim == 0 || startVal >= endVal) {
               emptyCopy = true;
            }
            endExpr[i] = std::to_string(endVal);
         } else {
            if (fPads[i].second < 0) {
               endExpr[i] = "(static_cast<int64_t>(" + fInputShape[i].GetVal() + ") - "
                          + std::to_string(-fPads[i].second) + ")";
            } else {
               endExpr[i] = "static_cast<int64_t>(" + fInputShape[i].GetVal() + ")";
            }
         }
      }

      if (!emptyCopy) {
         // copy now data from input tensor in output ones
         for (int i = 0; i < dims; i++) {
            out << "for (int64_t id" << i << " = " << startExpr[i] << "; id" << i << " < " << endExpr[i]
                << "; id" << i << "++) {\n";
         }
         // compute index from strides
         //linear_index = i_1 * stride[0] + i_2 * stride[1] + ... + i_N * stride[N-1]
         out << "tensor_" << fNY << "[";
         for (int i = 0; i < dims; i++) {
            out << "(id" << i;
            if (fPads[i].first > 0)
               out << " + " << fPads[i].first;
            else if (fPads[i].first < 0)
               out << " - " << -fPads[i].first;
            out << ")";
            if (i < dims - 1) out << " * (" << outStride[i].GetVal() << ") + ";
         }
         out << "] =\ntensor_" << fNX << "[";
         for (int i = 0; i < dims; i++) {
            out << "id" << i;
            if (i < dims - 1) out << " * (" << inputStride[i].GetVal() << ") + ";
            // the last stride is only known at run time if the input is strided
            else if (fHasStridedInput) out << " * (" << inputStride[i].GetVal() << ")";
         }
         out << "];\n";
         for (int i = dims - 1; i >= 0; i--) {
            out << "}\n";
         }
      }

      return out.str();
   }

   std::string Generate_GPU_Kernel_ALPAKA(std::string opName, const std::vector<std::string> &dynParamNames) override {
      if (fOutputShape.empty())
         throw std::runtime_error("SOFIE Pad called to Generate_GPU_Kernel_ALPAKA without being initialized first");

      const size_t D = fOutputShape.size(); //dimensions

      auto inputStrides = UTILITY::ComputeStrideFromShape(fInputShape);
      auto outputStrides = UTILITY::ComputeStrideFromShape(fOutputShape);
      // input read through the strides given to the Session: the kernel receives them in a layout
      if (fHasStridedInput)
         for (std::size_t d = 0; d < D; ++d)
            inputStrides[d] = Dim{"layoutX.stride[" + std::to_string(d) + "]", static_cast<std::size_t>(-1)};
      opName = "op_" + opName;
      std::string kname = "PadKernel_" + opName;

      std::stringstream cv;
      cv << fConstantValue;

      std::string op;
      op  = "\n//------ PAD_KERNEL_ALPAKA\n";
      op += "struct " + kname + " {\n";
      op += "template<typename TAcc, typename T>\n";
      op += "ALPAKA_FN_ACC void operator()(\n";
      op += "TAcc const& acc,\n";
      op += "T const* __restrict__ input,\n";
      op += "T* __restrict__ output,\n";
      for (auto &p : dynParamNames)
         op += "std::size_t const " + p + ",\n";
      if (fHasStridedInput)
         op += "sofie_strided_layout<" + std::to_string(D) + "> const layoutX,\n";
      op += "std::size_t const totalElements) const {\n\n";

      op += "auto const global_thread_idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += "if (global_thread_idx >= totalElements) return;\n";
      op += "auto const grid_thread_extent = alpaka::getWorkDiv<alpaka::Grid, alpaka::Threads>(acc)[0];\n\n";

      op += "for (std::size_t elem_idx = global_thread_idx; elem_idx < totalElements; elem_idx += grid_thread_extent) {\n\n";

      EmitOutputCoordsFromThreadIdx(op, outputStrides, fOutputShape);
      op += "\n";

      op += "bool interior = true;\n";
      for (std::size_t d = 0; d < D; ++d) {
         const std::string outCoord = "out_" + std::to_string(d);
         const std::string inDim = "static_cast<std::size_t>(" + fInputShape[d].GetVal() + ")";
         if (fPads[d].first > 0) {
            const std::string p = "static_cast<std::size_t>(" + std::to_string(fPads[d].first) + ")";
            op += "interior = interior && (" + outCoord + " >= " + p + ") && ((" + outCoord + " - " + p + ") < " + inDim + ");\n";
         } else if (fPads[d].first < 0) {
            const std::string shift = "static_cast<std::size_t>(" + std::to_string(-fPads[d].first) + ")";
            op += "interior = interior && ((" + outCoord + " + " + shift + ") < " + inDim + ");\n";
         } else {
            op += "interior = interior && (" + outCoord + " < " + inDim + ");\n";
         }
      }
      op += "\n";

      op += "if (interior) {\n";
      op += "std::size_t const input_idx =\n";
      for (std::size_t d = 0; d < D; ++d) {
         const std::string outCoord = "out_" + std::to_string(d);
         std::string inCoord;
         if (fPads[d].first > 0) {
            inCoord = "(" + outCoord + " - static_cast<std::size_t>(" + std::to_string(fPads[d].first) + "))";
         } else if (fPads[d].first < 0) {
            inCoord = "(" + outCoord + " + static_cast<std::size_t>(" + std::to_string(-fPads[d].first) + "))";
         } else {
            inCoord = outCoord;
         }
         op += inCoord + " * static_cast<std::size_t>(" + inputStrides[d].GetVal() + ")";
         op += (d + 1 < D) ? " +\n" : ";\n";
      }
      op += "output[elem_idx] = input[input_idx];\n";
      op += "} else {\n";
      op += "output[elem_idx] = static_cast<T>(" + cv.str() + ");\n";
      op += "}\n";

      op += "}\n";
      op += "}\n";
      op += "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string opName) override {
      opName = "op_" + opName;
      std::string kname = "PadKernel_" + opName;
      return kname + " padKernel_" + opName + ";\n";
   }

   std::string GenerateInitCode_GPU_ALPAKA() override {
      if (!fHasDynamicPaddedAxis) return "";
      if (IsOutputPooled(fNY)) return "";
      if (fOutputShape.empty())
         throw std::runtime_error("SOFIE Pad Op called to Generate without being initialized first");

      std::string totalElements = ConvertDimShapeToLength(fOutputShape);
      return "deviceBuf_" + fNY + " = alpaka::allocBuf<" + fType + ", Idx>(devAcc, Ext1D::all(Idx{static_cast<Idx>(" + totalElements + ")}));\n";
   }

   std::string Generate_GPU_ALPAKA(std::string opName, const std::vector<std::string> &dynParamNames) override {
      opName = "op_" + opName;
      if (fInputShape.empty() || fOutputShape.empty())
         throw std::runtime_error("SOFIE Pad Op called to Generate without being initialized first");

      std::string totalElements = ConvertDimShapeToLength(fOutputShape);
      std::string kname = "padKernel_" + opName;

      std::stringstream out;
      out << "\n//------ PAD_GPU_ALPAKA\n";
      if (fHasStridedInput)
         out << GenerateStridedBroadcastLayout(opName + "_X", fNX, fInputShape, fInputShape.size(), fInputShape);
      out << "auto const elementsPerThread_" << opName << " = Vec::all(static_cast<Idx>(1));\n";
      out << "auto const elementsPerGrid_"   << opName << " = Vec::all(Idx{static_cast<Idx>(" << totalElements << ")});\n";
      out << "auto const workDiv_" << opName << " = sofie_workdiv(elementsPerGrid_" << opName << ");\n";
      out << "auto task_" << opName << " = alpaka::createTaskKernel<Acc>(workDiv_" << opName
         << ", " << kname
         << ", alpaka::getPtrNative(deviceBuf_" << fNX << ")"
         << ", alpaka::getPtrNative(deviceBuf_" << fNY << ")";
      for (auto &p : dynParamNames)
         out << ", static_cast<std::size_t>(" << p << ")";
      if (fHasStridedInput)
         out << ", layout_" << opName << "_X";
      out << ", static_cast<Idx>(" << totalElements << "));\n";
      out << "alpaka::enqueue(queue, task_" << opName << ");\n";

      return out.str();
   }

};

}//SOFIE


#endif //SOFIE_ROPERATOR_Pad

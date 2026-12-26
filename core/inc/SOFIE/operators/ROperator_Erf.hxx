#ifndef SOFIE_ROPERATOR_Erf
#define SOFIE_ROPERATOR_Erf

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator_ALPAKA.hxx"
#include "SOFIE/RModel.hxx"

#include <sstream>

namespace SOFIE{

template <typename T>
class ROperator_Erf final : public ROperator_ALPAKA
{

private:

   std::string fNX;
   std::string fNY;
   std::vector<Dim> fShape;

public:
   ROperator_Erf(){}
   ROperator_Erf(std::string nameX, std::string nameY):
      fNX(UTILITY::Clean_name(nameX)), fNY(UTILITY::Clean_name(nameY)){
         fInputTensorNames = { fNX };
         fOutputTensorNames = { fNY };
      }

   void Initialize(RModel& model) override {
       //input must be a graph input, or already initialized intermediate tensor
      if (model.CheckIfTensorAlreadyExist(fNX) == false){
        throw std::runtime_error("SOFIE Erf Op Input Tensor is not found in model");
      }
      fShape = model.GetDimTensorShape(fNX);
      fHasStridedInput = model.IsStridedInputTensor(fNX) && !fShape.empty();
      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fShape);
   }

   bool SupportsStridedInput() const override { return true; }



   std::string Generate(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("SOFIE Erf operator called to Generate without being initialized first");
      }
      std::stringstream out;
      std::string length = ConvertDimShapeToLength(fShape);
      out << "\n//------ ERF\n";
      if (fHasStridedInput) {
         out << GenerateStridedUnaryLoop(OpName, fNX, fNY, fShape,
                                         [](const std::string &v) { return "std::erf(" + v + ")"; });
         return out.str();
      }
      out << "for (int id = 0; id < " << length << " ; id++){\n";
      out << "tensor_" << fNY << "[id] = std::erf(tensor_" << fNX << "[id]);\n";
      out << "}\n";
      return out.str();
   }

   std::vector<std::string> GetStdLibs() override { return { std::string("cmath") };}

   std::string Generate_GPU_Kernel_ALPAKA(std::string /*opName*/) override {
      if (fHasStridedInput)
         return GenerateStridedUnaryKernel("ErfStridedKernel", "ERF",
                                           [](const std::string &v) { return "erf(" + v + ")"; });
      std::string op;
      op = "\n//------ ERF_KERNEL_ALPAKA\n";
      op += "struct ErfKernel {\n";
      op += "template<typename TAcc, typename T>\n";
      op += "ALPAKA_FN_ACC void operator()(TAcc const& acc, T const* __restrict__ data, T* __restrict__ out, std::size_t numElements) const {\n";
      op += "const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += "if (idx < numElements) { out[idx] = erf(data[idx]); }\n";
      op += "}\n";
      op += "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string /*opName*/) override {
      if (fHasStridedInput)
         return "ErfStridedKernel erfStridedKernel;\n";
      return "ErfKernel erfKernel;\n";
   }

   std::string Generate_GPU_ALPAKA(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("SOFIE Erf called to Generate_GPU_ALPAKA without being initialized");
      }
      std::stringstream out;
      std::string length = ConvertDimShapeToLength(fShape);
      out << "\n//------ ERF_GPU_ALPAKA\n";
      if (fHasStridedInput)
         return GenerateStridedUnaryLaunch(OpName, "erfStridedKernel", "ERF", fNX, fNY, fShape);
      out << "auto const elementsPerGrid_" << fNX << " = Vec::all(Idx{" << length << "});\n";
      out << "auto const workDiv_" << fNX << " = sofie_workdiv(elementsPerGrid_" << fNX << ");\n";
      out << "auto task_" << OpName << " = alpaka::createTaskKernel<Acc>(workDiv_" << fNX
          << ", erfKernel, alpaka::getPtrNative(deviceBuf_" << fNX
          << "), alpaka::getPtrNative(deviceBuf_" << fNY << "), static_cast<Idx>(" << length << "));\n";
      out << "alpaka::enqueue(queue, task_" << OpName << ");\n";
      return out.str();
   }
   
};

}//SOFIE


#endif //SOFIE_ROPERATOR_Erf

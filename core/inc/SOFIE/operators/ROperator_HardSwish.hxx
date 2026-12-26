#ifndef SOFIE_ROPERATOR_HARDSWISH
#define SOFIE_ROPERATOR_HARDSWISH

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator_ALPAKA.hxx"
#include "SOFIE/RModel.hxx"

#include <sstream>
namespace SOFIE{

template <typename T>
class ROperator_HardSwish final : public ROperator_ALPAKA
{

private:

   std::string fNX;
   std::string fNY;
   std::vector<size_t> fShape;

public:
   ROperator_HardSwish(){}
   ROperator_HardSwish(std::string nameX, std::string nameY):
      fNX(UTILITY::Clean_name(nameX)), fNY(UTILITY::Clean_name(nameY)){
         fInputTensorNames = { fNX };
         fOutputTensorNames = { fNY };
      }

   void Initialize(RModel& model) override {
      if (model.CheckIfTensorAlreadyExist(fNX) == false){
         throw std::runtime_error("SOFIE HardSwish Op Input Tensor " + fNX + " is not found in model");
      }
      fShape = model.GetTensorShape(fNX);
      fHasStridedInput = model.IsStridedInputTensor(fNX) && !fShape.empty();
      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fShape);
   }

   bool SupportsStridedInput() const override { return true; }


   std::string Generate(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()){
         throw std::runtime_error("SOFIE HardSwish operator called to Generate without being initialized first");
      }
      std::stringstream out;
      size_t length = ConvertShapeToLength(fShape);

      out << "\n//------ HardSwish\n";
      if (fHasStridedInput) {
         out << GenerateStridedUnaryLoop(OpName, fNX, fNY, ConvertShapeToDim(fShape), [](const std::string &v) {
            return v + " * std::fmax(0x0p+0f, std::fmin(0x1p+0f, 0x1.5555555555555p-3f * " + v + " + 0x1p-1f))";
         });
         return out.str();
      }
      out << "for (int id = 0; id < " << length << " ; id++){\n";
      out << "float h = 0x1.5555555555555p-3f * tensor_" << fNX << "[id] + 0x1p-1f;\n";
      out << "tensor_" << fNY << "[id] = tensor_" << fNX
          << "[id] * std::fmax(0x0p+0f, std::fmin(0x1p+0f, h));\n";
      out << "}\n";
      return out.str();
   }

   std::vector<std::string> GetStdLibs() override { return { std::string("cmath") };}

   std::string Generate_GPU_Kernel_ALPAKA(std::string /*opName*/) override {
      auto expr = [](const std::string &v) {
         return v + " * fmax(T(0), fmin(T(1), T(0x1.5555555555555p-3) * " + v + " + T(0x1p-1)))";
      };
      if (fHasStridedInput)
         return GenerateStridedUnaryKernel("HardSwishStridedKernel", "HARD_SWISH", expr);
      std::string op;
      op = "\n//------ HARD_SWISH_KERNEL_ALPAKA\n";
      op += "struct HardSwishKernel {\n";
      op += "template<typename TAcc, typename T>\n";
      op += "ALPAKA_FN_ACC void operator()(TAcc const& acc, T const* __restrict__ data, T* __restrict__ out, std::size_t numElements) const {\n";
      op += "const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += "if (idx < numElements) { T const x = data[idx]; out[idx] = " + expr("x") + "; }\n";
      op += "}\n";
      op += "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string /*opName*/) override {
      if (fHasStridedInput)
         return "HardSwishStridedKernel hardSwishStridedKernel;\n";
      return "HardSwishKernel hardSwishKernel;\n";
   }

   std::string Generate_GPU_ALPAKA(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("SOFIE HardSwish called to Generate_GPU_ALPAKA without being initialized");
      }
      if (fHasStridedInput)
         return GenerateStridedUnaryLaunch(OpName, "hardSwishStridedKernel", "HARD_SWISH", fNX, fNY,
                                           ConvertShapeToDim(fShape));
      std::stringstream out;
      std::string length = std::to_string(ConvertShapeToLength(fShape));
      out << "\n//------ HARD_SWISH_GPU_ALPAKA\n";
      out << "auto const elementsPerGrid_" << fNX << " = Vec::all(Idx{" << length << "});\n";
      out << "auto const workDiv_" << fNX << " = sofie_workdiv(elementsPerGrid_" << fNX << ");\n";
      out << "auto task_" << OpName << " = alpaka::createTaskKernel<Acc>(workDiv_" << fNX
          << ", hardSwishKernel, alpaka::getPtrNative(deviceBuf_" << fNX
          << "), alpaka::getPtrNative(deviceBuf_" << fNY << "), static_cast<Idx>(" << length << "));\n";
      out << "alpaka::enqueue(queue, task_" << OpName << ");\n";
      return out.str();
   }
};

}


#endif

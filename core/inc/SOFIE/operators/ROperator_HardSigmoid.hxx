#ifndef SOFIE_ROPERATOR_HARDSIGMOID
#define SOFIE_ROPERATOR_HARDSIGMOID

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator_ALPAKA.hxx"
#include "SOFIE/RModel.hxx"

#include <sstream>
namespace SOFIE {

template <typename T>
class ROperator_HardSigmoid final : public ROperator_ALPAKA {

private:
   float fAlpha = 0.2;
   float fBeta = 0.5;
   std::string fNX;
   std::string fNY;
   std::vector<size_t> fShape;
   std::string fType;

public:
   ROperator_HardSigmoid() {}
   ROperator_HardSigmoid(float alpha, float beta, std::string nameX, std::string nameY)
      : fAlpha(alpha), fBeta(beta), fNX(UTILITY::Clean_name(nameX)), fNY(UTILITY::Clean_name(nameY))
   {
      if (std::is_same<T, float>::value) {
         fType = "float";
      } else {
         throw std::runtime_error("SOFIE Encountered unsupported type parsing a HardSigmoid operator");
      }

      fInputTensorNames = {fNX};
      fOutputTensorNames = {fNY};
   }

   void Initialize(RModel &model) override
   {
      if (model.CheckIfTensorAlreadyExist(fNX) == false) {
         throw std::runtime_error("SOFIE HardSigmoid Op Input Tensor is not found in model");
      }
      fShape = model.GetTensorShape(fNX);
      fHasStridedInput = model.IsStridedInputTensor(fNX) && !fShape.empty();
      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fShape);
   }

   bool SupportsStridedInput() const override { return true; }


   std::string Generate(std::string OpName) override
   {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("SOFIE Operator HardSigmoid called to Generate without being initialized first");
      }
      std::stringstream out;
      size_t length = ConvertShapeToLength(fShape);

      out << "constexpr float " << OpName
          << "_alpha = " << std::setprecision(std::numeric_limits<float>::max_digits10) << fAlpha << ";\n";
      out << "constexpr float " << OpName
          << "_beta = " << std::setprecision(std::numeric_limits<float>::max_digits10) << fBeta << ";\n";

      out << "\n//------ HardSigmoid\n";
      if (fHasStridedInput) {
         out << GenerateStridedUnaryLoop(OpName, fNX, fNY, ConvertShapeToDim(fShape), [&](const std::string &v) {
            return "std::max(0.0f, std::min(1.0f, " + OpName + "_alpha * " + v + " + " + OpName + "_beta))";
         });
         return out.str();
      }
      out << "for (int id = 0; id < " << length << " ; id++){\n";
      out << "tensor_" << fNY << "[id] = std::max(0.0f, std::min(1.0f, " << OpName << "_alpha * tensor_"
          << fNX << "[id] + " << OpName << "_beta));\n";
      out << "}\n";
      return out.str();
   }

   std::vector<std::string> GetStdLibs() override { return {std::string("algorithm")}; }

   std::string Generate_GPU_Kernel_ALPAKA(std::string /*opName*/) override {
      if (fHasStridedInput)
         return GenerateStridedUnaryKernel(
            "HardSigmoidStridedKernel", "HARD_SIGMOID",
            [](const std::string &v) { return "fmax(T(0), fmin(T(1), alpha * " + v + " + beta))"; },
            ", T alpha, T beta");
      std::string op;
      op = "\n//------ HARD_SIGMOID_KERNEL_ALPAKA\n";
      op += "struct HardSigmoidKernel {\n";
      op += "template<typename TAcc, typename T>\n";
      op += "ALPAKA_FN_ACC void operator()(TAcc const& acc, T const* __restrict__ data, T* __restrict__ out, std::size_t numElements, T alpha, T beta) const {\n";
      op += "const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += "if (idx < numElements) { out[idx] = fmax(T(0), fmin(T(1), alpha * data[idx] + beta)); }\n";
      op += "}\n";
      op += "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string /*opName*/) override {
      if (fHasStridedInput)
         return "HardSigmoidStridedKernel hardSigmoidStridedKernel;\n";
      return "HardSigmoidKernel hardSigmoidKernel;\n";
   }

   std::string Generate_GPU_ALPAKA(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("SOFIE HardSigmoid called to Generate_GPU_ALPAKA without being initialized");
      }
      std::stringstream args;
      args << ", static_cast<float>(" << std::setprecision(std::numeric_limits<float>::max_digits10) << fAlpha
           << "), static_cast<float>(" << std::setprecision(std::numeric_limits<float>::max_digits10) << fBeta << ")";
      if (fHasStridedInput)
         return GenerateStridedUnaryLaunch(OpName, "hardSigmoidStridedKernel", "HARD_SIGMOID", fNX, fNY,
                                           ConvertShapeToDim(fShape), args.str());
      std::stringstream out;
      std::string length = std::to_string(ConvertShapeToLength(fShape));
      out << "\n//------ HARD_SIGMOID_GPU_ALPAKA\n";
      out << "auto const elementsPerGrid_" << fNX << " = Vec::all(Idx{" << length << "});\n";
      out << "auto const workDiv_" << fNX << " = sofie_workdiv(elementsPerGrid_" << fNX << ");\n";
      out << "auto task_" << OpName << " = alpaka::createTaskKernel<Acc>(workDiv_" << fNX
          << ", hardSigmoidKernel, alpaka::getPtrNative(deviceBuf_" << fNX
          << "), alpaka::getPtrNative(deviceBuf_" << fNY << "), static_cast<Idx>(" << length << ")" << args.str()
          << ");\n";
      out << "alpaka::enqueue(queue, task_" << OpName << ");\n";
      return out.str();
   }
};

}

#endif

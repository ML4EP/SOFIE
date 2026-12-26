#ifndef SOFIE_ROPERATOR_EyeLike
#define SOFIE_ROPERATOR_EyeLike

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator_ALPAKA.hxx"
#include "SOFIE/RModel.hxx"

#include <sstream>


namespace SOFIE{

class ROperator_EyeLike final : public ROperator_ALPAKA
{

private:

   int fdtype = static_cast<int>(ETensorType::FLOAT); //Default value
   int fk = 0;
   std::string fNX;
   std::string fNY;
   std::vector<size_t> fShape;

public:
   ROperator_EyeLike(){}
   ROperator_EyeLike(int dtype, int k, std::string nameX, std::string nameY):
      fdtype(dtype), fk(k), fNX(UTILITY::Clean_name(nameX)), fNY(UTILITY::Clean_name(nameY)){
         fInputTensorNames = { fNX };
         fOutputTensorNames = { fNY };
      }

   // only the shape of the input is used: its data (and so its strides) are never read
   bool SupportsStridedInput() const override { return true; }

   void Initialize(RModel& model) override {
      if (model.CheckIfTensorAlreadyExist(fNX) == false){   //input must be a graph input, or already initialized intermediate tensor
         throw std::runtime_error("SOFIE EyeLike Op Input Tensor is not found in model");
      }
      fShape = model.GetTensorShape(fNX);
      if (fShape.size() != 2)
         throw std::runtime_error("SOFIE EyeLike Op Input Tensor is not of rank 2");

      if(fdtype){
        ETensorType extractedType = static_cast<ETensorType>(fdtype);
        model.AddIntermediateTensor(fNY, extractedType, fShape);
      }
      else{
        model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fShape);
      }
   }


   std::string Generate(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()){
         throw std::runtime_error("SOFIE Operator EyeLike called to Generate without being initialized first");
      }
      auto length = ConvertShapeToLength(fShape);
      std::stringstream out;
      out << "///--------EyeLike operator\n" << std::endl;
      // add a dummy statement to avoid warning for unused input
      out << "(void) tensor_" << fNX << ";\n";

      out << "std::fill(tensor_" << fNY << ", tensor_" << fNY << " + " << length << ","
          << 0 << ");\n";
      out << "for (int i = 0; i < " << fShape[0] << "; i++) {\n";
      out << "int j = i +" << fk << ";\n";
      out << "if (j >= 0 && j < " << fShape[1] << ")\n";
      out << "tensor_" << fNY << "[i * " << fShape[1] << "+ j] = 1;\n";
      out << "}\n";
      return out.str();
   }

   std::vector<std::string> GetStdLibs() override { return { std::string("algorithm") }; }

   std::string Generate_GPU_Kernel_ALPAKA(std::string /*opName*/) override {
      std::string op;
      op = "\n//------ EYELIKE_KERNEL_ALPAKA\n";
      op += "struct EyeLikeKernel {\n";
      op += "template<typename TAcc, typename T>\n";
      op += "ALPAKA_FN_ACC void operator()(TAcc const& acc, T* __restrict__ out, std::size_t rows, std::size_t cols, std::ptrdiff_t k) const {\n";
      op += "const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      op += "const std::size_t numElements = rows * cols;\n";
      op += "if (idx < numElements) {\n";
      op += "const std::size_t row = idx / cols;\n";
      op += "const std::size_t col = idx % cols;\n";
      op += "out[idx] = (static_cast<std::ptrdiff_t>(col) == static_cast<std::ptrdiff_t>(row) + k) ? T(1) : T(0);\n";
      op += "}\n";
      op += "}\n";
      op += "};\n";
      return op;
   }

   std::string Generate_GPU_Kernel_Definitions_ALPAKA(std::string /*opName*/) override {
      return "EyeLikeKernel eyeLikeKernel;\n";
   }

   std::string Generate_GPU_ALPAKA(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("SOFIE EyeLike called to Generate_GPU_ALPAKA without being initialized");
      }
      std::stringstream out;
      std::string length = std::to_string(ConvertShapeToLength(fShape));
      out << "\n//------ EYELIKE_GPU_ALPAKA\n";
      out << "(void) deviceBuf_" << fNX << ";\n";
      out << "auto const elementsPerGrid_" << OpName << " = Vec::all(Idx{" << length << "});\n";
      out << "auto const workDiv_" << OpName << " = sofie_workdiv(elementsPerGrid_" << OpName << ");\n";
      out << "auto task_" << OpName << " = alpaka::createTaskKernel<Acc>(workDiv_" << OpName
          << ", eyeLikeKernel, alpaka::getPtrNative(deviceBuf_" << fNY << "), static_cast<Idx>(" << fShape[0]
          << "), static_cast<Idx>(" << fShape[1] << "), static_cast<std::ptrdiff_t>(" << fk << "));\n";
      out << "alpaka::enqueue(queue, task_" << OpName << ");\n";
      return out.str();
   }

};

}//SOFIE


#endif //SOFIE_ROPERATOR_EyeLike

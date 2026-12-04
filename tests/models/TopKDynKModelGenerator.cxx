#include "SOFIE/RModel.hxx"
#include "SOFIE/operators/ROperator_TopK.hxx"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

using namespace SOFIE;

namespace {

// Mirrors TopKWithDynShapeK.onnx: input [N, 3], axis=0, largest=1, K = min(N, 4)
void EmitAxis0Largest()
{
   RModel model("TopKDynK_Axis0_Largest", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim("N"), Dim(3)});
   model.AddInputTensorName("X");
   model.AddShapeTensor("K_val", {Dim{std::string("std::min(size_t(N), size_t(4))"), static_cast<size_t>(-1)}}, false);

   model.AddOperator(std::make_unique<ROperator_TopK<float>>(0, 1, 1, "K_val", "X", "values", "indices"));
   model.AddOutputTensorNameList({"values", "indices"});

   model.GenerateGPU_ALPAKA(Options::kNoWeightFile, -1, false);
   model.OutputGenerated("TopKDynK_Axis0_Largest_GPU_ALPAKA.hxx");
}

// Smallest-K on axis=1: input [3, D], axis=1, largest=0, K = min(D, 3)
void EmitAxis1Smallest()
{
   RModel model("TopKDynK_Axis1_Smallest", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(3), Dim("D")});
   model.AddInputTensorName("X");
   model.AddShapeTensor("K_val", {Dim{std::string("std::min(size_t(D), size_t(3))"), static_cast<size_t>(-1)}}, false);

   model.AddOperator(std::make_unique<ROperator_TopK<float>>(1, 0, 1, "K_val", "X", "values", "indices"));
   model.AddOutputTensorNameList({"values", "indices"});

   model.GenerateGPU_ALPAKA(Options::kNoWeightFile, -1, false);
   model.OutputGenerated("TopKDynK_Axis1_Smallest_GPU_ALPAKA.hxx");
}

// Large axis exercising multi-warp reduction and strided scans: input [2, D], K = min(D, 12)
void EmitLargeAxis()
{
   RModel model("TopKDynK_LargeAxis", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(2), Dim("D")});
   model.AddInputTensorName("X");
   model.AddShapeTensor("K_val", {Dim{std::string("std::min(size_t(D), size_t(12))"), static_cast<size_t>(-1)}}, false);

   model.AddOperator(std::make_unique<ROperator_TopK<float>>(1, 1, 1, "K_val", "X", "values", "indices"));
   model.AddOutputTensorNameList({"values", "indices"});

   model.GenerateGPU_ALPAKA(Options::kNoWeightFile, -1, false);
   model.OutputGenerated("TopKDynK_LargeAxis_GPU_ALPAKA.hxx");
}

// Static TopK axis (dim 1 = 8) with runtime K derived from dynamic batch N (tests fKIsParam && !fAxisIsDynamic + K=0 guard)
void EmitStaticAxisRuntimeK()
{
   RModel model("TopKDynK_StaticAxis", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim("N"), Dim(8)});
   model.AddInputTensorName("X");
   model.AddShapeTensor("K_val", {Dim{std::string("(N > 0 ? N - 1 : 0)"), static_cast<size_t>(-1)}}, false);

   model.AddOperator(std::make_unique<ROperator_TopK<float>>(1, 1, 1, "K_val", "X", "values", "indices"));
   model.AddOutputTensorNameList({"values", "indices"});

   model.GenerateGPU_ALPAKA(Options::kNoWeightFile, -1, false);
   model.OutputGenerated("TopKDynK_StaticAxis_GPU_ALPAKA.hxx");
}

} // namespace

int main()
{
   EmitAxis0Largest();
   EmitAxis1Smallest();
   EmitLargeAxis();
   EmitStaticAxisRuntimeK();
   return 0;
}

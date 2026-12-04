#include "SOFIE/RModel.hxx"
#include "SOFIE/operators/ROperator_BasicBinary.hxx"
#include "SOFIE/operators/ROperator_Conv.hxx"
#include "SOFIE/operators/ROperator_Relu.hxx"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

using namespace SOFIE;

namespace {

std::vector<float> MakePattern(std::size_t n, float scale, float offset)
{
   std::vector<float> v(n);
   for (std::size_t i = 0; i < n; ++i) {
      int signedVal = static_cast<int>(i % 7) - 3;
      v[i] = static_cast<float>(signedVal) * scale + offset;
   }
   return v;
}

void EmitConvRelu2DBias()
{
   RModel model("ConvRelu2DBias", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(2), Dim(3), Dim(5), Dim(5)});
   model.AddInputTensorName("X");

   auto W = MakePattern(4 * 3 * 3 * 3, 0.25f, -0.1f);
   std::vector<float> B = {-0.5f, 0.2f, -1.0f, 0.4f};
   model.AddInitializedTensor("W", ETensorType::FLOAT, std::vector<std::size_t>{4, 3, 3, 3}, W.data());
   model.AddInitializedTensor("B", ETensorType::FLOAT, std::vector<std::size_t>{4}, B.data());

   model.AddOperator(std::make_unique<ROperator_Conv<float>>(
      "NOTSET", std::vector<std::size_t>{1, 1}, 1, std::vector<std::size_t>{3, 3},
      std::vector<std::size_t>{1, 1, 1, 1}, std::vector<std::size_t>{1, 1}, "X", "W", "B", "H"));
   model.AddOperator(std::make_unique<ROperator_Relu<float>>("H", "Y"));
   model.AddOutputTensorNameList({"Y"});

   model.GenerateGPU_ALPAKA(Options::kDefault, -1, false);
   model.OutputGenerated("ConvRelu2DBias_GPU_ALPAKA.hxx");
}

void EmitConvRelu2DNoBias()
{
   RModel model("ConvRelu2DNoBias", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(2), Dim(3), Dim(5), Dim(5)});
   model.AddInputTensorName("X");

   auto W = MakePattern(4 * 3 * 3 * 3, 0.25f, -0.1f);
   model.AddInitializedTensor("W", ETensorType::FLOAT, std::vector<std::size_t>{4, 3, 3, 3}, W.data());

   model.AddOperator(std::make_unique<ROperator_Conv<float>>(
      "NOTSET", std::vector<std::size_t>{1, 1}, 1, std::vector<std::size_t>{3, 3},
      std::vector<std::size_t>{1, 1, 1, 1}, std::vector<std::size_t>{1, 1}, "X", "W", "", "H"));
   model.AddOperator(std::make_unique<ROperator_Relu<float>>("H", "Y"));
   model.AddOutputTensorNameList({"Y"});

   model.GenerateGPU_ALPAKA(Options::kDefault, -1, false);
   model.OutputGenerated("ConvRelu2DNoBias_GPU_ALPAKA.hxx");
}

void EmitConvRelu2DGrouped()
{
   RModel model("ConvRelu2DGrouped", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(2), Dim(4), Dim(4), Dim(4)});
   model.AddInputTensorName("X");

   auto W = MakePattern(4 * 2 * 3 * 3, 0.2f, -0.05f);
   std::vector<float> B = {-0.3f, 0.5f, -0.7f, 0.1f};
   model.AddInitializedTensor("W", ETensorType::FLOAT, std::vector<std::size_t>{4, 2, 3, 3}, W.data());
   model.AddInitializedTensor("B", ETensorType::FLOAT, std::vector<std::size_t>{4}, B.data());

   model.AddOperator(std::make_unique<ROperator_Conv<float>>(
      "NOTSET", std::vector<std::size_t>{1, 1}, 2, std::vector<std::size_t>{3, 3},
      std::vector<std::size_t>{1, 1, 1, 1}, std::vector<std::size_t>{1, 1}, "X", "W", "B", "H"));
   model.AddOperator(std::make_unique<ROperator_Relu<float>>("H", "Y"));
   model.AddOutputTensorNameList({"Y"});

   model.GenerateGPU_ALPAKA(Options::kDefault, -1, false);
   model.OutputGenerated("ConvRelu2DGrouped_GPU_ALPAKA.hxx");
}

void EmitConvRelu1DDepthwise()
{
   RModel model("ConvRelu1DDepthwise", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(2), Dim(4), Dim(8)});
   model.AddInputTensorName("X");

   auto W = MakePattern(4 * 1 * 3, 0.3f, -0.1f);
   std::vector<float> B = {-0.2f, 0.4f, -0.6f, 0.1f};
   model.AddInitializedTensor("W", ETensorType::FLOAT, std::vector<std::size_t>{4, 1, 3}, W.data());
   model.AddInitializedTensor("B", ETensorType::FLOAT, std::vector<std::size_t>{4}, B.data());

   model.AddOperator(std::make_unique<ROperator_Conv<float>>(
      "NOTSET", std::vector<std::size_t>{1}, 4, std::vector<std::size_t>{3},
      std::vector<std::size_t>{1, 1}, std::vector<std::size_t>{1}, "X", "W", "B", "H"));
   model.AddOperator(std::make_unique<ROperator_Relu<float>>("H", "Y"));
   model.AddOutputTensorNameList({"Y"});

   model.GenerateGPU_ALPAKA(Options::kDefault, -1, false);
   model.OutputGenerated("ConvRelu1DDepthwise_GPU_ALPAKA.hxx");
}

void EmitConvReluDynamic2D()
{
   RModel model("ConvReluDynamic2D", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim("N"), Dim(3), Dim(5), Dim(5)});
   model.AddInputTensorName("X");

   auto W = MakePattern(4 * 3 * 3 * 3, 0.25f, -0.1f);
   std::vector<float> B = {-0.5f, 0.2f, -1.0f, 0.4f};
   model.AddInitializedTensor("W", ETensorType::FLOAT, std::vector<std::size_t>{4, 3, 3, 3}, W.data());
   model.AddInitializedTensor("B", ETensorType::FLOAT, std::vector<std::size_t>{4}, B.data());

   model.AddOperator(std::make_unique<ROperator_Conv<float>>(
      "NOTSET", std::vector<std::size_t>{1, 1}, 1, std::vector<std::size_t>{3, 3},
      std::vector<std::size_t>{1, 1, 1, 1}, std::vector<std::size_t>{1, 1}, "X", "W", "B", "H"));
   model.AddOperator(std::make_unique<ROperator_Relu<float>>("H", "Y"));
   model.AddOutputTensorNameList({"Y"});

   model.GenerateGPU_ALPAKA(Options::kDefault, -1, false);
   model.OutputGenerated("ConvReluDynamic2D_GPU_ALPAKA.hxx");
}

void EmitConvReluMultiConsumer()
{
   // H is consumed by both Relu and Add, so Conv + Relu must NOT be fused.
   RModel model("ConvReluMultiConsumer", "now");
   model.AddInputTensorInfo("X", ETensorType::FLOAT, std::vector<Dim>{Dim(1), Dim(2), Dim(4), Dim(4)});
   model.AddInputTensorName("X");

   auto W = MakePattern(2 * 2 * 3 * 3, 0.25f, -0.1f);
   std::vector<float> B = {-0.4f, 0.3f};
   model.AddInitializedTensor("W", ETensorType::FLOAT, std::vector<std::size_t>{2, 2, 3, 3}, W.data());
   model.AddInitializedTensor("B", ETensorType::FLOAT, std::vector<std::size_t>{2}, B.data());

   model.AddOperator(std::make_unique<ROperator_Conv<float>>(
      "NOTSET", std::vector<std::size_t>{1, 1}, 1, std::vector<std::size_t>{3, 3},
      std::vector<std::size_t>{1, 1, 1, 1}, std::vector<std::size_t>{1, 1}, "X", "W", "B", "H"));
   model.AddOperator(std::make_unique<ROperator_Relu<float>>("H", "R"));
   model.AddOperator(std::make_unique<ROperator_BasicBinary<float, Add>>("H", "R", "Y"));
   model.AddOutputTensorNameList({"Y"});

   model.GenerateGPU_ALPAKA(Options::kDefault, -1, false);
   model.OutputGenerated("ConvReluMultiConsumer_GPU_ALPAKA.hxx");
}

} // namespace

int main()
{
   EmitConvRelu2DBias();
   EmitConvRelu2DNoBias();
   EmitConvRelu2DGrouped();
   EmitConvRelu1DDepthwise();
   EmitConvReluDynamic2D();
   EmitConvReluMultiConsumer();
   return 0;
}

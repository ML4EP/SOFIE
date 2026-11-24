// SOFIE_core without the optional plugin libraries (quantization). The binary links SOFIE_core
// alone, so the build fails as soon as core references a symbol a plugin library defines; the
// tests check that both generators work when no plugin is installed.

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelPlugin.hxx"
#include "SOFIE/ROperator_Relu.hxx"

#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace {

std::unique_ptr<SOFIE::RModel> MakeReluModel(const std::string &name)
{
   auto model = std::make_unique<SOFIE::RModel>(name, "");
   model->AddInputTensorInfo("x", SOFIE::ETensorType::FLOAT, std::vector<std::size_t>{4});
   model->AddInputTensorName("x");
   model->AddOperator(std::make_unique<SOFIE::ROperator_Relu<float>>("x", "y"));
   model->AddOutputTensorNameList({"y"});
   return model;
}

} // namespace

// Nothing in core installs a plugin; only a plugin library does, when it is linked.
TEST(CoreStandalone, NoPluginIsInstalled)
{
   EXPECT_TRUE(SOFIE::ActiveModelPlugins().empty());
}

TEST(CoreStandalone, GeneratesCpuCodeWithoutPlugins)
{
   auto model = MakeReluModel("CoreStandaloneCpu");
   model->Generate();
   const auto &code = model->ReturnGenerated();
   EXPECT_NE(code.find("SOFIE_CoreStandaloneCpu"), std::string::npos) << "model namespace missing";
   EXPECT_NE(code.find("RELU"), std::string::npos) << "the Relu operator generated nothing";
   EXPECT_EQ(code.find("QuantCodec"), std::string::npos) << "plugin support code without a plugin";
}

TEST(CoreStandalone, GeneratesAlpakaCodeWithoutPlugins)
{
   auto model = MakeReluModel("CoreStandaloneAlpaka");
   model->GenerateGPU_ALPAKA();
   const auto &code = model->ReturnGenerated();
   EXPECT_NE(code.find("SOFIE_CoreStandaloneAlpaka"), std::string::npos) << "model namespace missing";
   EXPECT_NE(code.find("RELU"), std::string::npos) << "the Relu operator generated nothing";
   EXPECT_EQ(code.find("QuantCodec"), std::string::npos) << "plugin support code without a plugin";
}

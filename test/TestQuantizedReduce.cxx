// Host checks for quantized reductions (ReduceMean, ReduceSum, ReduceSumSquare, ReduceProd,
// ReduceL2, ReduceMax): fused input decode and output encode/snap across INT8, FP8 E4M3 and FP16
// grids, opset-18 axes tensors, keepdims=0, and ONNX fixture lowering.

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/ROperator_Cast.hxx"
#include "SOFIE/ROperator_ONNXQuantizeLinear.hxx"
#include "SOFIE/ROperator_Reduce.hxx"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace {

std::string Fixture(const std::string &name)
{
   return std::string(SOFIE_QUANTIZED_FIXTURES) + "/" + name + ".onnx";
}

std::string GenerateFixture(const std::string &name)
{
   SOFIE::RModelParser_ONNX parser;
   SOFIE::RModel model = parser.Parse(Fixture(name));
   model.GenerateGPU_ALPAKA();
   return model.ReturnGenerated();
}

void AddInt8Params(SOFIE::RModel &model, float scale = 0.25f, std::int8_t zp = 0)
{
   std::shared_ptr<void> scaleBuf(new float[1]{scale}, std::default_delete<float[]>());
   std::shared_ptr<void> zpBuf(new std::int8_t[1]{zp}, std::default_delete<std::int8_t[]>());
   model.AddInitializedTensor("scale", SOFIE::ETensorType::FLOAT, {1}, scaleBuf);
   model.AddInitializedTensor("zero", SOFIE::ETensorType::INT8, {1}, zpBuf);
}

std::string GenerateQdqReduce(const std::string &modelName, const std::vector<std::size_t> &shape,
                              std::unique_ptr<SOFIE::ROperator> op, bool snapOutput = false, std::int8_t zp = 0)
{
   SOFIE::RModel model(modelName, "");
   AddInt8Params(model, 0.25f, zp);
   model.AddInputTensorInfo("x_q", SOFIE::ETensorType::INT8, shape);
   model.AddInputTensorName("x_q");
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
      "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::INT8, 1));
   model.AddOperator(std::move(op));
   model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
      "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::INT8, 1));
   if (snapOutput) {
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "y_q", "scale", "zero", "y_out", SOFIE::ETensorType::INT8, 1));
      model.AddOutputTensorNameList({"y_out"});
   } else {
      model.AddOutputTensorNameList({"y_q"});
   }
   model.GenerateGPU_ALPAKA();
   return model.ReturnGenerated();
}

} // namespace

TEST(QuantizedReduce, FusesAllSixReduceModesOnInt8)
{
   auto check = [](const char *name, std::unique_ptr<SOFIE::ROperator> op, const char *kernelPrefix, bool snap) {
      const std::string code = GenerateQdqReduce(name, {4, 8}, std::move(op), snap, /*zp=*/2);
      EXPECT_NE(code.find(kernelPrefix), std::string::npos) << name;
      EXPECT_NE(code.find("using T = float;"), std::string::npos) << name;
      EXPECT_NE(code.find("T const in_val = "), std::string::npos) << name;
      EXPECT_NE(code.find("QuantCodec::DecodeInteger("), std::string::npos) << name;
      EXPECT_NE(code.find("QuantCodec::EncodeInteger("), std::string::npos) << name;
      if (snap)
         EXPECT_NE(code.find("val_snapped"), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << name;
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos) << name;
   };

   using R = SOFIE::EReduceOpMode;
   const std::vector<std::int64_t> axes{1};
   check("RMean", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceMean>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceMean_", false);
   check("RSum", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceSum>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceSum_", true);
   check("RSumSq", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceSumSquare>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceSumSquare_", false);
   check("RProd", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceProd>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceProd_", false);
   check("RL2", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceL2>>(1, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceL2_", false);
   check("RMax", std::make_unique<SOFIE::ROperator_Reduce<float, R::ReduceMax>>(0, axes, "x_f", "", "y_f"),
         "ReduceKernel_ReduceMax_", true);
}

TEST(QuantizedReduce, FusesFp8AndFp16GridsAndAxesTensor)
{
   // FP8 E4M3 with opset-18 axes tensor input and keepdims=0.
   {
      SOFIE::RModel model("Fp8ReduceSum", "");
      std::shared_ptr<void> scaleBuf(new float[1]{0.5f}, std::default_delete<float[]>());
      std::shared_ptr<void> zpBuf(new std::uint8_t[1]{0}, std::default_delete<std::uint8_t[]>());
      std::shared_ptr<void> axesBuf(new std::int64_t[2]{1, 2}, std::default_delete<std::int64_t[]>());
      model.AddInitializedTensor("scale", SOFIE::ETensorType::FLOAT, {1}, scaleBuf);
      model.AddInitializedTensor("zero", SOFIE::ETensorType::FLOAT8E4M3FN, {1}, zpBuf);
      model.AddInitializedTensor("axes", SOFIE::ETensorType::INT64, {2}, axesBuf);
      model.AddInputTensorInfo("x_q", SOFIE::ETensorType::FLOAT8E4M3FN, std::vector<std::size_t>{2, 4, 4});
      model.AddInputTensorName("x_q");
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::FLOAT8E4M3FN, 1));
      model.AddOperator(std::make_unique<SOFIE::ROperator_Reduce<float, SOFIE::EReduceOpMode::ReduceSum>>(
         0, std::vector<std::int64_t>{}, "x_f", "axes", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
         "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::FLOAT8E4M3FN, 1));
      model.AddOutputTensorNameList({"y_q"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("ReduceKernel_ReduceSum_"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeE4M3("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeE4M3Scaled("), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }

   // Native FP16 carrier in and out.
   {
      SOFIE::RModel model("Fp16ReduceMax", "");
      model.AddInputTensorInfo("x", SOFIE::ETensorType::FLOAT16, std::vector<std::size_t>{4, 8});
      model.AddInputTensorName("x");
      model.AddOperator(std::make_unique<SOFIE::ROperator_Reduce<float, SOFIE::EReduceOpMode::ReduceMax>>(
         1, std::vector<std::int64_t>{1}, "x", "", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_Cast>(SOFIE::ETensorType::FLOAT16, "y_f", "y"));
      model.AddOutputTensorNameList({"y"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("ReduceKernel_ReduceMax_"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeFp16("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeFp16Scaled("), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
}

TEST(QuantizedReduce, ParsesAndFusesOnnxFixtures)
{
   struct Case {
      const char *fixture;
      const char *kernel;
   };
   const Case cases[] = {
      {"QDQ_ReduceMean", "ReduceKernel_ReduceMean_"},
      {"FP16_ReduceL2", "ReduceKernel_ReduceL2_"},
   };
   for (const auto &c : cases) {
      const std::string code = GenerateFixture(c.fixture);
      EXPECT_NE(code.find(c.kernel), std::string::npos) << c.fixture;
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos) << c.fixture;
      // Only the graph-input quantizer (float x -> codes) may remain; the trailing output encode must fuse.
      const auto firstEnc = code.find("struct QuantEncodeKernel_");
      if (firstEnc != std::string::npos)
         EXPECT_EQ(code.find("struct QuantEncodeKernel_", firstEnc + 1), std::string::npos) << c.fixture;
   }
}

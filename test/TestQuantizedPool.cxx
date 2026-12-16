// Host checks for quantized pooling (MaxPool, AveragePool, GlobalAveragePool): fused input decode
// and output encode/snap across 1D/2D/3D shapes and INT8, FP8 E4M3 and FP16 grids, plus ONNX
// fixture lowering.

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/ROperator_Cast.hxx"
#include "SOFIE/ROperator_ONNXQuantizeLinear.hxx"
#include "SOFIE/ROperator_Pool.hxx"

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

std::string GenerateQdqPool(const std::string &modelName, const std::vector<std::size_t> &shape,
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

TEST(QuantizedPool, Fuses1D2D3DMaxAvgAndGlobalAvgPoolOnInt8)
{
   {
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2};
      attr.strides = {2};
      const std::string code = GenerateQdqPool(
         "QMaxPool1D", {2, 2, 4},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::MaxPool, attr, "x_f", "y_f"), /*snap=*/false, /*zp=*/3);
      EXPECT_NE(code.find("MaxPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("using T = float;"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeInteger("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeInteger("), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
   {
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2, 2};
      attr.strides = {2, 2};
      const std::string code = GenerateQdqPool(
         "QAvgPool2D", {2, 2, 4, 4},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::AveragePool, attr, "x_f", "y_f"), /*snap=*/true);
      EXPECT_NE(code.find("AvgPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("val_snapped"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
   {
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2, 2, 2};
      attr.strides = {2, 2, 2};
      const std::string code = GenerateQdqPool(
         "QMaxPool3D", {1, 2, 2, 2, 2},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::MaxPool, attr, "x_f", "y_f"));
      EXPECT_NE(code.find("MaxPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("using T = float;"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
   {
      SOFIE::RAttributes_Pool attr;
      const std::string code = GenerateQdqPool(
         "QGlobalAvgPool", {2, 4, 2, 2},
         std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::GlobalAveragePool, attr, "x_f", "y_f"));
      EXPECT_NE(code.find("AvgPoolKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
}

TEST(QuantizedPool, FusesFp8AndFp16Grids)
{
   // FP8 E4M3 AveragePool carrier in and out.
   {
      SOFIE::RModel model("Fp8AvgPool", "");
      std::shared_ptr<void> scaleBuf(new float[1]{0.5f}, std::default_delete<float[]>());
      std::shared_ptr<void> zpBuf(new std::uint8_t[1]{0}, std::default_delete<std::uint8_t[]>());
      model.AddInitializedTensor("scale", SOFIE::ETensorType::FLOAT, {1}, scaleBuf);
      model.AddInitializedTensor("zero", SOFIE::ETensorType::FLOAT8E4M3FN, {1}, zpBuf);
      model.AddInputTensorInfo("x_q", SOFIE::ETensorType::FLOAT8E4M3FN, std::vector<std::size_t>{1, 2, 4, 4});
      model.AddInputTensorName("x_q");
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXDequantizeLinear>(
         "x_q", "scale", "zero", "x_f", SOFIE::ETensorType::FLOAT8E4M3FN, 1));
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2, 2};
      attr.strides = {2, 2};
      model.AddOperator(std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::AveragePool, attr, "x_f", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_ONNXQuantizeLinear>(
         "y_f", "scale", "zero", "y_q", SOFIE::ETensorType::FLOAT8E4M3FN, 1));
      model.AddOutputTensorNameList({"y_q"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("AvgPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeE4M3("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeE4M3Scaled("), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }

   // Native FP16 MaxPool carrier in and out.
   {
      SOFIE::RModel model("Fp16MaxPool", "");
      model.AddInputTensorInfo("x", SOFIE::ETensorType::FLOAT16, std::vector<std::size_t>{1, 2, 4, 4});
      model.AddInputTensorName("x");
      SOFIE::RAttributes_Pool attr;
      attr.kernel_shape = {2, 2};
      attr.strides = {2, 2};
      model.AddOperator(std::make_unique<SOFIE::ROperator_Pool<float>>(SOFIE::MaxPool, attr, "x", "y_f"));
      model.AddOperator(std::make_unique<SOFIE::ROperator_Cast>(SOFIE::ETensorType::FLOAT16, "y_f", "y"));
      model.AddOutputTensorNameList({"y"});
      model.GenerateGPU_ALPAKA();
      const auto &code = model.ReturnGenerated();
      EXPECT_NE(code.find("MaxPoolKernel_"), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::DecodeFp16("), std::string::npos);
      EXPECT_NE(code.find("QuantCodec::EncodeFp16Scaled("), std::string::npos);
      EXPECT_EQ(code.find("QuantDecodeKernel_"), std::string::npos);
      EXPECT_EQ(code.find("QuantEncodeKernel_"), std::string::npos);
   }
}

TEST(QuantizedPool, ParsesAndFusesOnnxFixtures)
{
   struct Case {
      const char *fixture;
      const char *kernel;
   };
   const Case cases[] = {
      {"QDQ_MaxPool", "MaxPoolKernel_"},
      {"QDQ_GlobalAvgPool", "AvgPoolKernel_"},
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

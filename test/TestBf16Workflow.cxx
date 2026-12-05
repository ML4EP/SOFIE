// Parser and generation checks require no Alpaka runtime or GPU.
#include "SOFIE/RModelParser_ONNX.hxx"
#include "SOFIE/RModel.hxx"
#include "SOFIE/RWeightFile.hxx"
#include "onnx_proto3.pb.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <sstream>
#include <vector>

#include "gtest/gtest.h"

namespace {
std::string Fixture(const std::string &name)
{
   return std::string(SOFIE_BF16_FIXTURES) + "/" + name + ".onnx";
}

onnx::ModelProto Load(const std::string &name)
{
   onnx::ModelProto model;
   std::ifstream input(Fixture(name), std::ios::binary);
   if (!model.ParseFromIstream(&input))
      throw std::runtime_error("Cannot load test fixture " + name);
   return model;
}

SOFIE::RModel ParseModified(const onnx::ModelProto &model)
{
   static std::atomic<std::uint64_t> counter{0};
   const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
   const auto path = std::filesystem::temp_directory_path() /
                     ("BF16_modified_test_" + std::to_string(stamp) + "_" + std::to_string(counter++) + ".onnx");
   {
      std::ofstream out(path, std::ios::binary);
      if (!model.SerializeToOstream(&out))
         throw std::runtime_error("Cannot save modified test fixture");
   }
   SOFIE::RModelParser_ONNX parser;
   try {
      auto result = parser.Parse(path.string());
      std::filesystem::remove(path);
      return result;
   } catch (...) {
      std::filesystem::remove(path);
      throw;
   }
}

#ifdef SOFIE_WITH_QUANTIZATION
std::string Generate(const std::string &name)
{
   SOFIE::RModelParser_ONNX parser;
   auto model = parser.Parse(Fixture(name));
   model.GenerateGPU_ALPAKA(SOFIE::Options::kNoWeightFile);
   return model.ReturnGenerated();
}
#endif
} // namespace

#ifdef SOFIE_WITH_QUANTIZATION
TEST(Bf16Workflow, GeneratesDirectAndAccumulatorGemm)
{
   const auto direct = Generate("BF16_Gemm_Bias");
   EXPECT_NE(direct.find("blas.matmulBf16Bf16("), std::string::npos);
   EXPECT_NE(direct.find("Bf16Type"), std::string::npos);
   EXPECT_EQ(direct.find("blas.matmulFp16"), std::string::npos);
   const auto scaled = Generate("BF16_Gemm_Scaled");
   EXPECT_NE(scaled.find("blas.matmulBf16Fp32("), std::string::npos);
   EXPECT_NE(scaled.find("QuantCodec::EncodeBf16Scaled("), std::string::npos);
   EXPECT_EQ(scaled.find("blas.matmulBf16Bf16("), std::string::npos);
}

TEST(Bf16Workflow, GeneratesResidualGemmEpilogue)
{
   auto proto = Load("BF16_Chain");
   auto *graph = proto.mutable_graph();
   while (graph->node_size() > 1)
      graph->mutable_node()->RemoveLast();
   auto *add = graph->add_node();
   add->set_op_type("Add");
   add->set_name("residual_add");
   add->add_input("h");
   add->add_input("x");
   add->add_output("y");
   auto model = ParseModified(proto);
   model.GenerateGPU_ALPAKA(SOFIE::Options::kNoWeightFile);
   const auto code = model.ReturnGenerated();
   EXPECT_NE(code.find("blas.matmulBf16Bf16("), std::string::npos);
   EXPECT_NE(code.find("1.0f, "), std::string::npos);
   EXPECT_NE(code.find("deviceBuf_x_codes"), std::string::npos);
   EXPECT_EQ(code.find("QuantizedElementwise"), std::string::npos);
}

TEST(Bf16Workflow, GeneratesCastsBatchesMovementAndNativeChain)
{
   const auto cast = Generate("BF16_CastRoundTrip");
   EXPECT_NE(cast.find("EncodeBf16Scaled("), std::string::npos);
   EXPECT_NE(cast.find("DecodeBf16("), std::string::npos);
   const auto batch = Generate("BF16_BatchedMatMul");
   EXPECT_NE(batch.find("blas.matmulBf16Fp32StridedBatched("), std::string::npos);
   EXPECT_NE(Generate("BF16_BatchedCodes").find("blas.matmulBf16Bf16StridedBatched("), std::string::npos);
   EXPECT_NE(Generate("BF16_MovementCarrier").find("blas.matmulBf16"), std::string::npos);
   const auto chain = Generate("BF16_Chain");
   const auto first = chain.find("blas.matmulBf16Bf16(");
   ASSERT_NE(first, std::string::npos);
   EXPECT_NE(chain.find("blas.matmulBf16Bf16(", first + 1), std::string::npos);
   EXPECT_NE(chain.find("BufUI161D"), std::string::npos);
   EXPECT_NE(Generate("BF16_MatMul_Add").find("blas.matmulBf16"), std::string::npos);
}

TEST(Bf16Workflow, KeepsFp16AndBf16RegionsDistinct)
{
   const auto mixed = Generate("BF16_MixedFormats");
   EXPECT_NE(mixed.find("blas.matmulFp16Fp32("), std::string::npos);
   EXPECT_NE(mixed.find("blas.matmulBf16Fp32("), std::string::npos);
   EXPECT_NE(mixed.find("DecodeFp16("), std::string::npos);
   EXPECT_NE(mixed.find("DecodeBf16("), std::string::npos);
   EXPECT_NE(mixed.find("EncodeFp16Scaled("), std::string::npos);
   EXPECT_NE(mixed.find("EncodeBf16Scaled("), std::string::npos);
}

TEST(Bf16Workflow, GeneratesConvElementwiseGatherAndNormalizations)
{
   const auto conv = Generate("BF16_Conv");
   EXPECT_NE(conv.find("blas.matmulBf16Fp32StridedBatched("), std::string::npos);
   EXPECT_NE(conv.find("EncodeBf16Scaled("), std::string::npos);
   const auto depthwise = Generate("BF16_DepthwiseConv");
   EXPECT_NE(depthwise.find("QuantizedConvDirectKernel_"), std::string::npos);
   EXPECT_NE(depthwise.find("DecodeBf16("), std::string::npos);
   EXPECT_NE(depthwise.find("EncodeBf16Scaled("), std::string::npos);
   for (const char *name : {"BF16_NativeElementwiseAdd", "BF16_NativeElementwiseMul"}) {
      const auto code = Generate(name);
      EXPECT_NE(code.find("FusedEltwiseKernel"), std::string::npos) << name;
      EXPECT_NE(code.find("deviceBuf_cb_codes"), std::string::npos) << name;
      EXPECT_NE(code.find("DecodeBf16("), std::string::npos) << name;
      EXPECT_NE(code.find("EncodeBf16Scaled("), std::string::npos) << name;
   }
   const auto gather = Generate("BF16_GatherTable");
   EXPECT_NE(gather.find("QuantizedGather"), std::string::npos);
   EXPECT_NE(gather.find("DecodeBf16("), std::string::npos);
   const auto ln = Generate("BF16_LayerNorm");
   EXPECT_NE(ln.find("DecodeBf16("), std::string::npos);
   EXPECT_NE(ln.find("EncodeBf16Scaled("), std::string::npos);
   EXPECT_EQ(ln.find("QUANT_DECODE_KERNEL_ALPAKA"), std::string::npos);
   const auto sm = Generate("BF16_Softmax");
   EXPECT_NE(sm.find("DecodeBf16("), std::string::npos);
   EXPECT_NE(sm.find("EncodeBf16Scaled("), std::string::npos);
   EXPECT_NE(sm.find("deviceBuf_xb_codes"), std::string::npos);
   EXPECT_NE(sm.find("deviceBuf_p_codes"), std::string::npos);
}

TEST(Bf16Workflow, ReadsRawAndInt32InitializersWithoutChangingBits)
{
   auto proto = Load("BF16_Gemm_Bias");
   const auto raw = proto.graph().initializer(0).raw_data();
   ASSERT_EQ(raw.size() % 2, 0u);
   std::vector<std::uint16_t> expected;
   auto *weight = proto.mutable_graph()->mutable_initializer(0);
   weight->clear_raw_data();
   for (std::size_t i = 0; i < raw.size(); i += 2) {
      const auto bits = static_cast<unsigned char>(raw[i]) | (static_cast<unsigned char>(raw[i + 1]) << 8);
      expected.push_back(bits);
      weight->add_int32_data(bits);
   }
   auto model = ParseModified(proto);
   EXPECT_EQ(model.GetTensorData<std::uint16_t>("w"), expected);
   SOFIE::RModelParser_ONNX parser;
   auto rawModel = parser.Parse(Fixture("BF16_Gemm_Bias"));
   EXPECT_EQ(rawModel.GetTensorData<std::uint16_t>("w"), expected);
}

TEST(Bf16Workflow, SharedCrossFormatReadersKeepFloatFallback)
{
   auto proto = Load("BF16_MixedFormats");
   for (auto &node : *proto.mutable_graph()->mutable_node()) {
      if (node.op_type() == "Cast" && node.output(0) == "xb")
         node.set_input(0, "xh");
      if (node.op_type() == "Cast" && node.output(0) == "back")
         node.set_input(0, "xb");
   }
   auto model = ParseModified(proto);
   model.GenerateGPU_ALPAKA(SOFIE::Options::kNoWeightFile);
   const auto code = model.ReturnGenerated();
   EXPECT_NE(code.find("blas.matmul("), std::string::npos);
   EXPECT_NE(code.find("DecodeBf16("), std::string::npos);
   EXPECT_EQ(code.find("blas.matmulBf16"), std::string::npos);
}

TEST(Bf16Workflow, RejectsMalformedExternalAndMixedOperands)
{
   auto proto = Load("BF16_Gemm_Bias");
   proto.mutable_graph()->mutable_initializer(0)->set_raw_data("x");
   EXPECT_THROW(ParseModified(proto), std::runtime_error);
   proto = Load("BF16_Gemm_Bias");
   proto.mutable_graph()->mutable_initializer(0)->set_data_location(onnx::TensorProto::EXTERNAL);
   EXPECT_THROW(ParseModified(proto), std::runtime_error);
   proto = Load("BF16_Gemm_Bias");
   proto.mutable_graph()->mutable_initializer(0)->set_data_type(onnx::TensorProto::FLOAT16);
   EXPECT_THROW(ParseModified(proto), std::runtime_error);
   proto = Load("BF16_Conv");
   proto.mutable_graph()->mutable_initializer(0)->set_data_type(onnx::TensorProto::FLOAT16);
   EXPECT_THROW(ParseModified(proto), std::runtime_error);
   proto = Load("BF16_MatMul_Add");
   proto.mutable_graph()->mutable_initializer(1)->set_data_type(onnx::TensorProto::FLOAT16);
   EXPECT_THROW(ParseModified(proto), std::runtime_error);
}

TEST(Bf16Workflow, PreservesFp16AndRejectsClassicCpuGeneration)
{
   EXPECT_NE(Generate("FP16_Gemm_Bias").find("blas.matmulFp16Fp16("), std::string::npos);
   SOFIE::RModelParser_ONNX parser;
   auto model = parser.Parse(Fixture("BF16_Gemm_Bias"));
   EXPECT_THROW(model.Generate(), std::runtime_error);
}

TEST(Bf16Workflow, BinaryWeightsPreserveAllBits)
{
   const std::vector<std::uint16_t> bits{0, 1, 0x3F80, 0x7F80, 0x7FC1, 0x8000, 0xFFFF};
   std::shared_ptr<void> data(new std::uint16_t[bits.size()], [](void *p) { delete[] static_cast<std::uint16_t *>(p); });
   std::copy(bits.begin(), bits.end(), static_cast<std::uint16_t *>(data.get()));
   std::vector<std::size_t> shape{bits.size()};
   std::unordered_map<std::string, SOFIE::InitializedTensor> tensors;
   tensors.emplace("w", SOFIE::InitializedTensor(SOFIE::ETensorType::BFLOAT16, shape, data));
   std::stringstream stream;
   SOFIE::WriteBinaryWeightFile(stream, tensors);
   SOFIE::ReadBinaryWeightFileHeader(stream, 1);
   std::vector<std::uint16_t> result(bits.size());
   SOFIE::ReadTensorFromBinaryStream(stream, result, "tensor_w", SOFIE::ETensorType::BFLOAT16, shape);
   EXPECT_EQ(result, bits);
}

TEST(Bf16Workflow, GeneratesExistingFp16FixtureCorpus)
{
   for (const char *name : {"FP16_CastRoundTrip", "FP16_MatMul_Add", "FP16_BatchedMatMul", "FP16_Conv",
                             "FP16_DepthwiseConv", "FP16_NativeElementwiseAdd", "FP16_NativeElementwiseSub",
                             "FP16_NativeElementwiseMul", "FP16_NativeElementwiseDiv", "FP16_GatherTable",
                             "FP16_MovementCarrier", "FP16_LayerNorm", "FP16_Softmax", "FP16_HalfMLP",
                             "FP16_Residual", "FP16_Gelu"})
      EXPECT_FALSE(Generate(name).empty()) << name;
}
#else
TEST(Bf16Workflow, RejectsBf16WhenQuantizationIsDisabled)
{
   SOFIE::RModelParser_ONNX parser;
   EXPECT_THROW(parser.Parse(Fixture("BF16_CastRoundTrip")), std::runtime_error);
   EXPECT_THROW(parser.Parse(Fixture("BF16_Chain")), std::runtime_error);
}
#endif

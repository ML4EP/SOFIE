#include <algorithm>
#include <cctype>
#include <climits>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

#ifdef SOFIE_SUPPORT_ROOT_BINARY
#include "TFile.h"
#endif

#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelPlugin.hxx"
#include "SOFIE/RModelProfilerGPU.hxx"
#include "SOFIE/SOFIE_common.hxx"
#include "SOFIE/ROperator_Gemm.hxx"
#include "SOFIE/ROperator_LeakyRelu.hxx"
#include "SOFIE/ROperator_Relu.hxx"

namespace SOFIE {

namespace {

bool IsByteBackedAlpakaTensorType(ETensorType type)
{
   return type == ETensorType::BOOL || type == ETensorType::UINT8 ||
          type == ETensorType::FLOAT8E4M3FN || type == ETensorType::FLOAT8E4M3FNUZ ||
          type == ETensorType::FLOAT8E5M2 || type == ETensorType::FLOAT8E5M2FNUZ ||
          type == ETensorType::FLOAT8E8M0;
}

// Two-byte storage: FLOAT16 holds IEEE half bit patterns (fp16 codes of the quantization
// workflow) and BFLOAT16 bfloat16 ones (fp8 GEMM biases), which the generated code moves as uint16_t.
bool IsHalfBackedAlpakaTensorType(ETensorType type)
{
   return type == ETensorType::FLOAT16 || type == ETensorType::BFLOAT16 || type == ETensorType::UINT16;
}

} // namespace

void RModel::ComputeEltwiseFusionGroups() {
   fEltwiseFusionGroups.clear();
   fOpToFusionGroupIdx.clear();
   fFusionIntermediateTensors.clear();

   // Works on the emitted view: a lowered operator (e.g. a quantized element-wise kernel) takes
   // part as itself, and a suppressed operator emits nothing.
   auto emitted = [this](size_t i) {
      return GetEmittedOperatorAt(i) != nullptr && fSkipOperators.count(i) == 0;
   };

   // Build tensor -> consumer op indices map (an op reading a tensor twice counts once)
   std::unordered_map<std::string, std::vector<size_t>> tensorConsumers;
   for (size_t i = 0; i < fOperators.size(); i++) {
      const ROperator *emitted = GetEmittedOperatorAt(i);
      if (emitted == nullptr)
         continue;
      for (const auto& name : emitted->GetOpInputTensors()) {
         auto &consumers = tensorConsumers[std::string(name)];
         if (consumers.empty() || consumers.back() != i)
            consumers.push_back(i);
      }
   }

   // Returns true if tensorName is safe to treat as a fusion intermediate:
   // consumed by exactly one op AND not a model output.
   auto isFuseSafe = [&](const std::string& tensorName) -> bool {
      for (const auto& outName : fOutputTensorNames)
         if (outName == tensorName) return false;
      auto it = tensorConsumers.find(tensorName);
      return it != tensorConsumers.end() && it->second.size() == 1;
   };

   // Returns the shape of a tensor with a static shape and a device buffer, or none.
   auto staticShape = [this](const std::string &name) -> std::optional<std::vector<size_t>> {
      if (name.empty() || IsDynamicTensor(name))
         return std::nullopt;
      if (IsInitializedTensor(name) || IsReadyInputTensor(name) || fIntermediateTensorInfos.count(name) != 0)
         return GetTensorShape(name);
      return std::nullopt;
   };
   auto outputOf = [this](size_t i) { return std::string(GetEmittedOperatorAt(i)->GetOpOutputTensors()[0]); };

   // A chain step: an element-wise op with an expression for all its inputs and one output, all
   // shapes static, every input broadcasting to the output.
   auto isStep = [&](size_t i) {
      const ROperator &op = *GetEmittedOperatorAt(i);
      if (!op.IsElementwise() || op.GetOpOutputTensors().size() != 1)
         return false;
      if (op.GetElementwiseExpr(std::vector<std::string>(op.GetOpInputTensors().size(), "x")).empty())
         return false;
      const auto y = staticShape(outputOf(i));
      if (!y)
         return false;
      for (const auto &in : op.GetOpInputTensors()) {
         const auto x = staticShape(std::string(in));
         if (!x || !UTILITY::BroadcastsTo(*x, *y))
            return false;
      }
      return true;
   };

   // Returns the next operator after i that emits code (suppressed ones emit nothing).
   auto nextEmitted = [this](size_t i) {
      size_t j = i + 1;
      while (j < fOperators.size() && GetEmittedOperatorAt(j) == nullptr)
         ++j;
      return j;
   };

   std::vector<bool> opAssigned(fOperators.size(), false);

   for (size_t i = 0; i < fOperators.size(); i++) {
      if (opAssigned[i] || !emitted(i)) continue;
      opAssigned[i] = true;

      EltwiseFusionGroup group;
      group.opIndices.push_back(i);

      // Extend the chain while the current step's output is read only by the next emitted op,
      // itself a step. That op may read other tensors too; adjacency means they were all
      // produced before the chain's first op, where the fused kernel is launched.
      size_t current = i;
      if (isStep(i)) {
         while (true) {
            const std::string curOut = outputOf(current);
            if (!isFuseSafe(curOut)) break;
            size_t nextIdx = tensorConsumers.find(curOut)->second[0];
            if (nextIdx != nextEmitted(current)) break;
            if (opAssigned[nextIdx] || !emitted(nextIdx) || !isStep(nextIdx)) break;
            // The chain value is not broadcast: the next step's output has its shape.
            if (staticShape(outputOf(nextIdx)) != staticShape(curOut)) break;

            opAssigned[nextIdx] = true;
            group.opIndices.push_back(nextIdx);
            current = nextIdx;
         }
      }

      // Output tensor is the last op's output
      auto lastOutputs = GetEmittedOperatorAt(current)->GetOpOutputTensors();
      group.outputTensor = lastOutputs.empty() ? "" : std::string(lastOutputs[0]);

      if (group.isFused()) {
         group.outputShape = *staticShape(group.outputTensor);
         group.numElements = ConvertShapeToLength(group.outputShape);
         // The tensors the chain reads from outside: every input but the previous step's output.
         for (size_t k = 0; k < group.opIndices.size(); ++k) {
            for (const auto &in : GetEmittedOperatorAt(group.opIndices[k])->GetOpInputTensors()) {
               const std::string name(in);
               if (k > 0 && name == outputOf(group.opIndices[k - 1]))
                  continue;
               if (std::find(group.inputTensors.begin(), group.inputTensors.end(), name) == group.inputTensors.end())
                  group.inputTensors.push_back(name);
            }
         }
      }

      size_t gIdx = fEltwiseFusionGroups.size();
      for (auto opIdx : group.opIndices)
         fOpToFusionGroupIdx[opIdx] = gIdx;

      // Mark all-but-last outputs as fusion intermediates (skip allocation)
      if (group.isFused()) {
         for (size_t k = 0; k + 1 < group.opIndices.size(); k++)
            fFusionIntermediateTensors.insert(outputOf(group.opIndices[k]));
      }

      fEltwiseFusionGroups.push_back(std::move(group));
   }
}


void RModel::FuseGemmActivations_GPU() {
   // Includes only operators emitted as parsed, and counts readers over the emitted view, as
   // in ComputeEltwiseFusionGroups. A lowered Gemm keeps its Relu.
   auto emittedAsParsed = [this](size_t i) {
      return !IsOperatorLowered(i) && GetEmittedOperatorAt(i) != nullptr;
   };
   std::unordered_map<std::string, size_t> consumerCount;
   for (size_t i = 0; i < fOperators.size(); ++i)
      if (const ROperator *emitted = GetEmittedOperatorAt(i))
         for (const auto& inp : emitted->GetOpInputTensors())
            ++consumerCount[std::string(inp)];

   const size_t N = fOperators.size();
   for (size_t i = 0; i + 1 < N; ++i) {
      if (fSkipOperators.count(i) || !emittedAsParsed(i) || !emittedAsParsed(i + 1)) continue;

      auto* gemm = dynamic_cast<ROperator_Gemm<float>*>(fOperators[i].get());
      if (!gemm) continue;
      if (gemm->GetActivationType() != EActivationType::UNDEFINED) continue;

      auto* lrelu = dynamic_cast<ROperator_LeakyRelu<float>*>(fOperators[i + 1].get());
      auto* relu  = dynamic_cast<ROperator_Relu<float>*>(fOperators[i + 1].get());
      if (!lrelu && !relu) continue;

      std::string gemmOut = std::string(fOperators[i]->GetOpOutputTensors()[0]);
      std::string actIn   = std::string(fOperators[i + 1]->GetOpInputTensors()[0]);
      if (gemmOut != actIn) continue;

      if (consumerCount[gemmOut] != 1) continue;

      std::string actOut = std::string(fOperators[i + 1]->GetOpOutputTensors()[0]);

      if (lrelu) {
         gemm->SetActivation(EActivationType::LEAKYRELU, lrelu->GetAlpha());
      } else {
         gemm->SetActivation(EActivationType::RELU, 0.f);
      }

      gemm->UpdateFusableTensorName(actOut, [&](const std::string& old) {
         fFusionIntermediateTensors.insert(old);
      });

      fSkipOperators.insert(i + 1);
   }
}

void RModel::GenerateInitializedTensorInfo_GPU_ALPAKA() {
   if (!fInitializedTensors.empty()){
      fGC += "\n// initialized tensors for weights\n";
   }

   for (auto &i : fInitializedTensors) {
      if (i.second.IsNotWritable())
         continue;
      if (!fUseWeightFile || i.second.IsConstantTensor()) {
         if (i.second.type() == ETensorType::FLOAT)
            fGC += GenerateConstantTensorCode<float>(i);
         else if (i.second.type() == ETensorType::INT64)
            fGC += GenerateConstantTensorCode<int64_t>(i);
         else if (i.second.type() == ETensorType::INT32)
            fGC += GenerateConstantTensorCode<int32_t>(i);
         else if (i.second.type() == ETensorType::INT8)
            fGC += GenerateConstantTensorCode<int8_t>(i);

         else if (IsByteBackedAlpakaTensorType(i.second.type()))
            fGC += GenerateConstantTensorCode<uint8_t>(i);
         else if (IsHalfBackedAlpakaTensorType(i.second.type()))
            fGC += GenerateConstantTensorCode<uint16_t>(i);
      }

         size_t length = ConvertShapeToLength(i.second.shape());
         if (i.second.type() == ETensorType::FLOAT) {
            fGC += "BufF1D deviceBuf_" + i.first +
                   " = alpaka::allocBuf<float, Idx>(devAcc, Ext1D::all(Idx{" +
                   std::to_string(length) + "}));\n";
         } else if (i.second.type() == ETensorType::INT32) {
            fGC += "BufI321D deviceBuf_" + i.first +
                   " = alpaka::allocBuf<int32_t, Idx>(devAcc, Ext1D::all(Idx{" +
                   std::to_string(length) + "}));\n";
         } else if (i.second.type() == ETensorType::INT8) {
            fGC += "BufI81D deviceBuf_" + i.first +
                   " = alpaka::allocBuf<int8_t, Idx>(devAcc, Ext1D::all(Idx{" +
                   std::to_string(length) + "}));\n";
         } else if (i.second.type() == ETensorType::INT64) {
            fGC += "BufI641D deviceBuf_" + i.first +
                   " = alpaka::allocBuf<int64_t, Idx>(devAcc, Ext1D::all(Idx{" +
                   std::to_string(length) + "}));\n";
         } else if (IsByteBackedAlpakaTensorType(i.second.type())) {
            fGC += "BufUI81D deviceBuf_" + i.first +
                   " = alpaka::allocBuf<uint8_t, Idx>(devAcc, Ext1D::all(Idx{" +
                   std::to_string(length) + "}));\n";
         } else if (IsHalfBackedAlpakaTensorType(i.second.type())) {
            fGC += "BufUI161D deviceBuf_" + i.first +
                   " = alpaka::allocBuf<uint16_t, Idx>(devAcc, Ext1D::all(Idx{" +
                   std::to_string(length) + "}));\n";
         }

   }
}

void RModel::GenerateTemporaryInitializedTensorContainers_GPU_ALPAKA()
{
   if (!fInitializedTensors.empty())
      fGC += "// temporary initialized tensors for loading weights\n";

   for (auto &i : fInitializedTensors) {
      if (i.second.IsNotWritable())
         continue;
      if (fUseWeightFile && !i.second.IsConstantTensor()) {
         // case of tensors which are read from a file
         size_t length = ConvertShapeToLength(i.second.shape());
         if (i.second.type() == ETensorType::FLOAT) {
            fGC += "std::vector<float> tensor_" + i.first + "(" + std::to_string(length) + ");\n";
         } else if (i.second.type() == ETensorType::INT32) {
            fGC += "std::vector<int32_t> tensor_" + i.first + "(" + std::to_string(length) + ");\n";
         } else if (i.second.type() == ETensorType::INT8) {
            fGC += "std::vector<int8_t> tensor_" + i.first + "(" + std::to_string(length) + ");\n";
         } else if (i.second.type() == ETensorType::INT64) {
            fGC += "std::vector<int64_t> tensor_" + i.first + "(" + std::to_string(length) + ");\n";
         } else if (IsByteBackedAlpakaTensorType(i.second.type())) {
            fGC += "std::vector<uint8_t> tensor_" + i.first + "(" + std::to_string(length) + ");\n";
         } else if (IsHalfBackedAlpakaTensorType(i.second.type())) {
            fGC += "std::vector<uint16_t> tensor_" + i.first + "(" + std::to_string(length) + ");\n";
         }
      }
   }
}

void RModel::GenerateGPU_ALPAKA_Buffers()
{
   fAlpakaIntermediateDeviceBytes = 0;
   if (!fIntermediateTensorInfos.empty()) {
      struct TensorUse {
         std::size_t first = 0;
         std::size_t last = 0;
      };
      std::unordered_map<std::string, TensorUse> tensorUses;
      std::size_t graphStep = 0;

      auto recordUse = [&](const std::string &rawName, bool isDefinition) {
         const auto name = UTILITY::Clean_name(rawName);
         if (fIntermediateTensorInfos.count(name) == 0)
            return;
         auto [it, inserted] = tensorUses.emplace(name, TensorUse{graphStep, graphStep});
         if (!inserted) {
            if (isDefinition)
               it->second.first = std::min(it->second.first, graphStep);
            it->second.last = std::max(it->second.last, graphStep);
         }
      };

      // Follows the emitted operator view, so outputs of suppressed Q/DQ/QONNX source operators
      // never enter the plan.
      for (std::size_t opIndex = 0; opIndex < fOperators.size(); ++opIndex) {
         if (fSkipOperators.count(opIndex))
            continue;
         const ROperator *op = GetEmittedOperatorAt(opIndex);
         if (op == nullptr)
            continue;
         for (const auto &input : op->GetOpInputTensors())
            recordUse(std::string(input), false);
         for (const auto &output : op->GetOpOutputTensors())
            recordUse(std::string(output), true);
         ++graphStep;
      }

      std::unordered_set<std::string> modelOutputs(fOutputTensorNames.begin(), fOutputTensorNames.end());
      std::string tensorDeclarationBlock;

      fAlpakaDeclaredIntermediateBuffers.clear();
      for (const auto &[name, info] : fIntermediateTensorInfos) {
         if (fFusionIntermediateTensors.count(name))
            continue;
         const auto use = tensorUses.find(name);
         if (use == tensorUses.end() && modelOutputs.count(name) == 0)
            continue;
         fAlpakaDeclaredIntermediateBuffers.insert(name);

         const auto length = ConvertShapeToLength(info.shape);
         fAlpakaIntermediateDeviceBytes += length * GetTypeSize(info.type);
         if (info.type == ETensorType::FLOAT) {
            tensorDeclarationBlock += "BufF1D deviceBuf_" + name +
                                      " = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         } else if (info.type == ETensorType::DOUBLE) {
            tensorDeclarationBlock += "BufD1D deviceBuf_" + name +
                                      " = alpaka::allocBuf<double, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         } else if (info.type == ETensorType::INT32) {
            tensorDeclarationBlock += "BufI321D deviceBuf_" + name +
                                      " = alpaka::allocBuf<int32_t, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         } else if (info.type == ETensorType::INT8) {
            tensorDeclarationBlock += "BufI81D deviceBuf_" + name +
                                      " = alpaka::allocBuf<int8_t, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         } else if (info.type == ETensorType::INT64) {
            tensorDeclarationBlock += "BufI641D deviceBuf_" + name +
                                      " = alpaka::allocBuf<int64_t, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         } else if (IsHalfBackedAlpakaTensorType(info.type)) {
            tensorDeclarationBlock += "BufUI161D deviceBuf_" + name +
                                      " = alpaka::allocBuf<std::uint16_t, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         } else if (IsByteBackedAlpakaTensorType(info.type)) {
            tensorDeclarationBlock += "BufUI81D deviceBuf_" + name +
                                      " = alpaka::allocBuf<std::uint8_t, size_t>(devAcc, Ext1D::all(Idx{" +
                                      std::to_string(length) + "}));\n";
         }
      }

      if (!tensorDeclarationBlock.empty())
         fGC += "\n//--- declare and allocate live intermediate tensors\n" + tensorDeclarationBlock;
   }

   // Dynamic tensors own their buffers: their byte sizes are unknown when the static carrier
   // plan is built.
   if (!fDynamicTensorInfos.empty()) {
      fGC += "//--- declare the dynamic tensors\n";
      fGC += "using bufDev_float = alpaka::Buf<devAcc, float, alpaka::DimInt<1u>, size_t>;\n";
      fGC += "using bufDev_double = alpaka::Buf<devAcc, double, alpaka::DimInt<1u>, size_t>;\n";
      fGC += "using bufDev_int64  = alpaka::Buf<devAcc, int64_t, alpaka::DimInt<1u>, size_t>;\n";

      for (auto &i : fDynamicTensorInfos) {
         if (i.second.type == ETensorType::FLOAT)
            fGC += "bufDev_float bufDev_" + i.first + ";\n";
         else if (i.second.type == ETensorType::DOUBLE)
            fGC += "bufDev_double bufDev_" + i.first + ";\n";
         else if (i.second.type == ETensorType::INT64)
            fGC += "bufDev_int64 bufDev_" + i.first + ";\n";
      }
   }
}

void RModel::GenerateDynamicTensorInfo_GPU_ALPAKA() {
   fGC += "//---- allocate the intermediate dynamic tensors\n";
   std::stringstream out;

   for (auto &i : fDynamicTensorInfos) {
      auto length = ConvertDimShapeToLength(i.second.shape);
      out << SP << "if (" << length << " > 0) {\n";
      out << "auto bufDev_" + i.first +
                 " = alpaka::allocBuf<float, size_t>(devAcc, Ext1D::all(Idx{" << length << "}));\n";
      out << SP << "}\n";
   }
   fGC += out.str();
}

std::string RModel::GenerateInferSignature_GPU_ALPAKA(bool isdecl) {

   auto GetBufType = [this](const std::string& name) -> std::string {
      ETensorType type = GetTensorType(name);
      if (type == ETensorType::FLOAT)  return "BufF1D";
      if (type == ETensorType::DOUBLE) return "BufD1D";
      if (type == ETensorType::INT32)  return "BufI321D";
      if (type == ETensorType::INT64)  return "BufI641D";
      if (type == ETensorType::INT8)   return "BufI81D";
      if (IsByteBackedAlpakaTensorType(type))  return "BufUI81D";
      if (IsHalfBackedAlpakaTensorType(type))  return "BufUI161D";
      throw std::runtime_error("sofie: input tensor " + name +
                               " is of a data type which is not yet supported.");
   };

   std::string rGC;
   std::unordered_map<std::string, int> inputParams;
   int i_input = 0;
   for (auto &name : fInputTensorNames) {
      // if is a dynamic tensor pass initial parameters
      if (IsDimInputTensor(name)) {
         auto shape = GetDynamicTensorShape(name);
         for (auto &d : shape) {
            std::string pName = d.param;
            if (d.isParam && inputParams.count(pName) == 0) {
               if (isdecl) rGC += "size_t ";
               rGC += d.param + ",";
               inputParams[pName] = i_input;
            }
         }
      }
      if (isdecl) {
         rGC += GetBufType(name) + " const ";
      }
      rGC += "deviceBuf_" + name + ",";
      i_input++;
   }

   if (fInputTensorNames.size() > 0) rGC.pop_back(); // remove last ","
   return rGC;
}

std::string RModel::GenerateImplSignature_GPU_ALPAKA(bool isdecl) {

   auto GetViewConstType = [this](const std::string& name) -> std::string {
      ETensorType type = GetTensorType(name);
      if (type == ETensorType::FLOAT)  return "ViewConstF1D";
      if (type == ETensorType::DOUBLE) return "ViewConstD1D";
      if (type == ETensorType::INT32)  return "ViewConstI321D";
      if (type == ETensorType::INT64)  return "ViewConstI641D";
      if (type == ETensorType::INT8)   return "ViewConstI81D";
      if (IsByteBackedAlpakaTensorType(type))   return "ViewConstUI81D";
      if (IsHalfBackedAlpakaTensorType(type))   return "ViewConstUI161D";
      throw std::runtime_error("sofie: input tensor " + name +
                               " is of a data type which is not yet supported.");
   };

   std::string rGC;
   std::unordered_map<std::string, int> inputParams;
   int i_input = 0;
   for (auto &name : fInputTensorNames) {
      if (IsDimInputTensor(name)) {
         auto shape = GetDynamicTensorShape(name);
         for (auto &d : shape) {
            std::string pName = d.param;
            if (d.isParam && inputParams.count(pName) == 0) {
               if (isdecl) rGC += "size_t ";
               rGC += d.param + ",";
               inputParams[pName] = i_input;
            }
         }
      }
      if (isdecl) {
         rGC += GetViewConstType(name) + " const& ";
      }
      rGC += "deviceBuf_" + name + ",";
      i_input++;
   }

   if (fInputTensorNames.size() > 0) rGC.pop_back();
   return rGC;
}

void RModel::GenerateOutput_GPU_ALPAKA() {
   if (fVerbose)
      std::cout << "Generating main inference code for " << fName << std::endl;

   size_t outputSize = fOutputTensorNames.size();
   if (outputSize == 0)
      throw std::runtime_error("sofie: output size=0 are not supported");

   ETensorType eFirstOutputType = GetTensorType(*fOutputTensorNames.begin());
   bool sameOutputTypes = true;
   for (std::string const &name : fOutputTensorNames) {
      if (GetTensorType(name) != eFirstOutputType)
         sameOutputTypes = false;
   }

   auto GetViewConstType = [this](const std::string &name) -> std::string {
      ETensorType type = GetTensorType(name);
      if (type == ETensorType::FLOAT)  return "ViewConstF1D";
      if (type == ETensorType::DOUBLE) return "ViewConstD1D";
      if (type == ETensorType::INT32)  return "ViewConstI321D";
      if (type == ETensorType::INT64)  return "ViewConstI641D";
      if (type == ETensorType::INT8)   return "ViewConstI81D";
      if (IsByteBackedAlpakaTensorType(type))   return "ViewConstUI81D";
      if (IsHalfBackedAlpakaTensorType(type))   return "ViewConstUI161D";
      throw std::runtime_error("sofie: input tensor " + name + " is of an unsupported data type.");
   };

   // Collect deduplicated dynamic dimension parameter names in declaration order
   std::vector<std::string> dynParamNames;
   {
      std::unordered_map<std::string, int> seen;
      for (auto &name : fInputTensorNames) {
         if (IsDimInputTensor(name)) {
            auto shape = GetDynamicTensorShape(name);
            for (auto &d : shape) {
               if (d.isParam && seen.count(d.param) == 0) {
                  dynParamNames.push_back(d.param);
                  seen[d.param] = 1;
               }
            }
         }
      }
   }

   fGC += "\n\n";

   fGC += "void _infer_impl(";
   fGC += GenerateImplSignature_GPU_ALPAKA();
   fGC += "){\n";

   // GPU profiling: _infer_impl is a member of Session, so fProfilingResults
   // is directly accessible without any alias.
   if (fProfile) {
      fGC += RModelProfilerGPU::GenerateBeginInferCode();
   }

   std::set<size_t> fusedGroupsLaunched;
   for (size_t op_idx = 0; op_idx < fOperators.size(); ++op_idx) {
      if (fVerbose)
         std::cout << "Generating code for operator .... " << op_idx << std::endl;

      if (fSkipOperators.count(op_idx)) continue;
      ROperator *op = GetEmittedOperatorAt(op_idx);
      if (op == nullptr) continue;

      auto gIt = fOpToFusionGroupIdx.find(op_idx);
      size_t gIdx = (gIt != fOpToFusionGroupIdx.end()) ? gIt->second : SIZE_MAX;
      bool inFusedGroup = (gIdx != SIZE_MAX) && fEltwiseFusionGroups[gIdx].isFused();

      if (inFusedGroup) {
         // Only emit the fused kernel launch once, at the chain leader
         if (fEltwiseFusionGroups[gIdx].opIndices[0] == op_idx && !fusedGroupsLaunched.count(gIdx)) {
            const auto& grp = fEltwiseFusionGroups[gIdx];
            std::string sfx = grp.suffix();
            std::string kname = "fusedEltwiseKernel" + sfx;
            std::string fusedCode;
            fusedCode += "\n//------ FUSED_ELTWISE_GPU_ALPAKA" + sfx + "\n";
            fusedCode += SP + "{\n";
            fusedCode += SP + SP + "auto const elementsPerThread_fused" + sfx + " = Vec::all(static_cast<Idx>(1));\n";
            fusedCode += SP + SP + "auto const elementsPerGrid_fused" + sfx + " = Vec::all(Idx{" + std::to_string(grp.numElements) + "});\n";
            fusedCode += SP + SP + "auto const workDiv_fused" + sfx + " = sofie_workdiv(elementsPerGrid_fused" + sfx + ");\n";
            std::string pointers;
            for (const auto &in : grp.inputTensors)
               pointers += ", alpaka::getPtrNative(deviceBuf_" + in + ")";
            fusedCode += SP + SP + "auto task_fused" + sfx + " = alpaka::createTaskKernel<Acc>(workDiv_fused" + sfx + ", " + kname +
                   pointers + ", alpaka::getPtrNative(deviceBuf_" + grp.outputTensor +
                   "), static_cast<Idx>(" + std::to_string(grp.numElements) + "));\n";
            fusedCode += SP + SP + "alpaka::enqueue(queue, task_fused" + sfx + ");\n";
            fusedCode += SP + "}\n";
            if (fProfile) {
               // wrap fused group with profiling
               std::string fusedName = "FusedKernel" + sfx;
               fGC += "   // -- GPU Profiling fused group: " + fusedName + " --\n";
               fGC += "   tp_start = std::chrono::steady_clock::now();\n";
               fGC += fusedCode;
               fGC += "   alpaka::wait(queue);\n";
               fGC += "   fProfilingResults[\"" + fusedName + "\"].push_back(\n";
               fGC += "      std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(\n";
               fGC += "         std::chrono::steady_clock::now() - tp_start).count());\n\n";
            } else {
               fGC += fusedCode;
            }
            fusedGroupsLaunched.insert(gIdx);
         }
         // Chain followers: skip — their logic is inside the fused kernel
      } else {
         if (fProfile) {
            fGC += RModelProfilerGPU::GenerateOperatorCode(*op, op_idx);
         } else {
            fGC += op->Generate_GPU_ALPAKA(std::to_string(op_idx));
         }
      }
   }
   // Final wait (no-op when profiling since each op already syncs)
   fGC += "\n\n   alpaka::wait(queue);\n";

   if (fProfile) {
      fGC += RModelProfilerGPU::GenerateEndInferCode();
   }

   fGC += "}\n\n";


   std::string spanDynDecl;
   for (auto &p : dynParamNames)
      spanDynDecl += ", size_t " + p;

   const bool allFloatOutputs = sameOutputTypes && eFirstOutputType == ETensorType::FLOAT;
   if (allFloatOutputs) {
      fGC += "void infer(std::span<ViewConstF1D const> inputs, std::span<ViewF1D> outputs" + spanDynDecl + "){\n";

      {
         fGC += SP + "_infer_impl(";
         bool first = true;
         for (auto &p : dynParamNames) {
            if (!first) fGC += ", ";
            fGC += p;
            first = false;
         }
         for (size_t i = 0; i < fInputTensorNames.size(); i++) {
            if (!first) fGC += ", ";
            fGC += "inputs[" + std::to_string(i) + "]";
            first = false;
         }
         fGC += ");\n";
      }

      // Copy member output buffers into caller-provided output views
      for (size_t i = 0; i < outputSize; i++) {
         std::string tensorName = *(fOutputTensorNames.begin() + i);
         fGC += SP + "alpaka::memcpy(queue, outputs[" + std::to_string(i) + "], deviceBuf_" + tensorName + ");\n";
      }
      fGC += SP + "alpaka::wait(queue);\n";
      fGC += "}\n\n";
   }


   std::string returnType;
   if (outputSize == 1) {
      returnType = "alpaka::Buf<Acc, " + ConvertOutputTypeToString(eFirstOutputType) + ", Dim, Idx>";
   } else if (sameOutputTypes) {
      returnType = "std::array<alpaka::Buf<Acc, " + ConvertOutputTypeToString(eFirstOutputType) +
                   ", Dim, Idx>, " + std::to_string(outputSize) + ">";
   } else {
      returnType = "std::tuple<";
      for (size_t i = 0; i < outputSize; i++) {
         std::string tname = *(fOutputTensorNames.begin() + i);
         returnType += "alpaka::Buf<Acc, " + ConvertOutputTypeToString(GetTensorType(tname)) + ", Dim, Idx>";
         if (i < outputSize - 1) returnType += ",";
      }
      returnType += ">";
   }

   fGC += returnType + " infer(";
   fGC += GenerateInferSignature_GPU_ALPAKA();
   fGC += "){\n";

   // Wrap each typed input buffer in a ViewConstXX, then call _infer_impl
   std::vector<std::string> typedImplArgs;
   for (auto &p : dynParamNames)
      typedImplArgs.push_back(p);
   for (auto &name : fInputTensorNames) {
      std::string viewType = GetViewConstType(name);
      fGC += SP + viewType + " const view_" + name +
             "{alpaka::getPtrNative(deviceBuf_" + name + "), devAcc, alpaka::getExtents(deviceBuf_" + name + ")};\n";
      typedImplArgs.push_back("view_" + name);
   }

   fGC += SP + "_infer_impl(";
   for (size_t i = 0; i < typedImplArgs.size(); i++) {
      if (i > 0) fGC += ", ";
      fGC += typedImplArgs[i];
   }
   fGC += ");\n";

   // Return the member output buffer(s)
   fGC += SP + "return ";
   if (outputSize > 1) fGC += "{";
   for (size_t i = 0; i < outputSize; i++) {
      std::string tensorName = *(fOutputTensorNames.begin() + i);
      fGC += "deviceBuf_" + tensorName;
      if (i < outputSize - 1) fGC += ",";
   }
   if (outputSize > 1) fGC += "}";
   fGC += ";\n";
   fGC += "}\n";
}

void RModel::GenerateSessionCode_GPU_ALPAKA() {

   std::set<SOFIE::OperatorKind> registered_operators;
   std::set<size_t> fusedGroupsEmitted; // tracks which fusion groups have had their struct/decl emitted

   std::set<SOFIE::OperatorKind> single_initialized_operators = {
      SOFIE::OperatorKind::RELU,
      SOFIE::OperatorKind::SIGMOID,
      SOFIE::OperatorKind::TANH,
      SOFIE::OperatorKind::ERF,
      SOFIE::OperatorKind::SOFTMAX,
      SOFIE::OperatorKind::LEAKYRELU,
      SOFIE::OperatorKind::EINSUM,
      SOFIE::OperatorKind::ELU,
      SOFIE::OperatorKind::UNARY_RECIPROCAL,
      SOFIE::OperatorKind::UNARY_SQRT,
      SOFIE::OperatorKind::UNARY_NEG,
      SOFIE::OperatorKind::UNARY_EXP,
      SOFIE::OperatorKind::UNARY_LOG,
      SOFIE::OperatorKind::UNARY_SIN,
      SOFIE::OperatorKind::UNARY_COS,
      SOFIE::OperatorKind::UNARY_ABS,
      SOFIE::OperatorKind::UNARY_SOFTPLUS,
      SOFIE::OperatorKind::UNARY_ATAN,
      SOFIE::OperatorKind::UNARY_FLOOR,
      SOFIE::OperatorKind::NOT,
      SOFIE::OperatorKind::SELU
   };

   bool OpNeedsBlas = false;
   // Quantized sofieBLAS calls are opt-in; without {.quantization = true} at backend
   // construction they throw.
   bool OpNeedsQuantizedBlas = false;

   fGC += "\n//--- ALPAKA Kernels\n";
   for (size_t id = 0; id < fOperators.size(); id++) {
      ROperator *op = GetEmittedOperatorAt(id);
      if (op == nullptr) continue;
      if (op->GetKind() == OperatorKind::GEMM || op->GetKind() == OperatorKind::CONV ||
          op->GetKind() == OperatorKind::QUANTIZED_GEMM || op->GetKind() == OperatorKind::QUANTIZED_CONV) {
         OpNeedsBlas = true;
      }
      if (op->GetKind() == OperatorKind::QUANTIZED_GEMM || op->GetKind() == OperatorKind::QUANTIZED_CONV)
         OpNeedsQuantizedBlas = true;

      auto gIt = fOpToFusionGroupIdx.find(id);
      size_t gIdx = (gIt != fOpToFusionGroupIdx.end()) ? gIt->second : SIZE_MAX;
      bool inFusedGroup = (gIdx != SIZE_MAX) && fEltwiseFusionGroups[gIdx].isFused();

      if (inFusedGroup) {
         // Only emit the fused kernel struct once, at the chain leader.
         if (fEltwiseFusionGroups[gIdx].opIndices[0] == id && !fusedGroupsEmitted.count(gIdx)) {
            const auto& grp = fEltwiseFusionGroups[gIdx];
            std::string sfx = grp.suffix();
            // Each outside input j is loaded once into a<j>, at its broadcast offset.
            const size_t nIn = grp.inputTensors.size();
            auto inputIndex = [&](const std::string &name) {
               return static_cast<size_t>(std::find(grp.inputTensors.begin(), grp.inputTensors.end(), name) -
                                          grp.inputTensors.begin());
            };
            // Returns step k's argument expressions: `chainValue` for the previous step's output,
            // a<j> for an outside input.
            auto argumentsOf = [&](size_t k, const std::string &chainValue) {
               const std::string previous =
                  k == 0 ? "" : std::string(GetEmittedOperatorAt(grp.opIndices[k - 1])->GetOpOutputTensors()[0]);
               std::vector<std::string> args;
               for (const auto &in : GetEmittedOperatorAt(grp.opIndices[k])->GetOpInputTensors()) {
                  const std::string name(in);
                  args.push_back(k > 0 && name == previous ? chainValue : "a" + std::to_string(inputIndex(name)));
               }
               return args;
            };
            auto loads = [&](const std::string &typePrefix) {
               std::string code;
               for (size_t j = 0; j < nIn; ++j) {
                  const std::string type = typePrefix == "T" ? "T" : typePrefix + std::to_string(j);
                  code += SP + SP + SP + type + " const a" + std::to_string(j) + " = in" + std::to_string(j) + "[" +
                          UTILITY::BroadcastOffsetExpression(GetTensorShape(grp.inputTensors[j]), grp.outputShape, "idx") +
                          "];\n";
               }
               return code;
            };
            // A chain whose element type changes (e.g. across a quantization boundary) reads TIn<j>,
            // writes TOut and types each step as the tensor it replaces, so the fused kernel rounds
            // exactly where the separate kernels do.
            const ETensorType inType = GetTensorType(grp.inputTensors[0]);
            bool typeChanges = false;
            for (const auto &in : grp.inputTensors)
               typeChanges |= GetTensorType(in) != inType;
            for (size_t opIdx : grp.opIndices)
               typeChanges |= GetTensorType(std::string(GetEmittedOperatorAt(opIdx)->GetOpOutputTensors()[0])) != inType;
            fGC += "\n//------ FUSED_ELTWISE_KERNEL" + sfx + "\n";
            fGC += "struct FusedEltwiseKernel" + sfx + " {\n";
            if (!typeChanges) {
               std::string params;
               for (size_t j = 0; j < nIn; ++j)
                  params += "T const* __restrict__ in" + std::to_string(j) + ", ";
               fGC += SP + "template<typename TAcc, typename T>\n";
               fGC += SP + "ALPAKA_FN_ACC void operator()(TAcc const& acc, " + params + "T* __restrict__ out, std::size_t n) const {\n";
               fGC += SP + SP + "const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
               fGC += SP + SP + "if (idx < n) {\n";
               fGC += loads("T");
               fGC += SP + SP + SP + "T v = " + GetEmittedOperatorAt(grp.opIndices[0])->GetElementwiseExpr(argumentsOf(0, "")) + ";\n";
               for (size_t k = 1; k < grp.opIndices.size(); ++k)
                  fGC += SP + SP + SP + "v = " + GetEmittedOperatorAt(grp.opIndices[k])->GetElementwiseExpr(argumentsOf(k, "v")) + ";\n";
               fGC += SP + SP + SP + "out[idx] = v;\n";
            } else {
               std::string typenames, params;
               for (size_t j = 0; j < nIn; ++j) {
                  typenames += ", typename TIn" + std::to_string(j);
                  params += "TIn" + std::to_string(j) + " const* __restrict__ in" + std::to_string(j) + ", ";
               }
               fGC += SP + "template<typename TAcc" + typenames + ", typename TOut>\n";
               fGC += SP + "ALPAKA_FN_ACC void operator()(TAcc const& acc, " + params + "TOut* __restrict__ out, std::size_t n) const {\n";
               fGC += SP + SP + "const auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
               fGC += SP + SP + "if (idx < n) {\n";
               fGC += loads("TIn");
               for (size_t k = 0; k < grp.opIndices.size(); ++k) {
                  const ROperator &step = *GetEmittedOperatorAt(grp.opIndices[k]);
                  const std::string v = "v" + std::to_string(k + 1);
                  const std::string expr = step.GetElementwiseExpr(argumentsOf(k, "v" + std::to_string(k)));
                  // A boundary's expression carries its exact type (codes or float).
                  if (step.IsQuantizationBoundary()) {
                     fGC += SP + SP + SP + "const auto " + v + " = " + expr + ";\n";
                     continue;
                  }
                  // Other expressions name the element type T (e.g. Relu's T(0)), which this kernel
                  // has no template parameter for: each step gets its own T, its output type.
                  const std::string stepType =
                     ConvertTypeToString(GetTensorType(std::string(step.GetOpOutputTensors()[0])));
                  fGC += SP + SP + SP + stepType + " " + v + ";\n";
                  fGC += SP + SP + SP + "{ using T = " + stepType + "; " + v + " = " + expr + "; }\n";
               }
               fGC += SP + SP + SP + "out[idx] = static_cast<TOut>(v" + std::to_string(grp.opIndices.size()) + ");\n";
            }
            fGC += SP + SP + "}\n";
            fGC += SP + "}\n";
            fGC += "};\n";
            fusedGroupsEmitted.insert(gIdx);
         }
         // Chain followers: skip (their logic is inside the fused kernel)
      } else {
         if (single_initialized_operators.find(op->GetKind()) != single_initialized_operators.end()) {
            if (registered_operators.find(op->GetKind()) == registered_operators.end()) {
               if (fVerbose)
                  std::cout << "Generating ALPAKA kernel for operator " << toString(op->GetKind()) << std::endl;
               fGC += op->Generate_GPU_Kernel_ALPAKA(std::to_string(id));
               registered_operators.insert(op->GetKind());
            }
         } else {
            if (fVerbose)
               std::cout << "Generating ALPAKA kernel for operator " << toString(op->GetKind()) << std::endl;
            fGC += op->Generate_GPU_Kernel_ALPAKA(std::to_string(id));
         }
      }
   }



   if (fKernelOnly)
      return;

   // define the Session struct (for GNN this is generated in RModel_GNN)
  fGC += "\n\ntemplate <typename tagAcc>\n";
   if (fUseSession) {
      fGC += "struct Session {\n\n";
   }

   // define host and device accelerators
    fGC += "using Idx = std::size_t;\n";
    fGC += "using Dim = alpaka::DimInt<1>;\n";
    fGC += "using Acc = alpaka::TagToAcc<tagAcc, Dim, Idx>;\n";
    fGC += "using DevAcc = alpaka::Dev<Acc>;\n\n";
    fGC += "using QueueProperty = alpaka::NonBlocking;\n";
    fGC += "using QueueAcc = alpaka::Queue<Acc, QueueProperty>;\n\n";
    fGC += "using BufF1D = alpaka::Buf<Acc, float, Dim, Idx>;\n";
    fGC += "using BufD1D = alpaka::Buf<Acc, double, Dim, Idx>;\n";
    fGC += "using BufI81D = alpaka::Buf<Acc, int8_t, Dim, Idx>;\n";
    fGC += "using BufI321D = alpaka::Buf<Acc, int32_t, Dim, Idx>;\n";
    fGC += "using BufI641D = alpaka::Buf<Acc, int64_t, Dim, Idx>;\n";
    fGC += "using BufUI81D = alpaka::Buf<Acc, uint8_t, Dim, Idx>;\n";
    fGC += "using BufUI161D = alpaka::Buf<Acc, uint16_t, Dim, Idx>;\n\n";
    fGC += "// Non-owning device view types (ViewPlainPtr) for the span-based infer interface\n";
    fGC += "using ViewF1D = alpaka::ViewPlainPtr<DevAcc, float, Dim, Idx>;\n";
    fGC += "using ViewConstF1D = alpaka::ViewPlainPtr<DevAcc, const float, Dim, Idx>;\n";
    fGC += "using ViewD1D = alpaka::ViewPlainPtr<DevAcc, double, Dim, Idx>;\n";
    fGC += "using ViewConstD1D = alpaka::ViewPlainPtr<DevAcc, const double, Dim, Idx>;\n";
    fGC += "using ViewI81D = alpaka::ViewPlainPtr<DevAcc, int8_t, Dim, Idx>;\n";
    fGC += "using ViewConstI81D = alpaka::ViewPlainPtr<DevAcc, const int8_t, Dim, Idx>;\n";
    fGC += "using ViewI321D = alpaka::ViewPlainPtr<DevAcc, int32_t, Dim, Idx>;\n";
    fGC += "using ViewConstI321D = alpaka::ViewPlainPtr<DevAcc, const int32_t, Dim, Idx>;\n";
    fGC += "using ViewI641D = alpaka::ViewPlainPtr<DevAcc, int64_t, Dim, Idx>;\n";
    fGC += "using ViewConstI641D = alpaka::ViewPlainPtr<DevAcc, const int64_t, Dim, Idx>;\n";
    fGC += "using ViewUI81D = alpaka::ViewPlainPtr<DevAcc, uint8_t, Dim, Idx>;\n";
    fGC += "using ViewConstUI81D = alpaka::ViewPlainPtr<DevAcc, const uint8_t, Dim, Idx>;\n";
    fGC += "using ViewUI161D = alpaka::ViewPlainPtr<DevAcc, uint16_t, Dim, Idx>;\n";
    fGC += "using ViewConstUI161D = alpaka::ViewPlainPtr<DevAcc, const uint16_t, Dim, Idx>;\n\n";

    fGC += "\nalpaka::Platform<Acc> const platform{};\n";
    fGC += "DevAcc devAcc = alpaka::getDevByIdx(platform, 0);\n";
    fGC += "alpaka::PlatformCpu platformHost{};\n";
    fGC += "alpaka::DevCpu hostAcc = alpaka::getDevByIdx(platformHost, 0);\n";
    fGC += "QueueAcc queue{devAcc};\n";
    fGC += "Idx threadsPerBlock = 256;\n";
    fGC += "\nusing Ext1D = alpaka::Vec<Dim, Idx>;\n";
    fGC += "using Vec = alpaka::Vec<Dim, Idx>;\n";
    if (OpNeedsBlas) {
         fGC += "\n\n// BLAS declarations\n";
         fGC += OpNeedsQuantizedBlas ? "sofieBLAS<tagAcc> blas{queue, BlasOptions{.quantization = true}};\n"
                                     : "sofieBLAS<tagAcc> blas{queue};\n";
    }

   GenerateInitializedTensorInfo_GPU_ALPAKA();
   GenerateGPU_ALPAKA_Buffers();
   GenerateOperatorDeclarations();
   // inject profiling session data member
   if (fProfile) {
      fGC += RModelProfilerGPU::GenerateSessionMembers();
   }

   // Session constructor(s)
   if (fUseSession) {
      std::string sessionName = "Session";

      std::string fileName;
      if (fUseWeightFile) {
         fileName = fName;
         if (fWeightFile == WeightFileType::Text)
            fileName += ".dat";
         if (fWeightFile == WeightFileType::RootBinary)
            fileName += ".root";
         if (fWeightFile == WeightFileType::Binary)
            fileName += ".bin";
      }

      // ---- build constructor body into a temporary string ----
      {
         std::string savedGC = fGC;
         fGC.clear();

         GenerateTemporaryInitializedTensorContainers_GPU_ALPAKA();
         if (fUseWeightFile) {
            fGC += "\n//--- reading weights from file\n";
            ReadInitializedTensorsFromFile(0);
            fGC += "\n";
         }
         MoveInitializedTensorsToBuffers_ALPAKA();
         GenerateDynamicTensorInfo_GPU_ALPAKA();
         for (size_t id = 0; id < fOperators.size(); id++) {
            if (fSkipOperators.count(id)) continue;
            ROperator *op = GetEmittedOperatorAt(id);
            if (op == nullptr) continue;
            fGC += op->GenerateInitCode_GPU_ALPAKA();
            if (op->GetKind() == OperatorKind::GEMM || op->GetKind() == OperatorKind::CONV) {
               // GetBlasConfigs() returns one entry per distinct GEMM call shape the
               // operator's Generate_GPU_ALPAKA() will issue (usually one; a low-rank
               // factorized Gemm issues two chained calls of different shapes and so
               // needs two configs registered).
               for (auto &blasCfg : op->GetBlasConfigs()) {
                  if (!blasCfg.empty())
                     fGC += "\nblas.addOperationConfig(" + blasCfg + ");\n";
               }
            }
         }
         fGC += "\nalpaka::wait(queue);\n";

         std::string ctorBody = fGC;
         fGC = savedGC;

         // ---- public constructors with inlined body ----
         fGC += "public:\n";

         // (1) default-queue constructor
         if (fUseWeightFile)
            fGC += "\n\n" + sessionName + "(std::string filename = \"" + fileName + "\"";
         else
            fGC += "\n\n" + sessionName + "(std::string filename = \"\"";
         for (auto &p : fShapeParams) {
            fGC += ",\n";
            fGC += "        size_t " + p.first + " = " + p.second;
         }
         fGC += ") {\n";
         fGC += ctorBody;
         fGC += "}\n\n";

         // (2) external-queue constructor
         if (fUseWeightFile)
            fGC += sessionName + "(QueueAcc& extQueue, std::string filename = \"" + fileName + "\"";
         else
            fGC += sessionName + "(QueueAcc& extQueue, std::string filename = \"\"";
         for (auto &p : fShapeParams) {
            fGC += ",\n";
            fGC += "        size_t " + p.first + " = " + p.second;
         }
         fGC += ")\n    : queue(extQueue)";
         if (OpNeedsBlas)
            fGC += OpNeedsQuantizedBlas ? ", blas(queue, BlasOptions{.quantization = true})" : ", blas(queue)";
         fGC += "\n{\n";
         fGC += ctorBody;
         fGC += "}\n\n";
      }
   }

   registered_operators.clear();
   fusedGroupsEmitted.clear();

   for (size_t id = 0; id < fOperators.size(); id++) {
      ROperator *op = GetEmittedOperatorAt(id);
      if (op == nullptr) continue;
      // As in the kernel-struct loop above: fused activation ops must still declare their
      // member variable even though their Generate_GPU_ALPAKA call is skipped.

      auto gIt = fOpToFusionGroupIdx.find(id);
      size_t gIdx = (gIt != fOpToFusionGroupIdx.end()) ? gIt->second : SIZE_MAX;
      bool inFusedGroup = (gIdx != SIZE_MAX) && fEltwiseFusionGroups[gIdx].isFused();

      if (inFusedGroup) {
         if (fEltwiseFusionGroups[gIdx].opIndices[0] == id && !fusedGroupsEmitted.count(gIdx)) {
            std::string sfx = fEltwiseFusionGroups[gIdx].suffix();
            fGC += SP + "FusedEltwiseKernel" + sfx + " fusedEltwiseKernel" + sfx + ";\n";
            fusedGroupsEmitted.insert(gIdx);
         }
      } else {
         if (single_initialized_operators.find(op->GetKind()) != single_initialized_operators.end()) {
            if (registered_operators.find(op->GetKind()) == registered_operators.end()) {
               if (fVerbose)
                  std::cout << "Declaring ALPAKA kernel for operator " << toString(op->GetKind()) << std::endl;
               fGC += op->Generate_GPU_Kernel_Definitions_ALPAKA(std::to_string(id));
               registered_operators.insert(op->GetKind());
            }
         } else {
            if (fVerbose)
               std::cout << "Declaring ALPAKA kernel for operator " << toString(op->GetKind()) << std::endl;
            fGC += op->Generate_GPU_Kernel_Definitions_ALPAKA(std::to_string(id));
         }
      }
   }

   GenerateOutput_GPU_ALPAKA();


   // emit resetState() — zeros all intermediate tensors to reset model state
   if (fUseSession) {
      fGC += "\nvoid resetState(QueueAcc& queue) {\n";
      for (auto &i : fIntermediateTensorInfos) {
         if (fFusionIntermediateTensors.count(i.first)) continue;
         // Use-based buffer emission drops intermediates with no recorded use;
         // only tensors that actually received a deviceBuf_ can be reset.
         if (fAlpakaDeclaredIntermediateBuffers.count(i.first) == 0) continue;
         fGC += SP + "alpaka::memset(queue, deviceBuf_" + i.first + ", 0);\n";
      }
      fGC += SP + "alpaka::wait(queue);\n";
      fGC += "}\n";
   }

   // inject GPU profiling utility functions and memory report inside Session struct
   if (fProfile && fUseSession) {
      fGC += RModelProfilerGPU::GenerateUtilityFunctions();
      auto memInfo = RModelProfilerGPU::ComputeMemoryInfo(*this);
      fGC += RModelProfilerGPU::GenerateMemoryReport(memInfo);
   }

   if (fUseSession && !fIsGNNComponent) {
      fGC += "};   // end of Session\n";
   }
}

void RModel::GenerateGPU_ALPAKA(std::underlying_type_t<Options> options, int batchSize, bool verbose) {
   fProfile = static_cast<bool>(options & static_cast<std::underlying_type_t<Options>>(Options::kProfile));
   fVerbose = true;
   fBatchSize = batchSize;

   if (fProfile)
      RModelProfilerGPU::AddNeededStdLibs(*this);

   if (static_cast<std::underlying_type_t<Options>>(Options::kKernelOnly) & options) {
      fKernelOnly = true;
      fUseSession = false;
      fUseWeightFile = false;
      fWeightFile = WeightFileType::None;
   }
   if (static_cast<std::underlying_type_t<Options>>(Options::kNoSession) & options) {
      fUseSession = false;
      fWeightFile = WeightFileType::None;
   }
   if (static_cast<std::underlying_type_t<Options>>(Options::kNoWeightFile) & options) {
      fUseWeightFile = false;
      fWeightFile = WeightFileType::None;
   }
   if (static_cast<std::underlying_type_t<Options>>(Options::kRootBinaryWeightFile) & options) {
      fUseWeightFile = true;
      fWeightFile = WeightFileType::RootBinary;
   }
   if (static_cast<std::underlying_type_t<Options>>(Options::kBinaryWeightFile) & options) {
      fUseWeightFile = true;
      fWeightFile = WeightFileType::Binary;
   }
   if (static_cast<std::underlying_type_t<Options>>(Options::kTextWeightFile) & options) {
      fUseWeightFile = true;
      fWeightFile = WeightFileType::Text;
   }
   const auto explicitWeightPolicy = static_cast<std::underlying_type_t<Options>>(Options::kNoWeightFile) |
                                     static_cast<std::underlying_type_t<Options>>(Options::kRootBinaryWeightFile) |
                                     static_cast<std::underlying_type_t<Options>>(Options::kBinaryWeightFile) |
                                     static_cast<std::underlying_type_t<Options>>(Options::kTextWeightFile);
   if (fUseWeightFile && !fUseSession) {
      throw std::runtime_error(
          "sofie: RModel::Generate: cannot use a separate weight file without generating a Session class");
   }

   if (static_cast<std::underlying_type_t<Options>>(Options::kGNN) & options ||
       static_cast<std::underlying_type_t<Options>>(Options::kGNNComponent) & options)
      throw std::runtime_error("SOFIE GPU does not yet supports GNN Inference.");

   if (static_cast<std::underlying_type_t<Options>>(Options::kLowRankFactorize) & options)
      fLowRankFactorize = true;

   Initialize(batchSize, verbose);
   const auto explicitFileWeightPolicy =
      static_cast<std::underlying_type_t<Options>>(Options::kRootBinaryWeightFile) |
      static_cast<std::underlying_type_t<Options>>(Options::kBinaryWeightFile) |
      static_cast<std::underlying_type_t<Options>>(Options::kTextWeightFile);
   if ((options & explicitFileWeightPolicy) != 0)
      fUseWeightFile = true;
   ModelPluginsPrepareGeneration(*this, EGenerationTarget::ALPAKA);
   if ((options & explicitWeightPolicy) == 0)
      SelectDefaultWeightFile();
   if (fWeightFile == WeightFileType::Binary)
      AddNeededCustomHeader("SOFIE/RWeightFile.hxx");
   FuseGemmActivations_GPU();   // must run before elementwise fusion (redirects tensors)
   ComputeEltwiseFusionGroups();

   std::string hgname;
   if (!fIsSubGraph) {
      fGC.clear();
      GenerateHeaderInfo_GPU_ALPAKA(hgname);
   }

   if (fVerbose)
      std::cout << "generate Main session code - model  " << fName << std::endl;

   GenerateSessionCode_GPU_ALPAKA();

   if (!fIsSubGraph) {
      fGC += ("} //SOFIE_" + fName + "\n");
      fGC += "\n#endif  // " + hgname + "\n";
      // Support code goes at global scope, ahead of the model namespace, and may depend on what
      // the model code calls, so it is inserted once that code exists.
      const auto support = ModelPluginsSupportCode(*this, fGC);
      const auto modelNamespace = fGC.find("\nnamespace SOFIE_" + fName + "{\n");
      if (!support.empty() && modelNamespace != std::string::npos)
         fGC.insert(modelNamespace, support);
   }
}

void RModel::MoveInitializedTensorsToBuffers_ALPAKA(){
      for (auto &i : fInitializedTensors) {
         if (i.second.IsNotWritable())  continue;
         const auto type = i.second.type();
         if (type != ETensorType::FLOAT && type != ETensorType::INT32 && type != ETensorType::INT64 &&
             type != ETensorType::INT8 && !IsByteBackedAlpakaTensorType(type) && !IsHalfBackedAlpakaTensorType(type))
            continue;
         std::string tensor_name = "tensor_" + i.first;
         auto length = ConvertShapeToLength(i.second.shape());
         std::string slength = std::to_string(length);
         // Use the 3-argument createView(dev, container, extent) which calls std::data()
         // internally — works for both std::vector and raw C arrays.
         fGC += "     auto hostBuf_"+i.first+" = alpaka::createView(hostAcc, tensor_"+i.first+", " + slength + ");\n";
         fGC += "     alpaka::memcpy(queue, deviceBuf_"+i.first+", hostBuf_"+i.first+");\n";
   }
  }

} // namespace SOFIE

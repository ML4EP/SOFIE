#include "SOFIE/quantization/handlers/RQuantization_Handlers.hxx"

#include "SOFIE/ROperator_Gemm.hxx"
#include "SOFIE/quantization/handlers/RQuantization_HandlerSupport.hxx"
#include "SOFIE/quantization/lowered/ROperator_QuantizedDenseLinear.hxx"

#include <bit>

namespace SOFIE {

namespace {

// Returns the BF16 bit pattern of float(value) when BF16 holds it exactly.
std::optional<std::uint16_t> ExactBf16(double value)
{
   const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(value));
   if ((bits & 0xFFFFu) != 0)
      return std::nullopt;
   return static_cast<std::uint16_t>(bits >> 16);
}

// Plan derived from the graph and shared by the Decide queries and Lower, so every form
// offered to Decide is one Lower can build.
struct DensePlan {
   EQuantGemmFamily family = EQuantGemmFamily::Int8;
   std::size_t batch = 1, M = 0, N = 0, K = 0;
   bool weightConstant = false;
   bool weightNK = true;   // weight stored as [.., N, K]; a constant [K, N] is re-laid out
   QuantSpec x, w;

   const QuantGemmTraits &Traits() const { return GemmTraits(family); }
};

const ROperator_Gemm<float> &GemmOf(const QuantContext &ctx)
{
   return dynamic_cast<const ROperator_Gemm<float> &>(ctx.op.op);
}

std::optional<DensePlan> PlanDense(const QuantContext &ctx)
{
   const auto &gemm = GemmOf(ctx);
   if (ctx.op.InputCount() < 2 || gemm.GetTransA() != 0)
      return std::nullopt;
   const auto &xs = ctx.op.InputState(0), &ws = ctx.op.InputState(1);
   if (!xs.HasGrid() || !ws.HasGrid())
      return std::nullopt;
   DensePlan plan;
   plan.x = *xs.spec;
   plan.w = *ws.spec;
   const auto &graph = ctx.Graph();
   const auto xShape = graph.Shape(ctx.op.Input(0));
   const auto wShape = graph.Shape(ctx.op.Input(1));
   if (xShape.size() < 2 || wShape.size() < 2)
      return std::nullopt;
   plan.weightConstant = ws.constant;
   const bool transB = gemm.GetTransB() != 0;
   plan.K = xShape.back();
   if (plan.weightConstant) {
      // A [K, N] or [N, K] weight shared by every row of X (leading X dims folded into M).
      if (wShape.size() != 2)
         return std::nullopt;
      plan.weightNK = transB;
      plan.N = transB ? wShape[0] : wShape[1];
      if ((transB ? wShape[1] : wShape[0]) != plan.K)
         return std::nullopt;
      plan.M = ConvertShapeToLength(xShape) / plan.K;
   } else {
      // Two runtime operands: a batched product with B already [.., N, K] (the batched
      // MatMul canonicalisation re-permutes its Transpose and sets transB).
      if (!transB || wShape.size() != xShape.size())
         return std::nullopt;
      for (std::size_t i = 0; i + 2 < xShape.size(); ++i)
         if (xShape[i] != wShape[i])
            return std::nullopt;
      plan.M = xShape[xShape.size() - 2];
      plan.N = wShape[wShape.size() - 2];
      if (wShape.back() != plan.K)
         return std::nullopt;
      plan.batch = ConvertShapeToLength(xShape) / (plan.M * plan.K);
   }

   const auto family = SelectGemmFamily(plan.x, plan.w);
   if (!family)
      return std::nullopt;
   plan.family = *family;
   if (!plan.Traits().integerAccumulate)
      return plan;
   // Integer families: the weight symmetric, per-tensor or per output channel.
   for (std::size_t c = 0; c < std::max<std::size_t>(plan.w.ChannelCount(), 1); ++c)
      if (plan.w.ZeroPoint(c) != 0)
         return std::nullopt;
   if (!plan.w.IsPerTensor()) {
      const int outputAxis = plan.weightNK ? 0 : 1;
      if (!plan.weightConstant || plan.w.axis != outputAxis || plan.w.ChannelCount() != plan.N)
         return std::nullopt;
   }
   // The input zero point is corrected through the weight's column sums, a constant.
   if (plan.x.ZeroPoint() != 0 && !plan.weightConstant)
      return std::nullopt;
   return plan;
}

// Returns true when the Gemm's C is a residual: a runtime tensor of Y's shape (a bias-free MatMul
// and the Add that follows it, fused by the parser), which families with addsResidual add in the
// epilogue.
bool IsResidual(const QuantContext &ctx, const DensePlan &plan)
{
   if (!plan.Traits().addsResidual || ctx.op.InputCount() < 3 || ctx.op.Input(2).empty())
      return false;
   const auto &graph = ctx.Graph();
   return !graph.IsConstant(ctx.op.Input(2)) && graph.Shape(ctx.op.Input(2)) == graph.Shape(ctx.op.Output(0));
}

// Returns true when the Gemm may absorb a following residual Add: families with addsResidual,
// when C is not already a residual.
bool AbsorbsResidual(const QuantContext &ctx, const DensePlan &plan)
{
   return plan.Traits().addsResidual && !IsResidual(ctx, plan);
}

std::string FusedEpilogueName(bool bias, bool relu)
{
   if (bias)
      return relu ? "Epilogue::ReluBias" : "Epilogue::Bias";
   return relu ? "Epilogue::Relu" : "Epilogue::Default";
}

// Returns the weight codes as [N, K], re-laid out from a [K, N] constant when needed.
std::vector<double> WeightNK(const QuantContext &ctx, const std::string &tensor, const DensePlan &plan)
{
   auto codes = ReadCodes(ctx, tensor);
   if (plan.weightNK)
      return codes;
   std::vector<double> nk(codes.size());
   for (std::size_t k = 0; k < plan.K; ++k)
      for (std::size_t n = 0; n < plan.N; ++n)
         nk[n * plan.K + k] = codes[k * plan.N + n];
   return nk;
}

} // namespace

std::optional<QuantAbsorption> DenseLinearHandler::AbsorbConsumers(const QuantContext &ctx) const
{
   const auto plan = PlanDense(ctx);
   if (!plan)
      return std::nullopt;
   auto epilogue = FindAbsorbableEpilogue(ctx, ctx.op.Output(0), AbsorbsResidual(ctx, *plan));
   if (!epilogue)
      return std::nullopt;
   return epilogue->absorption;
}

QuantForms DenseLinearHandler::AcceptedInputForms(const QuantContext &ctx, std::size_t input) const
{
   // X, W, and a residual: C when it is one, or the absorbed Add's (side input 0, after the
   // operator's own inputs); a constant C (the bias) is read as float.
   const auto plan = PlanDense(ctx);
   if (!plan)
      return {EQuantForm::Float};
   const bool residual = (input == 2 && IsResidual(ctx, *plan)) || input >= ctx.op.InputCount();
   if (input > 1 && !residual)
      return {EQuantForm::Float};
   return {EQuantForm::Codes, EQuantForm::Float};
}

QuantForms DenseLinearHandler::OfferedOutputForms(const QuantContext &ctx, std::size_t, const QuantSpec &target) const
{
   if (ctx.negotiation == nullptr || !IsKernelGrid(target) || !PlanDense(ctx))
      return {EQuantForm::Float};
   if (ctx.negotiation->Binding(ctx.op.Input(0)).form != EQuantForm::Codes ||
       ctx.negotiation->Binding(ctx.op.Input(1)).form != EQuantForm::Codes)
      return {EQuantForm::Float};
   return {EQuantForm::Codes, EQuantForm::Snapped, EQuantForm::Float};
}

bool DenseLinearHandler::Lower(const QuantContext &ctx, const LoweringDecision &decision, QuantRewriter &rewriter) const
{
   const auto plan = PlanDense(ctx);
   if (!plan)
      return Decline(ctx, "dense-linear: operands no longer form a lowerable plan");
   if (decision.inputs.size() < 2 || decision.outputs.size() != 1)
      return Decline(ctx, "dense-linear: unexpected operand count");
   if (decision.inputs[0].form != EQuantForm::Codes || decision.inputs[1].form != EQuantForm::Codes)
      return Decline(ctx, "dense-linear: input or weight is not carried as codes (" + decision.inputs[0].tensor + ", " +
                             decision.inputs[1].tensor + ")");
   const auto &gemm = GemmOf(ctx);
   const std::string name = ctx.op.Output(0) + "_qdense";
   const double alpha = gemm.GetAlpha();
   const auto &traits = plan->Traits();
   if (traits.scalesInLibrary && alpha != 1.0)
      return Decline(ctx, std::string(traits.label) + " Gemm with alpha != 1");

   QuantizedDenseLinearConfig config;
   config.family = plan->family;
   config.batch = plan->batch;
   config.M = plan->M;
   config.N = plan->N;
   config.K = plan->K;
   config.strideX = static_cast<long long>(plan->M * plan->K);
   config.strideW = plan->batch > 1 ? static_cast<long long>(plan->N * plan->K) : 0;
   config.strideY = static_cast<long long>(plan->M * plan->N);
   config.x = decision.inputs[0].tensor;
   config.y = decision.outputs[0].tensor;
   // sofieBLAS runs shapes the vendor kernels reject correctly on its native kernels, which are
   // much slower; the report records this to explain a slow layer.
   if (plan->K % traits.kAlignment != 0 || plan->N % traits.nAlignment != 0)
      ctx.report.Record("lower", ctx.op.op.Name(),
                        "K=" + std::to_string(plan->K) + " N=" + std::to_string(plan->N) +
                           " are not vendor-aligned; sofieBLAS may run this layer on its native kernels");

   // The weight as [N, K] codes.
   const std::string weight = decision.inputs[1].tensor;
   config.w = weight;
   std::vector<std::int64_t> columnSums;
   if (plan->weightConstant) {
      const auto nk = WeightNK(ctx, weight, *plan);
      if (traits.integerAccumulate && plan->x.ZeroPoint() != 0) {
         columnSums.assign(plan->N, 0);
         for (std::size_t n = 0; n < plan->N; ++n)
            for (std::size_t k = 0; k < plan->K; ++k)
               columnSums[n] += static_cast<std::int64_t>(nk[n * plan->K + k]);
      }
      if (!plan->weightNK) {
         config.w = weight + "_nk";
         rewriter.AddConstant(config.w, traits.operandType, {plan->N, plan->K}, PackCodes(traits.operandType, nk));
      }
   }

   // C: a residual, or the bias, beta * C, one value per output column from a constant. The
   // Gemm's own steps, its residual C and then its parse-fused Relu, precede the absorbed ones.
   std::vector<double> bias;
   std::vector<QuantEpilogueStep> ownSteps;
   if (IsResidual(ctx, *plan)) {
      ownSteps.push_back(QuantEpilogueStep::Residual(decision.inputs[2], gemm.GetBeta()));
   } else if (ctx.op.InputCount() > 2 && !ctx.op.Input(2).empty()) {
      const auto &c = decision.inputs[2];
      if (c.form == EQuantForm::Codes || !ctx.Graph().IsConstant(c.tensor))
         return Decline(ctx, "bias " + c.tensor + " is not a float constant");
      const auto values = ReadConstant<float>(ctx, c.tensor);
      if (values.size() != plan->N)
         return Decline(ctx, "bias " + c.tensor + " is not one value per output column");
      bias.resize(plan->N);
      for (std::size_t n = 0; n < plan->N; ++n)
         bias[n] = static_cast<double>(gemm.GetBeta()) * values[n];
   }
   if (gemm.GetActivationType() == EActivationType::RELU)
      ownSteps.push_back(QuantEpilogueStep::Relu());
   else if (gemm.GetActivationType() != EActivationType::UNDEFINED)
      return Decline(ctx, "fused activation other than Relu");

   // The epilogue: the Gemm's own steps, what it absorbed, the decided form.
   std::optional<AbsorbedEpilogue> absorbed;
   if (decision.absorption)
      absorbed = FindAbsorbableEpilogue(ctx, ctx.op.Output(0), AbsorbsResidual(ctx, *plan));
   const std::vector<QuantBinding> sideInputs(
      decision.inputs.begin() + static_cast<std::ptrdiff_t>(std::min(decision.inputs.size(), ctx.op.InputCount())),
      decision.inputs.end());
   if (absorbed && sideInputs.size() != absorbed->absorption.sideInputs.size())
      return Decline(ctx, "dense-linear: the absorbed residual has no decided binding");
   config.store = StorePlanFor(decision.outputs[0], absorbed, sideInputs);
   config.store.steps.insert(config.store.steps.begin(), ownSteps.begin(), ownSteps.end());

   // The library's codes-output epilogue, when the stored value is exactly its arithmetic: a
   // residual first (the call's C), then a plain store. It reads the fused alpha, beta and
   // offset; the accumulate path reads the scales, column sums and bias.
   QuantStorePlan afterResidual = config.store;
   const bool residualFirst =
      !config.store.steps.empty() && config.store.steps.front().kind == QuantEpilogueStep::Kind::Residual;
   if (residualFirst)
      afterResidual.steps.erase(afterResidual.steps.begin());
   std::optional<QuantGemmFusedResidual> residualC;
   if (residualFirst && config.store.spec) {
      const auto &step = config.store.steps.front();
      if (step.residual.form == EQuantForm::Codes && step.residual.spec)
         residualC = QuantGemmFusedResidualFor(plan->Traits(), *step.residual.spec, step.residualScale,
                                               *config.store.spec);
   }
   bool fusedOutput = traits.fusedCodesOutput && afterResidual.IsPlainCodes(traits.operandType) &&
                      (plan->batch == 1 || (traits.fusedBatched && plan->w.IsPerTensor())) &&
                      (!config.store.Residual() || residualC);
   bool fusedRelu = false;
   for (const auto &step : afterResidual.steps)
      fusedRelu |= step.kind == QuantEpilogueStep::Kind::Relu;

   const double sx = plan->x.Scale();
   auto weightScale = [&](std::size_t n) { return plan->w.IsPerTensor() ? plan->w.Scale() : plan->w.Scale(n); };

   // The fused epilogue's offset: bias minus the zero-point corrections, in output units (over
   // sY), or in real units when the library applies the scales, sY last.
   std::vector<double> fusedOffset;
   const double residualOffset = residualC ? residualC->offset : 0.0;
   if (fusedOutput && (!bias.empty() || !columnSums.empty() || residualOffset != 0.0)) {
      const double sy = traits.scalesInLibrary ? 1.0 : config.store.spec->Scale();
      fusedOffset.resize(plan->N);
      for (std::size_t n = 0; n < plan->N; ++n) {
         const double correction = columnSums.empty() ? 0.0
                                                      : alpha * sx * weightScale(n) *
                                                           static_cast<double>(plan->x.ZeroPoint()) *
                                                           static_cast<double>(columnSums[n]);
         fusedOffset[n] = ((bias.empty() ? 0.0 : bias[n]) - correction) / sy + residualOffset;
      }
   }
   // An exact-only family fuses when the epilogue's float arithmetic is the store's: unit alpha
   // (acc + offset is then the float sum the epilogue kernel rounds; a family with the scales in
   // the library applies them on both paths, and the plain store made its 1 / sY exact) and an
   // offset that its bias type holds unchanged.
   if (fusedOutput && traits.fusedExactOnly) {
      const auto &out = *config.store.spec;
      fusedOutput = traits.scalesInLibrary ||
                    (plan->w.IsPerTensor() && alpha * sx * plan->w.Scale() / out.Scale() == 1.0);
      for (std::size_t n = 0; fusedOutput && n < fusedOffset.size(); ++n) {
         const double asFloat = static_cast<double>(static_cast<float>(fusedOffset[n]));
         fusedOutput = traits.fusedBiasType == ETensorType::BFLOAT16
                          ? ExactBf16(asFloat).has_value()
                          : QuantDecodeCode(out, QuantEncodeValue(out, asFloat, 0), 0) == asFloat;
      }
   }
   if (fusedOutput && residualC)
      config.fusedBeta = residualC->beta;

   // Per-element scale: folded here, unless the library applies the operand scales.
   if (traits.scalesInLibrary) {
      config.scale = 1.0;
      config.scaleX = name + "_sx";
      config.scaleW = name + "_sw";
      rewriter.AddConstant(config.scaleX, ETensorType::FLOAT, {1}, ToBuffer(std::vector<float>{static_cast<float>(sx)}));
      rewriter.AddConstant(config.scaleW, ETensorType::FLOAT, {1},
                           ToBuffer(std::vector<float>{static_cast<float>(plan->w.Scale())}));
   } else if (plan->w.IsPerTensor()) {
      config.scale = alpha * sx * plan->w.Scale();
   } else if (!fusedOutput) {
      std::vector<float> scales(plan->N);
      for (std::size_t n = 0; n < plan->N; ++n)
         scales[n] = static_cast<float>(alpha * sx * weightScale(n));
      config.weightScales = name + "_scales";
      rewriter.AddConstant(config.weightScales, ETensorType::FLOAT, {plan->N}, ToBuffer(scales));
   }

   if (fusedOutput) {
      const double sy = config.store.spec->Scale();
      const bool hasOffset = !fusedOffset.empty();
      if (hasOffset) {
         config.fusedBias = name + "_fused_bias";
         if (traits.fusedBiasType == ETensorType::FLOAT) {
            std::vector<float> offset(fusedOffset.begin(), fusedOffset.end());
            rewriter.AddConstant(config.fusedBias, ETensorType::FLOAT, {plan->N}, ToBuffer(offset));
         } else if (traits.fusedBiasType == ETensorType::BFLOAT16) {
            // BF16 bit patterns, which the checks above made exact.
            std::vector<std::uint16_t> bits(plan->N);
            for (std::size_t n = 0; n < plan->N; ++n)
               bits[n] = *ExactBf16(fusedOffset[n]);
            rewriter.AddConstant(config.fusedBias, ETensorType::BFLOAT16, {plan->N}, ToBuffer(bits));
         } else {
            // Codes on the output grid, which the checks above made exact.
            std::vector<double> codes(plan->N);
            for (std::size_t n = 0; n < plan->N; ++n)
               codes[n] = QuantEncodeValue(*config.store.spec, fusedOffset[n], 0);
            rewriter.AddConstant(config.fusedBias, traits.fusedBiasType, {plan->N},
                                 PackCodes(traits.fusedBiasType, codes));
         }
      }
      if (traits.scalesInLibrary) {
         // The call applies sX and sW itself and multiplies by 1 / sY before its store.
         config.fusedAlpha = alpha;
         config.scaleD = name + "_sd";
         rewriter.AddConstant(config.scaleD, ETensorType::FLOAT, {1},
                              ToBuffer(std::vector<float>{static_cast<float>(1.0 / sy)}));
      } else if (plan->w.IsPerTensor()) {
         config.fusedAlpha = alpha * sx * plan->w.Scale() / sy;
      } else {
         std::vector<float> alphas(plan->N);
         for (std::size_t n = 0; n < plan->N; ++n)
            alphas[n] = static_cast<float>(alpha * sx * weightScale(n) / sy);
         config.fusedAlphaVector = name + "_fused_alpha";
         rewriter.AddConstant(config.fusedAlphaVector, ETensorType::FLOAT, {plan->N}, ToBuffer(alphas));
      }
      config.fusedEpilogue = FusedEpilogueName(hasOffset, fusedRelu);
   } else {
      if (!columnSums.empty()) {
         std::vector<std::int32_t> sums(columnSums.begin(), columnSums.end());
         config.inputZeroPoint = plan->x.ZeroPoint();
         config.columnSums = name + "_colsum";
         rewriter.AddConstant(config.columnSums, ETensorType::INT32, {plan->N}, ToBuffer(sums));
      }
      if (!bias.empty()) {
         std::vector<float> values(bias.begin(), bias.end());
         config.bias = name + "_bias";
         rewriter.AddConstant(config.bias, ETensorType::FLOAT, {plan->N}, ToBuffer(values));
      }
      // The accumulator for the epilogue kernel.
      config.accumulator = name + "_acc";
      rewriter.AddScratch(config.accumulator, traits.accumulatorType, {plan->batch * plan->M * plan->N});
   }

   auto op = std::make_unique<ROperator_QuantizedDenseLinear>(std::move(config));
   op->fName = ctx.op.op.Name();
   rewriter.Replace(ctx.op.index, std::move(op));
   return true;
}

} // namespace SOFIE

#ifndef SOFIE_ROPERATOR_RESIZE
#define SOFIE_ROPERATOR_RESIZE

#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator.hxx"
#include "SOFIE/RModel.hxx"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace SOFIE {

struct RAttributes_Resize {
   std::string mode = "nearest";
   std::string coordinate_transformation_mode = "half_pixel";
   std::string nearest_mode = "round_prefer_floor";
   std::string keep_aspect_ratio_policy = "stretch";
   int antialias = 0;
   std::vector<int64_t> axes;
   std::vector<float> scales; // only for Upsample with opset < 9, where the scales are an attribute
};

/// ONNX Resize (and Upsample) for constant scales or sizes, with nearest or linear interpolation.
/// The input positions and the weights are computed here, and written as tables in the generated code.
template <typename T>
class ROperator_Resize final : public ROperator {

private:
   /// Mapping of the elements of a resized axis of the output to the ones of the input
   struct AxisMap {
      size_t axis;
      std::vector<size_t> low;    // input element (nearest), or the one before the position (linear)
      std::vector<size_t> high;   // the one after the position (linear)
      std::vector<float> weight;  // weight of the high element (linear)
   };

   RAttributes_Resize fAttr;
   std::string fNX;
   std::string fNScales;
   std::string fNSizes;
   std::string fNY;
   std::vector<Dim> fShapeX;
   std::vector<Dim> fShapeY;
   std::vector<AxisMap> fAxisMaps;

   /// Position in the input of element i of the output. Single precision, as in ONNX Runtime.
   float InputPosition(size_t i, size_t sizeIn, size_t sizeOut, float scale) const
   {
      const std::string &mode = fAttr.coordinate_transformation_mode;
      const float x = static_cast<float>(i);
      if (mode == "asymmetric")
         return x / scale;
      if (mode == "align_corners")
         return sizeOut == 1 ? 0.f : x * static_cast<float>(sizeIn - 1) / static_cast<float>(sizeOut - 1);
      if (mode == "pytorch_half_pixel" && sizeOut == 1)
         return 0.f;
      return (x + 0.5f) / scale - 0.5f;
   }

   float NearestPosition(float x) const
   {
      const std::string &mode = fAttr.nearest_mode;
      if (mode == "floor")
         return std::floor(x);
      if (mode == "ceil")
         return std::ceil(x);
      // A halfway position can be slightly off after the division (3.4999998 instead of 3.5), so use the same
      // tolerance as ONNX Runtime
      const float low = std::floor(x);
      if (std::abs(x - low - 0.5f) < 1e-6f)
         return mode == "round_prefer_ceil" ? low + 1.f : low;
      return std::round(x);
   }

   AxisMap MakeAxisMap(size_t axis, size_t sizeIn, size_t sizeOut, float scale) const
   {
      AxisMap map;
      map.axis = axis;
      const float last = static_cast<float>(sizeIn - 1);
      for (size_t i = 0; i < sizeOut; i++) {
         const float x = InputPosition(i, sizeIn, sizeOut, scale);
         if (fAttr.mode == "nearest") {
            map.low.push_back(static_cast<size_t>(std::clamp(NearestPosition(x), 0.f, last)));
         } else {
            const float position = std::clamp(x, 0.f, last);
            const size_t low = static_cast<size_t>(position);
            map.low.push_back(low);
            map.high.push_back(std::min(low + 1, sizeIn - 1));
            map.weight.push_back(position - static_cast<float>(low));
         }
      }
      return map;
   }

   void CheckAttributes() const
   {
      auto check = [](const std::string &name, const std::string &value, const std::vector<std::string> &supported) {
         if (std::find(supported.begin(), supported.end(), value) == supported.end())
            throw std::runtime_error("SOFIE Resize Op: " + name + " = " + value + " is not supported");
      };
      check("mode", fAttr.mode, {"nearest", "linear"});
      check("coordinate_transformation_mode", fAttr.coordinate_transformation_mode,
            {"half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric"});
      check("nearest_mode", fAttr.nearest_mode, {"round_prefer_floor", "round_prefer_ceil", "floor", "ceil"});
      check("keep_aspect_ratio_policy", fAttr.keep_aspect_ratio_policy, {"stretch"});
      if (fAttr.antialias != 0)
         throw std::runtime_error("SOFIE Resize Op: antialias is not supported");
   }

   /// Weighted sum of the input elements around the position, one resized axis after the other
   std::string LinearExpression(const std::string &offset, const std::vector<std::string> &strides, size_t k = 0) const
   {
      if (k == fAxisMaps.size())
         return "tensor_" + fNX + "[" + offset + "]";
      const std::string d = std::to_string(fAxisMaps[k].axis);
      const std::string stride = " * (" + strides[fAxisMaps[k].axis] + ")";
      return "(1.f - weight" + d + "[i" + d + "]) * (" +
             LinearExpression(offset + " + low" + d + "[i" + d + "]" + stride, strides, k + 1) + ") + weight" + d +
             "[i" + d + "] * (" + LinearExpression(offset + " + high" + d + "[i" + d + "]" + stride, strides, k + 1) +
             ")";
   }

public:
   ROperator_Resize() {}

   ROperator_Resize(RAttributes_Resize attr, const std::string &nameX, const std::string &nameScales,
                    const std::string &nameSizes, const std::string &nameY)
      : fAttr(std::move(attr)), fNX(UTILITY::Clean_name(nameX)), fNScales(UTILITY::Clean_name(nameScales)),
        fNSizes(UTILITY::Clean_name(nameSizes)), fNY(UTILITY::Clean_name(nameY))
   {
      fInputTensorNames = {fNX};
      fOutputTensorNames = {fNY};
   }

   void Initialize(RModel &model) override
   {
      if (!model.CheckIfTensorAlreadyExist(fNX))
         throw std::runtime_error("SOFIE Resize Op Input Tensor " + fNX + " is not found in model");
      CheckAttributes();

      fShapeX = model.GetDimTensorShape(fNX);
      const size_t rank = fShapeX.size();

      // one value for each resized axis: the scales, or the sizes of the output
      std::vector<float> scales = fAttr.scales;
      std::vector<int64_t> sizes;
      if (!fNScales.empty()) {
         if (!model.IsInitializedTensor(fNScales))
            throw std::runtime_error("SOFIE Resize Op supports only constant scales");
         if (model.GetTensorType(fNScales) != ETensorType::FLOAT)
            throw std::runtime_error("SOFIE Resize Op: the scales must be a tensor of type float");
         scales = model.GetTensorData<float>(fNScales);
         model.SetNotWritableInitializedTensor(fNScales);
      }
      if (!fNSizes.empty()) {
         if (!model.IsInitializedTensor(fNSizes))
            throw std::runtime_error("SOFIE Resize Op supports only constant sizes");
         if (model.GetTensorType(fNSizes) != ETensorType::INT64)
            throw std::runtime_error("SOFIE Resize Op: the sizes must be a tensor of type int64");
         sizes = model.GetTensorData<int64_t>(fNSizes);
         model.SetNotWritableInitializedTensor(fNSizes);
      }
      // the tensor which is not used can be given as an empty one
      if (scales.empty() == sizes.empty())
         throw std::runtime_error("SOFIE Resize Op needs either the scales or the sizes");

      std::vector<int64_t> axes = fAttr.axes;
      if (axes.empty()) {
         for (size_t i = 0; i < rank; i++)
            axes.push_back(i);
      }
      if (axes.size() != std::max(scales.size(), sizes.size()))
         throw std::runtime_error("SOFIE Resize Op has an invalid number of scales or sizes");

      fShapeY = fShapeX;
      fAxisMaps.clear();
      for (size_t k = 0; k < axes.size(); k++) {
         const int64_t axis = axes[k] < 0 ? axes[k] + static_cast<int64_t>(rank) : axes[k];
         if (axis < 0 || axis >= static_cast<int64_t>(rank))
            throw std::runtime_error("SOFIE Resize Op has an invalid axis");
         if (!scales.empty() && scales[k] == 1.f)
            continue;
         if (fShapeX[axis].isParam)
            throw std::runtime_error("SOFIE Resize Op: the resized axes of " + fNX + " must have a static size");

         const size_t sizeIn = fShapeX[axis].dim;
         const size_t sizeOut = scales.empty() ? static_cast<size_t>(std::max<int64_t>(sizes[k], 0))
                                               : static_cast<size_t>(std::max(scales[k], 0.f) * static_cast<float>(sizeIn));
         if (sizeIn == 0 || sizeOut == 0)
            throw std::runtime_error("SOFIE Resize Op: the resized axes cannot be empty");
         const float scale = scales.empty() ? static_cast<float>(sizeOut) / static_cast<float>(sizeIn) : scales[k];
         if (scale == 1.f)
            continue;
         fShapeY[axis] = Dim{sizeOut};
         fAxisMaps.push_back(MakeAxisMap(axis, sizeIn, sizeOut, scale));
      }
      std::sort(fAxisMaps.begin(), fAxisMaps.end(), [](const AxisMap &a, const AxisMap &b) { return a.axis < b.axis; });

      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fShapeY);
      if (model.Verbose())
         std::cout << "Resize (" << fAttr.mode << "): " << fNX << " " << ConvertDimShapeToString(fShapeX) << " -> "
                   << fNY << " " << ConvertDimShapeToString(fShapeY) << std::endl;
   }

   std::string Generate(std::string opName) override
   {
      if (fShapeY.empty())
         throw std::runtime_error("SOFIE Resize Op called to Generate without being initialized first");

      std::stringstream out;
      out << "\n//------ RESIZE (" << fAttr.mode << ")  op_" << opName << "\n{\n";

      auto writeTable = [&](const std::string &type, const std::string &name, const auto &values) {
         out << "static constexpr " << type << " " << name << "[" << values.size() << "] = {";
         for (size_t i = 0; i < values.size(); i++)
            out << (i > 0 ? ", " : "") << values[i];
         out << "};\n";
      };
      out.precision(9); // enough digits to get back the same float
      for (const auto &map : fAxisMaps) {
         const std::string d = std::to_string(map.axis);
         writeTable("size_t", "low" + d, map.low);
         if (fAttr.mode == "linear") {
            writeTable("size_t", "high" + d, map.high);
            writeTable("float", "weight" + d, map.weight);
         }
      }

      std::vector<std::string> strides;
      for (const auto &stride : UTILITY::ComputeStrideFromShape(fShapeX))
         strides.push_back(stride.GetVal());

      // offset in the input given by the axes which are not resized
      std::string offset = "0";
      for (size_t d = 0; d < fShapeX.size(); d++) {
         const bool resized = std::any_of(fAxisMaps.begin(), fAxisMaps.end(), [d](auto &map) { return map.axis == d; });
         if (!resized)
            offset += " + i" + std::to_string(d) + " * (" + strides[d] + ")";
      }

      out << "size_t outIndex = 0;\n";
      for (size_t d = 0; d < fShapeY.size(); d++) {
         const std::string i = "i" + std::to_string(d);
         out << "for (size_t " << i << " = 0; " << i << " < static_cast<size_t>(" << fShapeY[d].GetVal() << "); " << i
             << "++) {\n";
      }
      if (fAttr.mode == "nearest") {
         for (const auto &map : fAxisMaps) {
            const std::string d = std::to_string(map.axis);
            offset += " + low" + d + "[i" + d + "] * (" + strides[map.axis] + ")";
         }
         out << "tensor_" << fNY << "[outIndex++] = tensor_" << fNX << "[" << offset << "];\n";
      } else {
         out << "tensor_" << fNY << "[outIndex++] = " << LinearExpression(offset, strides) << ";\n";
      }
      for (size_t d = 0; d < fShapeY.size(); d++)
         out << "}\n";
      out << "}\n";
      return out.str();
   }
};

} // namespace SOFIE

#endif

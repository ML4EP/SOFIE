#ifndef SOFIE_RMODEL
#define SOFIE_RMODEL

#include "SOFIE/RModel_Base.hxx"
#include "SOFIE/RModelFusion_ALPAKA.hxx"
#include "SOFIE/utils/SOFIE_common.hxx"
#include "SOFIE/operators/ROperator.hxx"


namespace SOFIE {

/// Session member holding the construction-time value of a shape parameter (N -> fN);
/// shared by the CPU and GPU session generators
std::string GetMemberNameForDimShape(std::string name);

class RModel final : public RModel_Base {

   friend class RModelProfiler;
   friend class RModelProfilerGPU;
   friend class FusionPlanner;
   friend class FusionCodegen;

private:
   bool fIsInitialized = false;
   bool fIsSubGraph = false;
   bool fUseVDT = false;
   bool fProfile = false;
   bool fLowRankFactorize = false;     // enable low rank factorization of eligible weight matrices (disabled by default)
   float fLowRankRatio = 0.5f;         // rank of the factorization = ratio * min(rows, cols) of the weight matrix
   int fVerbose = 0;
   int fBatchSize = -1;
   long fReadPos = 0;  // reading file position
   size_t fConstantTensorSize = 0; // size  (in Bytes) of the allocated constant tensors
   size_t fWeightsTensorSize = 0;  // size  (in Bytes) of the allocated weight tensors
   size_t fOtherTensorSize = 0;    // size  (in Bytes) of intermediate tensors which are not managed by the memory pool

   OptimizationLevel fOptimizationLevel = OptimizationLevel::kExtended;

   std::unordered_map<std::string, InputTensorInfo> fInputTensorInfos; // input tensors where shape may not fully defined or other graph inputs?
   std::unordered_map<std::string, TensorInfo> fReadyInputTensorInfos; // input tensors where shape is full defined
   std::unordered_map<std::string, InitializedTensor> fInitializedTensors;
   std::unordered_map<std::string, TensorInfo> fIntermediateTensorInfos;
   std::unordered_map<std::string, DynamicTensorInfo> fDynamicTensorInfos;
   struct DeviceRegion {
      std::string name;
      ETensorType type;
      std::string lengthExpr;
   };
   std::vector<DeviceRegion> fAllocatedBuffers;
   std::vector<DeviceRegion> fDeviceRegions; // tensors with their own region of the custom memory block
   std::set<std::string> fArenaDynamicOutputs; // dynamic outputs of the custom memory block, viewed with their per-call extent
   std::vector<std::string> fUnifiedPoolTensorNames; // intermediate tensors (static + dynamic) placed in the unified runtime pool
   std::unordered_map<std::string, std::pair<std::vector<Dim>, bool>> fShapeTensors; // constant tensors describing a shape
   std::unordered_map<std::string, std::string> fAliasTensors; // alias tensors (name -> original tensor name)

   std::set<std::string> fScalarTensors;
   
   std::set<std::string> fInternalDynamicParams;
   std::unordered_map<std::string, std::string>
      fShapeParams; // parameters defining the dynamic shape (e.g. batch size), store also its default value
   std::unordered_set<std::string> fComputedShapeParams; //!
   std::vector<std::string> fDimShapeNames; // parameter names used to define the shapes
   std::vector<std::string> fOutputTensorNames;
   std::vector<std::string> fInputTensorNames; // input tensor names using ONNX order

   std::vector<std::unique_ptr<ROperator>> fOperators;

   std::vector<std::shared_ptr<RModel>> fSubGraphs;    ///<!  sub-graph models (transient)
   RModel * fParentGraph = nullptr;


   // memory pool information for intermediate tensors
   MemoryPoolInfo fIntermediateMemoryInfo;    ///<!  intermediate memory info (transient)
   std::unordered_map<std::string_view, size_t> fIntermediateTensorFrequencyLookup;    ///<!  lookup table for intermediate tensor frequency (transient)

   std::string fExtraCodeForDimShapes; // extra code needed for initialization of dynamic parameters
   Fusion::Plan fFusion; ///<!

public:
   // Rule of five: explicitly define move semantics, disallow copy
   RModel(RModel &&other) = default;
   RModel &operator=(RModel &&other) = default;
   RModel(const RModel &other) = delete;
   RModel &operator=(const RModel &other) = delete;
   ~RModel() = default;

   RModel() = default;
   RModel(std::string name, std::string parsedtime) : RModel_Base(name, parsedtime) {}

   // For GNN Functions usage
   RModel(std::string function_name) : RModel_Base(function_name) {}

   int Verbose() const { return fVerbose;}

   std::vector<size_t> GetTensorShape(const std::string & name) const;
   std::vector<Dim> GetDimTensorShape(const std::string & name) const;
   ETensorType GetTensorType(std::string name) const;
   std::vector<Dim> GetDynamicTensorShape(const std::string & name) const ;

   // get the values for the tensor representing a shape
   const std::vector<Dim> & GetShapeTensorValues(const std::string & tensor_name) const;


   bool CheckIfTensorAlreadyExist(std::string tensor_name);
   void AddInputTensorInfo(std::string input_name, ETensorType type, std::vector<Dim> shape);
   void AddInputTensorInfo(std::string input_name, ETensorType type, std::vector<size_t> shape);
   void AddOperator(std::unique_ptr<ROperator> op, int order_execution = -1);
   void AddOperatorReference(ROperator *op, int order_execution = -1)
   {
      std::unique_ptr<ROperator> tmp(op);
      AddOperator(std::move(tmp), order_execution);
   }
   void AddInitializedTensor(std::string tensor_name, ETensorType type, std::vector<std::size_t> shape,
                             std::shared_ptr<void> data);
   void AddInitializedTensor(const std::string &tensor_name, ETensorType tensor_type,
                             const std::vector<std::size_t> &shape, void *raw_data);
   void AddConstantTensor(std::string tensor_name, ETensorType type, std::vector<std::size_t> shape,
                             std::shared_ptr<void> data);

   template<class T>
   void AddConstantTensor(const std::string & name, const std::vector<size_t> & shape, const T * data) {
      size_t length = ConvertShapeToLength(shape);
      std::shared_ptr<void> data_ptr(malloc(length * sizeof(T)), free);
      std::memcpy(data_ptr.get(), (void*) data, length * sizeof(T));
      AddConstantTensor(name, GetTemplatedType<T>(T()), shape, data_ptr);
   }
   // for boolean can be more convenient passing an std::vector
   template<class T>
   void AddConstantTensor(const std::string & name, const std::vector<size_t> & shape, const std::vector<T> & data) {
      size_t length = data.size();
      std::shared_ptr<void> data_ptr(malloc(length * sizeof(T)), free);
      std::copy(data.begin(), data.end(), (T*) data_ptr.get());
      //std::memcpy(data_ptr.get(), (void*) data, length * sizeof(T));
      AddConstantTensor(name, GetTemplatedType<T>(T()), shape, data_ptr);
   }

   void AddShapeTensor(const std::string & name, const std::vector<Dim> & shapeValues, bool scalar = false);
   bool AddAliasTensor(const std::string &tensor_name, const std::string &orig_tensor_name);
   bool IsAliasTensor(const std::string & tensor_name) const;
   std::string ResolveAliasTensor(const std::string &tensorName) const;

   void MarkScalarTensor(const std::string & name) { fScalarTensors.insert(name); }
   bool IsScalarTensor(const std::string & name) const { return fScalarTensors.count(name) != 0; }

   // see fInternalDynamicParams
   void RegisterInternalDynamicParam(const std::string & name) { fInternalDynamicParams.insert(name); }

   std::vector<std::string> GetOperatorKernelParams(size_t opIdx, const std::vector<std::string> &baseDynParamNames) const;

   void AddExtraCodeForDimShapes(const std::string & code) { fExtraCodeForDimShapes += code; }

   // add and initialize subgraph to the model
   void InitializeSubGraph(std::shared_ptr<RModel>  graph);

   // set a flag to indicate tensor does not need to be written in a weight file
   void SetNotWritableInitializedTensor(const std::string & tensor_name);

   // Check if a tensor is initialized
   bool IsInitializedTensor(const std::string &name) const;
   // Check if a tensor is Constant (note a Constant tensor is also initialized)
   bool IsConstantTensor(const std::string &name) const;
   // Check if a tensor is a weight tensor (initialized, not constant, and writable)
   bool IsWeightTensor(const std::string &name) const;
   bool IsDynamicTensor(const std::string &name) const;
   // Check if tensor is a input dynamic tensor (without a specified shape, based on Sim structure
   bool IsDimInputTensor(const std::string &name) const;
   // check if tensor is a fully specified input tensor
   bool IsReadyInputTensor(const std::string &name) const;
   /// check if a tensor is a shape tensor
   bool IsShapeTensor(const std::string & name) const;
   /// check if a tensor is a graph input whose strides are provided to the Session
   bool IsStridedInputTensor(const std::string &name) const;
   /// name of the Session member holding the user-provided strides of an input tensor (empty = contiguous)
   static std::string GetInputStrideMember(const std::string &inputName) { return InputStrideMemberName(inputName); }

   // Add intermediate tensor
   void AddIntermediateTensor(std::string tensor_name, ETensorType type, std::vector<Dim> dim_shape);
   void AddIntermediateTensor(std::string tensor_name, ETensorType type, std::vector<std::size_t> shape);
   // Add an intermediate dynamic tensor
   void AddDynamicTensor(std::string tensor_name, ETensorType type, std::vector<Dim> shape);
   void AddShapeParam(const std::string & name, size_t def_value = 0);
   void AddComputedShapeParam(const std::string &name);
   bool IsComputedShapeParam(const std::string &name) const { return fComputedShapeParams.count(name) != 0; }
   void AddInputTensorName(std::string name);
   void AddOutputTensorNameList(std::vector<std::string> output_tensor_names);
   void
   UpdateOutputTensorList(std::vector<std::string> curr_output_tensor, std::vector<std::string> modify_output_tensor);
   void UpdateInitializedTensor(std::string tensor_name, ETensorType type, std::vector<std::size_t> shape,
                                std::shared_ptr<void> data);
   /*! \brief Update an existing initialized tensor from a raw weight buffer (copies data) */
   void UpdateInitializedTensor(const std::string &tensor_name, ETensorType type,
                                const std::vector<std::size_t> &shape, const void *raw_data);
   /*! \brief Batch-update existing initialized tensors with user-supplied shared_ptr weight buffers */
   void UpdateInitializedTensors(const std::unordered_map<std::string, std::shared_ptr<void>> &weights);
   /*! \brief Batch-update existing initialized tensors with user-supplied raw weight buffers (copies data) */
   void UpdateInitializedTensors(const std::unordered_map<std::string, const void *> &weights);
   std::shared_ptr<void> GetInitializedTensorData(std::string tensor_name);
   void RemoveInitializedTensor(std::string tensor_name);
   /*! \brief Return the list of names of all initialized tensors */
   std::vector<std::string> GetInitializedTensorNames() const;
   template<class T>
   std::vector<T> GetTensorData(const std::string & name);

   void Initialize(int batchSize = -1, bool verbose = false);
   void Initialize(const std::map<std::string,size_t> & inputParams, bool verbose = false);

   void Generate(std::underlying_type_t<Options> options, int batchSize, long pos, bool verbose);
   void Generate(Options options, int batchSize, long pos, bool verbose)
   {
      Generate(static_cast<std::underlying_type_t<Options>>(options), batchSize, pos, verbose);
   }
   void Generate(std::underlying_type_t<Options> options, int batchSize = -1, bool verbose = false);
   void Generate(Options options = Options::kDefault, int batchSize = -1, bool verbose = false)
   {
      Generate(static_cast<std::underlying_type_t<Options>>(options), batchSize, verbose);
   }
   bool CheckGPUOperators() const;
   void CheckNoDeviceAllocation_GPU_ALPAKA() const;
   std::string GetDeviceRegionsReport_GPU_ALPAKA() const;
   void GenerateGPU_ALPAKA(std::underlying_type_t<Options> options, int batchSize = -1, bool verbose = false);
   void GenerateGPU_ALPAKA(Options options = Options::kDefault, int batchSize = -1, bool verbose = false)
   {
      GenerateGPU_ALPAKA(static_cast<std::underlying_type_t<Options>>(options), batchSize, verbose);
   }
   // generate the infer function signature. If isdecl= false generate the calling infer function
   // used to infer the sub-graphs
   std::string GenerateInferSignature(bool isdecl = true);

   // generate the infer function signature for inference on ALPAKA. If isdecl= false generate the calling infer function
   // used to infer the sub-graphs
   std::string GenerateInferSignature_GPU_ALPAKA(bool isdecl = true);
   /// iterate the GPU infer argument sequence in order: onParam(param) for each dynamic
   /// shape parameter at the position of the input introducing it, onInput(name) for each
   /// input tensor; single source of the argument-order convention shared by the
   /// signatures, the _infer_impl call sites and the Session constructor
   void ForEachInferArg_GPU_ALPAKA(const std::function<void(const std::string &)> &onParam,
                                   const std::function<void(const std::string &)> &onInput) const;

   struct MissingGPUOperator {
      std::string graph;
      size_t index;
      std::string type;
   };
   void CollectOperatorsWithoutAlpaka(std::vector<MissingGPUOperator> &missing) const;
   void CheckAlpakaOperators() const;

   // generate the _infer_impl signature using ViewPlainPtr types instead of Buf types
   std::string GenerateImplSignature_GPU_ALPAKA(bool isdecl = true);

   void RemoveIntermediateTensor(const std::string& tensor_name){
      fIntermediateTensorInfos.erase(tensor_name);
   }

   // calculate total intermediate memory and position intermediate tensor addresses
   std::string AllocateIntermediateMemory(std::span<const std::string_view> op_output_tensors);
   void CheckAndFlushIntermediateMemory(std::span<const std::string_view> op_output_tensors, const size_t& op_idx);

   void SetOptimizationLevel(OptimizationLevel optim_level) { fOptimizationLevel = optim_level; }

   size_t GetConstantTensorSize() const { return fConstantTensorSize; }
   size_t GetWeightsTensorSize() const { return fWeightsTensorSize; }
   size_t GetOtherTensorSize() const { return fOtherTensorSize; }
   size_t GetIntermediateTensorSize() const {
      return (!fIntermediateMemoryInfo.total_stack.empty())
                ? fIntermediateMemoryInfo.total_stack.rbegin()->first + fIntermediateMemoryInfo.total_stack.rbegin()->second.tensor_size
                : 0;
   }


protected:
   // internal functions
   // generate code for the initialized tensors
   void GenerateInitializedTensorInfo();

   void GenerateInitializedTensorInfo_GPU_ALPAKA(); 
   // generate code for the intermediate tensors
   void GenerateIntermediateTensorInfo();

   // generate code for the temporary initialized tensors containers
   void GenerateTemporaryInitializedTensorContainers_GPU_ALPAKA();

   // generate code for the dynamic tensors
   void GenerateDynamicTensorInfo();

   void GenerateDynamicTensorInfo_GPU_ALPAKA();
   // generate code for declarations needed by operators
   void GenerateOperatorDeclarations();
   // generate code for inference
   void GenerateOutput();
   std::string GenerateInputStrideInitCode() const;

   void GenerateOutput_GPU_ALPAKA();

   void MoveInitializedTensorsToBuffers_ALPAKA();
   // generate code for initializing memory pool for intermediate tensors
   void GenerateIntermediateMemoryPool();
   // Generate all session code
   void GenerateSessionCode();
   void GenerateSessionCode_GPU_ALPAKA();
   void GenerateGPU_ALPAKA_Buffers();
   std::string DeclareDeviceTensor_GPU_ALPAKA(const std::string &name, ETensorType type, const std::string &lengthExpr);
   void GeneratePersistentTensorInfo_GPU_ALPAKA();

   void CheckAndFuseOperators();
   bool IsInputTensorShapeParam(std::string const &paramName) const;
   std::vector<std::string> CollectTensorMemberNames(const std::string &input);
   void GenerateRequiredInputTensorInfo();

public:
   const std::vector<std::string> &GetInputTensorNames() const { return fInputTensorNames; }
   const std::vector<std::string> &GetOutputTensorNames() const { return fOutputTensorNames; }
   const std::vector<std::string> & GetDimShapeNames() const { return fDimShapeNames; }

   void ReadInitializedTensorsFromFile();
   long WriteInitializedTensorsToFile(std::string filename = "");
   void WriteInitializedTensorsToStream(std::ostream &os);
   std::string WriteInitializedTensorsToBuffer();

   void PrintIntermediateTensors() const;
   void PrintOutputTensors() const;
   void PrintSummary() const;
   void OutputGenerated(std::string filename = "", bool append = false);
   void SetFilename(std::string filename) { fName = filename; }

   /*
      template <typename T>
      void AddInitializedTensor(std::string tensor_name, RTensor<T> new_tensor){
         //a view only
         T obj;
         if (fInitializedTensors.find(tensor_name) != fInitializedTensors.end()){
            throw std::runtime_error("sofie: initialized tensor with name " + tensor_name + " already exists \n");
         }
         InitializedTensor new_tensor_ {GetTemplatedType(obj), new_tensor.GetShape() ,
      static_cast<void>(new_tensor.GetData())}; fInitializedTensors[tensor_name] = new_tensor_;
      }
   */

   void PrintRequiredInputTensors() const;
   void PrintInitializedTensors() const;
   void PrintDynamicTensors() const;
   void HeadInitializedTensors(std::string name, int n_print = 50);

   bool UseSession() const { return fUseSession; }
   void SetUseVDT(bool on) {
      fUseVDT = on;
   }
   bool UseVDT() const { return fUseVDT;}

   // Low rank factorization of eligible weight matrices (Gemm/MatMul). Disabled by default;
   // enable by passing Options::kLowRankFactorize to Generate(). The rank used for each
   // eligible weight matrix is fLowRankRatio * min(rows, cols), rounded down (min 1).
   bool LowRankFactorize() const { return fLowRankFactorize; }
   void SetLowRankRatio(float ratio) { fLowRankRatio = ratio; }
   float LowRankRatio() const { return fLowRankRatio; }

};

template<class T>
inline std::vector<T> RModel::GetTensorData(const std::string & name) {
   if (!IsInitializedTensor(name)) return std::vector<T>{};
   T * data = static_cast<T*>(GetInitializedTensorData(name).get());
   size_t size = ConvertShapeToLength(GetTensorShape(name));
   return std::vector<T>(data, data+size);
}

template<>
inline std::vector<Dim> RModel::GetTensorData<Dim>(const std::string & name) {
   if (!IsShapeTensor(name)) return std::vector<Dim>{};
   return GetShapeTensorValues(name);
}


} // namespace SOFIE

#endif // SOFIE_RMODEL

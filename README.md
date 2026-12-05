# SOFIE

This is an experimental standalone version of **SOFIE** — a tool for Fast ML Inference
within [ROOT](https://root.cern), the scientific data analysis framework.

This standalone is especially developed for implementing and evaluating inference on
**heterogeneous architectures** (CUDA GPUs, AMD GPUs via HIP/ROCm, CPUs) using the
[Alpaka](https://github.com/alpaka-group/alpaka) portability layer.

---

## Installation

### Prerequisites

- CMake ≥ 3.16
- C++20-capable compiler (GCC ≥ 11, Clang ≥ 14)
- [Protocol Buffers](https://protobuf.dev/) ≥ 3.0 (for ONNX model parsing)
- *(Optional)* ROOT ≥ 6.28 — only needed if using `.root` weight files or ROOT-based
  serialization (`-DSOFIE_WITH_ROOT=ON`)
- *(Optional for GPU testing/benchmarking)* CUDA Toolkit ≥ 11.8

### 1. Clone and build

```bash
git clone https://github.com/sanjibansg/SOFIE.git
cd SOFIE
mkdir build && cd build
cmake -DCMAKE_INSTALL_PREFIX=../install -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . --target install -j$(nproc)
```

To disable ROOT (build without ROOT dependency):

```bash
cmake -DSOFIE_WITH_ROOT=OFF -DCMAKE_INSTALL_PREFIX=../install ..
```

### 2. Source the environment (ROOT-integrated workflow only)

If you need the SOFIE libraries to be accessible from within a ROOT session:

```bash
# Example — adjust the ROOT tarball name to match your download
source root_v6.36.02.Linux-ubuntu24.04-x86_64-gcc13.3/root/bin/thisroot.sh
source setup.sh   # adds SOFIE_core and SOFIE_parsers to LD_LIBRARY_PATH
```

This step is **not required** when building without ROOT
(`-DSOFIE_WITH_ROOT=OFF`).

---

## Testing

Unit and integration tests are enabled with `-Dtesting=ON` and require
[GoogleTest](https://github.com/google/googletest).

### CPU / default tests

```bash
cmake -Dtesting=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . -j$(nproc)
ctest --output-on-failure
```

### GPU tests (Alpaka/CUDA)

Alpaka-based GPU tests compile SOFIE-generated inference code as CUDA and verify
correctness against reference outputs.  They require the CUDA Toolkit and a
compatible NVIDIA GPU.

```bash
cmake -Dtesting=ON \
      -DENABLE_ALPAKA_TESTS=ON \
      -DALPAKA_BACKEND=cuda \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . -j$(nproc)
ctest --output-on-failure
```

| CMake flag | Default | Description |
|---|---|---|
| `-Dtesting=ON` | `OFF` | Enable the test suite |
| `-DENABLE_ALPAKA_TESTS=ON` | `OFF` | Enable Alpaka GPU tests |
| `-DALPAKA_BACKEND=<val>` | `cuda` | Alpaka backend: `cuda`, `hip`, `cpu`, `sycl` |

The test executable is `TestCustomModelsFromONNXForAlpakaCuda`.  ONNX model files
used as test inputs are located in `test/input_models/`.  Models with symbolic
(dynamic) input dimensions are specialised by the emitter before testing.

---

## Quantization

SOFIE lowers quantized ONNX graphs to integer and low-precision float kernels. It reads
ONNX `QuantizeLinear`/`DequantizeLinear`, QONNX `Quant` and native `FLOAT8E4M3FN`, `FLOAT16`
and `BFLOAT16` tensors,
brings them to one canonical encode/decode graph, and lets per-operator handlers decide which
tensors stay as int8, E4M3, fp16 or bf16 codes. Dense layers, convolutions, elementwise Add/Mul and table
Gathers then run on codes, with every BLAS call going through
[sofieBLAS](https://github.com/ML4EP/sofieBLAS).

The pipeline builds as its own library, `SOFIE_quantization`, which links `SOFIE_core` one
way.

### Building

The pipeline is part of the default build and needs no flag:

```bash
cmake -DCMAKE_INSTALL_PREFIX=../install -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . --target install -j$(nproc)
```

This produces `libSOFIE_core`, `libSOFIE_quantization` and `libSOFIE_parsers`.

Quantization is optional. `-DSOFIE_WITH_QUANTIZATION=OFF` leaves out `libSOFIE_quantization`, the
Q/DQ and QONNX parsers and the quantized tests; a quantized ONNX file then fails at parse time with
a message naming the option. Quantized models are supported by the Alpaka generator only: the plain
C++ generator (`RModel::Generate`) refuses them. Float models are unaffected.

### Usage

Link the target. `find_package(SOFIE)` exports it, and linking the parser is enough because
the parser depends on it:

```cmake
find_package(SOFIE REQUIRED)
target_link_libraries(my_app PRIVATE SOFIE::SOFIE_parsers)   # brings in SOFIE_quantization
```

`RModelParser_ONNX::Parse` installs the pipeline into code generation, so parsing a quantized
ONNX file and calling `GenerateGPU_ALPAKA()` is all that is required:

```cpp
SOFIE::RModelParser_ONNX parser;
auto model = parser.Parse("model_qdq.onnx");
model.GenerateGPU_ALPAKA(SOFIE::Options::kBinaryWeightFile);
model.OutputGenerated("model_qdq.hxx");
```

Linking `SOFIE::SOFIE_core` alone is also supported and generates float code, since code
generation runs unchanged with no pipeline installed.

### Testing

The quantization tests are part of the Alpaka GPU suite and need the same flags:

```bash
cmake -Dtesting=ON \
      -DENABLE_ALPAKA_TESTS=ON \
      -DALPAKA_BACKEND=cuda \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . -j$(nproc)
ctest --output-on-failure
```

To run the quantization suite directly, run it from its own build directory, since its ONNX
fixtures are found by relative path:

```bash
cd build/test && ./TestQuantizationFromONNXForAlpakaCuda
```

Its fixtures are the quantized models in `test/input_models/quantized/`, exported by
`test/QuantizedModelGenerator.py`. Tests and benchmarks use `ML4EP/sofieBLAS` on `dev`.
BF16 support depends on [sofieBLAS PR #19](https://github.com/ML4EP/sofieBLAS/pull/19).
This PR remains a draft pending that dependency and GPU validation. Until the required
BF16 APIs are available in `dev`, the default dependency cannot build the BF16 GPU tests.

### Native BF16 models

BF16 follows the FP16 workflow: load an ONNX model with `BFLOAT16` tensors or explicit
`Cast` boundaries and call `GenerateGPU_ALPAKA()`. Graph inputs and outputs declared BF16
are exposed as `uint16_t` bit patterns, not integer values. Existing 16-bit Alpaka buffers
carry these codes; generated GEMMs use sofieBLAS's `Bf16Type` at the library boundary.

SOFIE preserves BF16 rounding boundaries, including between layers. Compatible matrix
products call `matmulBf16Bf16` (direct BF16 output) or `matmulBf16Fp32` (float32 accumulator
followed by SOFIE's epilogue), including strided batches. Both accumulate in float32.
Direct output follows the same exact-fusion guards as FP16; unsupported configurations
retain the existing float computation surrounded by BF16 conversions. Explicit Casts
allow FP16 and BF16 regions to coexist in one graph.

This does not convert an arbitrary float32 model automatically. As for FP16, dynamic
low-precision graph inputs and plain CPU generation are unsupported. BF16 initializer
payloads can be raw bytes or `int32_data`; external initializer files are rejected.
Generated weight files use the existing binary format to preserve every code bit.

Host codec and parser/generation checks run without a GPU:

```bash
cmake -S . -B build -Dtesting=ON -DENABLE_ALPAKA_TESTS=OFF
cmake --build build --target TestQuantizationCodec TestBf16Workflow
ctest --test-dir build -R 'TestQuantizationCodec|TestBf16Workflow' --output-on-failure
```

BF16 execution and device-codec tests join the existing CUDA quantization suite. This
branch does not add a HIP test harness; compiling or executing generated code on a GPU
must be checked on the corresponding toolchain and hardware.

---

## Benchmarking

The benchmark toolkit (`benchmark/`) measures **inference latency and throughput** for
ONNX models compiled by SOFIE and executed via Alpaka.  It supports an optional
side-by-side comparison with **ONNX Runtime GPU**.

### Supported backends

| Backend | CMake value | Status |
|---------|-------------|--------|
| NVIDIA CUDA | `CUDA` (default) | Supported |
| AMD HIP/ROCm | `HIP` | Planned |

### Quick start

```bash
# Place .onnx models in benchmark/models/ first
cmake -B build \
      -DSOFIE_BENCHMARK=ON \
      -DSOFIE_BENCHMARK_BACKEND=CUDA \
      -DSOFIE_BENCHMARK_CUDA_ARCH=86 \   # e.g. 86 for RTX 30xx, 80 for A100
      /path/to/SOFIE
cmake --build build --target sofie_benchmark -j$(nproc)
cd build/benchmark && ./sofie_benchmark
```

For a full reference of benchmark CMake flags, runtime options, the large-input
cluster benchmark, and instructions for adding new backends, see
[benchmark/README.md](benchmark/README.md).

### Profiling

Add `-DSOFIE_BENCHMARK_PROFILE=ON` to enable **per-operator GPU timing** and a
**CPU/GPU memory breakdown** printed after each model's throughput line.

```bash
cmake -B build \
      -DSOFIE_BENCHMARK=ON \
      -DSOFIE_BENCHMARK_PROFILE=ON \
      /path/to/SOFIE
cmake --build build --target sofie_benchmark -j$(nproc)
cd build/benchmark && ./sofie_benchmark
```

> Profiling inserts `alpaka::wait(queue)` after each operator, which serialises
> GPU execution.  Use a non-profile build for peak-throughput numbers.

Profiling can also be enabled on a per-model basis outside the benchmark by
passing `Options::kProfile` at code-generation time (see
[Profiling in user code](#profiling-in-user-code) below).

---

## GPU Architecture Support

SOFIE generates Alpaka-based inference code that is portable across GPU
architectures:

- **NVIDIA CUDA** — select the SM architecture with
  `-DSOFIE_BENCHMARK_CUDA_ARCH=<sm>` (e.g. `75` for Turing, `86` for Ampere,
  `90` for Hopper).
- **AMD HIP/ROCm** — the Alpaka backend tag (`alpaka::TagGpuHipRt`) and the
  `SOFIE_BACKEND_HIP` compile-time define are already wired in
  `benchmark/src/BenchmarkBackend.hxx`; full build-system integration is in
  progress.
- **CPU** — a serial CPU Alpaka backend (`alpaka::TagCpuSerial`) is available as a
  fallback for debugging and portability testing.

---

## Project Structure

```
SOFIE/
├── core/           # Core SOFIE library (RModel, operators, code generators)
│                   # and the quantization library (quantization/<module>/)
├── test/           # Unit/integration tests and their ONNX fixtures
├── parsers/        # ONNX → RModel parser
├── benchmark/      # Latency / throughput benchmark toolkit
│   ├── models/     # Place .onnx benchmark models here
│   └── src/        # CMake-configured source templates
├── utils/          # Utility targets
└── cmake/          # CMake modules and config templates
```

---

## Profiling in user code

Both the CPU and GPU code generators accept `Options::kProfile` to embed
per-operator timing and memory reporting directly in the generated session struct.

### CPU inference

```cpp
#include "SOFIE/RModel.hxx"
#include "SOFIE/RModelParser_ONNX.hxx"

SOFIE::RModelParser_ONNX parser;
SOFIE::RModel model = parser.Parse("my_model.onnx");

// Generate with profiling enabled
model.Generate(SOFIE::Options::kProfile);
model.OutputGenerated("MyModel.hxx");
```

The generated `Session` struct gains:

| Method | Description |
|--------|-------------|
| `PrintProfilingResults(bool order=true)` | Per-operator mean ± stderr (µs), sorted by avg time |
| `ResetProfilingResults()` | Clear accumulated timing data |
| `GetOpAvgTime()` | `std::map<std::string, double>` of averages |
| `GetOpVariance()` | `std::map<std::string, double>` of variances |

```cpp
#include "MyModel.hxx"
SOFIE_MyModel::Session session("MyModel.dat");

// Warmup
for (int i = 0; i < 10; ++i) session.infer(input);
session.ResetProfilingResults();

// Timed runs
for (int i = 0; i < 100; ++i) session.infer(input);
session.PrintProfilingResults();
```

### GPU inference (Alpaka/CUDA)

```cpp
model.GenerateGPU_ALPAKA(SOFIE::Options::kProfile);
model.OutputGenerated("MyModel_GPU_ALPAKA.hxx");
```

The generated GPU `Session` additionally provides:

| Method | Description |
|--------|-------------|
| `PrintProfilingResults(bool order=true)` | Per-operator GPU wall-clock time (µs) with `alpaka::wait` sync |
| `ResetProfilingResults()` | Clear accumulated timing data |
| `GetOpAvgTime()` | `std::map<std::string, double>` of averages |
| `PrintMemoryInfo()` | CPU/GPU memory breakdown (computed at code-gen time) |

```cpp
#include "MyModel_GPU_ALPAKA.hxx"
SOFIE_MyModel::Session<AccTag> session("MyModel_GPU_ALPAKA.dat");

for (int i = 0; i < 10; ++i) session.infer(input_d);  // warmup
session.ResetProfilingResults();

for (int i = 0; i < 100; ++i) session.infer(input_d);  // timed
session.PrintProfilingResults();
session.PrintMemoryInfo();
```

> **Timing accuracy:** `alpaka::wait(queue)` is called after each operator kernel
> so the wall-clock measurement captures actual GPU execution time.  This
> disables kernel pipelining; use a non-profile build for throughput measurement.

---

## Inspiration

The standalone version of SOFIE is developed with inspiration from the standalone
version of RooFit developed by Jonas Rembser, which can be found
[here](https://github.com/guitargeek/roofit).

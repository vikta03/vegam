// Build a TensorRT engine from an ONNX file with explicit precision control.
//   trt_build ONNX ENGINE [--strongly-typed] [--no-tf32] [--fp16] [--obey]
//             [--fp32 TYPE,...] [--acc32 TYPE,...] [--level N]
//             [--timing-cache FILE] [--min N --opt N --max N] [--list]
// --strongly-typed keeps every tensor at the type the ONNX graph declares; the
// shipped engine is built this way from scripts/export_mixed_precision.py
// output, with --no-tf32 so its FP32 islands are true FP32.
// --fp16/--fp32/--acc32/--obey are the deprecated weakly typed controls, kept
// for comparison: TensorRT 10.16 ignored them inside its fused (Myelin) region
// for this model, and its FP16 matrix kernels accumulate in FP16 either way.
// Compile from next/:
//   g++ -std=c++17 -O2 -Wno-deprecated-declarations -Ivendor/tensorrt-10.16.1/include
//     -I/usr/local/cuda/include native/trt_build.cc -o build/trt_build
//     -Lvendor/tensorrt-10.16.1/tensorrt_libs -l:libnvinfer.so.10 -l:libnvonnxparser.so.10
//     -Wl,-rpath,$PWD/vendor/tensorrt-10.16.1/tensorrt_libs
// Headers are the public NVIDIA/TensorRT v10.16 include/ files (10.16.0.72);
// the vendored runtime is 10.16.1.11, API-compatible within 10.16.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "NvInfer.h"
#include "NvOnnxParser.h"

using namespace nvinfer1;

namespace {
class Logger : public ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[trt] " << message << "\n";
  }
} logger;

const char* TypeName(LayerType t) {
  switch (t) {
    case LayerType::kSOFTMAX: return "softmax";
    case LayerType::kNORMALIZATION: return "normalization";
    case LayerType::kELEMENTWISE: return "elementwise";
    case LayerType::kMATRIX_MULTIPLY: return "matmul";
    case LayerType::kUNARY: return "unary";
    case LayerType::kACTIVATION: return "activation";
    case LayerType::kREDUCE: return "reduce";
    case LayerType::kCAST: return "cast";
    case LayerType::kCONSTANT: return "constant";
    case LayerType::kSHUFFLE: return "shuffle";
    case LayerType::kGATHER: return "gather";
    case LayerType::kSELECT: return "select";
    case LayerType::kSLICE: return "slice";
    case LayerType::kCONCATENATION: return "concat";
    case LayerType::kSHAPE: return "shape";
    case LayerType::kIDENTITY: return "identity";
    default: return "other";
  }
}

const char* DataTypeName(DataType t) {
  switch (t) {
    case DataType::kFLOAT: return "fp32";
    case DataType::kHALF: return "fp16";
    case DataType::kINT32: return "int32";
    case DataType::kINT64: return "int64";
    case DataType::kBOOL: return "bool";
    default: return "other";
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: trt_build ONNX ENGINE [options]\n";
    return 2;
  }
  const std::string onnx = argv[1], engine = argv[2];
  bool strongly = false, fp16 = false, obey = false, list = false, tf32 = true;
  std::set<std::string> fp32_types, acc32_types;
  int level = 3, min_batch = 1, opt_batch = 8, max_batch = 32;
  std::string timing_cache;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (a == "--strongly-typed") strongly = true;
    else if (a == "--fp16") fp16 = true;
    else if (a == "--obey") obey = true;
    else if (a == "--list") list = true;
    else if (a == "--no-tf32") tf32 = false;
    else if (a == "--level") level = std::stoi(next());
    else if (a == "--timing-cache") timing_cache = next();
    else if (a == "--min") min_batch = std::stoi(next());
    else if (a == "--opt") opt_batch = std::stoi(next());
    else if (a == "--max") max_batch = std::stoi(next());
    else if (a == "--fp32" || a == "--acc32") {
      std::stringstream s(next());
      for (std::string t; std::getline(s, t, ',');) (a == "--fp32" ? fp32_types : acc32_types).insert(t);
    } else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (strongly && (fp16 || !fp32_types.empty() || !acc32_types.empty())) {
    std::cerr << "strongly typed builds take precision from the graph only\n";
    return 2;
  }

  std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
  const uint32_t flags = strongly
      ? 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED) : 0U;
  std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(flags));
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
  if (!parser->parseFromFile(onnx.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
    for (int i = 0; i < parser->getNbErrors(); ++i) std::cerr << parser->getError(i)->desc() << "\n";
    return 1;
  }

  std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
  config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);
  config->setBuilderOptimizationLevel(level);
  if (fp16) config->setFlag(BuilderFlag::kFP16);
  if (!tf32) config->clearFlag(BuilderFlag::kTF32);
  if (!fp32_types.empty() || !acc32_types.empty())
    config->setFlag(obey ? BuilderFlag::kOBEY_PRECISION_CONSTRAINTS
                         : BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);

  int pinned = 0;
  for (int i = 0; i < network->getNbLayers(); ++i) {
    ILayer* layer = network->getLayer(i);
    const char* type = TypeName(layer->getType());
    if (fp32_types.count(type)) {
      bool floating = true;
      for (int j = 0; j < layer->getNbOutputs(); ++j) {
        const DataType t = layer->getOutput(j)->getType();
        floating = floating && (t == DataType::kFLOAT || t == DataType::kHALF);
      }
      if (floating) {
        layer->setPrecision(DataType::kFLOAT);
        for (int j = 0; j < layer->getNbOutputs(); ++j) layer->setOutputType(j, DataType::kFLOAT);
        ++pinned;
      }
    }
    if (acc32_types.count(type)) {
      // FP16 operands, FP32 result: selects FP32-accumulating tensor-core kernels.
      layer->setPrecision(DataType::kHALF);
      for (int j = 0; j < layer->getNbOutputs(); ++j) layer->setOutputType(j, DataType::kFLOAT);
      ++pinned;
    }
    if (list)
      std::cout << i << "\t" << type << "\t" << DataTypeName(layer->getOutput(0)->getType())
                << "\t" << layer->getName() << "\n";
  }

  IOptimizationProfile* profile = builder->createOptimizationProfile();
  for (int i = 0; i < network->getNbInputs(); ++i) {
    ITensor* input = network->getInput(i);
    Dims d = input->getDimensions();
    Dims lo = d, mid = d, hi = d;
    lo.d[0] = min_batch; mid.d[0] = opt_batch; hi.d[0] = max_batch;
    profile->setDimensions(input->getName(), OptProfileSelector::kMIN, lo);
    profile->setDimensions(input->getName(), OptProfileSelector::kOPT, mid);
    profile->setDimensions(input->getName(), OptProfileSelector::kMAX, hi);
  }
  config->addOptimizationProfile(profile);

  std::unique_ptr<ITimingCache> cache;
  if (!timing_cache.empty()) {
    std::ifstream in(timing_cache, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    cache.reset(config->createTimingCache(bytes.data(), bytes.size()));
    config->setTimingCache(*cache, false);
  }

  const auto started = std::chrono::steady_clock::now();
  std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan) { std::cerr << "build failed\n"; return 1; }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::ofstream(engine, std::ios::binary).write(static_cast<const char*>(plan->data()), plan->size());
  if (cache) {
    std::unique_ptr<IHostMemory> saved(config->getTimingCache()->serialize());
    std::ofstream(timing_cache, std::ios::binary).write(static_cast<const char*>(saved->data()), saved->size());
  }
  std::printf("{\"engine\":\"%s\",\"bytes\":%zu,\"build_seconds\":%.1f,\"layers\":%d,\"fp32_pinned\":%d,"
              "\"strongly_typed\":%s,\"fp16\":%s,\"level\":%d}\n",
              engine.c_str(), plan->size(), seconds, network->getNbLayers(), pinned,
              strongly ? "true" : "false", fp16 ? "true" : "false", level);
  return 0;
}

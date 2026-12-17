// * 普通 TensorRT 10.x：动态 batch + prefill/decode + KV cache + greedy 采样
// *
// * 引擎契约：
// *   input_ids          int32 [batch, seq]
// *   past_key_values    fp16  [batch, L, 2, Hkv, past_len, D]
// *   logits             fp32  [batch, vocab]，只包含每条序列最后位置的 logits
// *   present_key_values fp16  [batch, L, 2, Hkv, past_len + seq, D]
// *
// * 引擎内部处理 causal mask 和 RoPE。示例要求 prompt 等长；EOS 请求继续输入 EOS，
// * 不在生成过程中压缩 batch。删除请求时，input_ids、logits 和 KV cache 必须同步压缩。
// *
// * 本例采用 W4A16：指定 Transformer Linear 的权重为 INT4，激活和 KV cache 为 FP16，
// * lm_head 排除量化。logits 仍按上述契约输出 FP32。
// * model_w4a16.onnx 只在选中 Linear 的权重上包含 INT4 Q/DQ 及 scale；不在激活或
// * lm_head 上插入 Q/DQ。权重量化和 scale 在导出前完成，AWQ 还需要校准数据。
// * INT4 只支持显式权重量化；实际能否选用 W4A16 kernel 取决于 TensorRT 和 GPU 支持。
// * 输入输出契约不变时，本文件的调度代码不用改。
// * TensorRT 10.x 从上述 ONNX 构建动态 shape engine：
// * trtexec --onnx=model_w4a16.onnx --saveEngine=model.engine --int4 --fp16 \
// *   --minShapes=input_ids:1x1,past_key_values:1x32x2x8x0x128 \
// *   --optShapes=input_ids:3x1,past_key_values:3x32x2x8x128x128 \
// *   --maxShapes=input_ids:8x4096,past_key_values:8x32x2x8x4095x128
// *
// * 构建：g++ -O2 -std=c++17 hello_llm_dynamic_batch.cpp -o hello_llm_dynamic_batch -lnvinfer
// -lcudart
// * 运行：./hello_llm_dynamic_batch model.engine
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t error = (call);                                           \
        if (error != cudaSuccess) {                                           \
            std::cerr << "CUDA error: " << cudaGetErrorString(error) << "\n"; \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// * TRT 接口：ILogger，自定义 TensorRT 日志接收方式。
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, char const* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << message << "\n";
        }
    }
};

constexpr int kLayers = 32;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kVocab = 151936;
constexpr int kMaxBatch = 8;
constexpr int kMaxSequence = 4096;
constexpr int kMaxNewTokens = 256;
constexpr int32_t kEndOfSentenceToken = 151645;
constexpr size_t kKvElementsPerToken = static_cast<size_t>(kLayers) * 2 * kKvHeads * kHeadDim;

struct DeviceBuffer {
    void* data = nullptr;

    ~DeviceBuffer() {
        if (data != nullptr) {
            cudaFree(data);
        }
    }
};

// * nvinfer1::Dims 是 TRT 的形状类型；make_dims 是本例自定义辅助函数。
nvinfer1::Dims make_dims(std::initializer_list<int64_t> values) {
    nvinfer1::Dims dimensions{};
    dimensions.nbDims = static_cast<int32_t>(values.size());
    std::copy(values.begin(), values.end(), dimensions.d);
    return dimensions;
}

void run_step(nvinfer1::IExecutionContext* execution_context, cudaStream_t stream,
              DeviceBuffer& input_ids, DeviceBuffer& logits, void* past_cache, void* present_cache,
              const int32_t* host_tokens, int batch_size, int sequence_length, int past_length) {
    const size_t token_count = static_cast<size_t>(batch_size) * sequence_length;
    CUDA_CHECK(cudaMemcpyAsync(input_ids.data, host_tokens, token_count * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    // * TRT 接口：setInputShape，设置本次执行的动态输入形状。
    execution_context->setInputShape("input_ids", make_dims({batch_size, sequence_length}));
    execution_context->setInputShape(
        "past_key_values", make_dims({batch_size, kLayers, 2, kKvHeads, past_length, kHeadDim}));

    // * TRT 接口：setTensorAddress，绑定输入和输出的显存地址。
    execution_context->setTensorAddress("input_ids", input_ids.data);
    execution_context->setTensorAddress("past_key_values", past_cache);
    execution_context->setTensorAddress("logits", logits.data);
    execution_context->setTensorAddress("present_key_values", present_cache);

    // * TRT 接口：enqueueV3，将推理异步提交到 CUDA stream。
    if (!execution_context->enqueueV3(stream)) {
        std::cerr << "enqueueV3 failed\n";
        std::exit(1);
    }
}

std::vector<int32_t> greedy_sample(void* device_logits, int batch_size, cudaStream_t stream) {
    const size_t logit_count = static_cast<size_t>(batch_size) * kVocab;
    std::vector<float> host_logits(logit_count);
    CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), device_logits, logit_count * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> tokens(batch_size);
    for (int batch_index = 0; batch_index < batch_size; ++batch_index) {
        const auto row_begin = host_logits.begin() + static_cast<size_t>(batch_index) * kVocab;
        const auto row_end = row_begin + kVocab;
        tokens[batch_index] =
            static_cast<int32_t>(std::max_element(row_begin, row_end) - row_begin);
    }
    return tokens;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " model.engine\n";
        return 1;
    }

    std::ifstream engine_file(argv[1], std::ios::binary);
    if (!engine_file) {
        std::cerr << "cannot open engine\n";
        return 1;
    }
    std::vector<char> engine_data((std::istreambuf_iterator<char>(engine_file)),
                                  std::istreambuf_iterator<char>());

    Logger logger;
    // * TRT 接口：createInferRuntime，创建 TensorRT 运行时。
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    // * TRT 接口：deserializeCudaEngine，把 engine 文件反序列化为 ICudaEngine。
    nvinfer1::ICudaEngine* engine =
        runtime->deserializeCudaEngine(engine_data.data(), engine_data.size());
    // * TRT 接口：createExecutionContext，创建保存本次执行状态的上下文。
    nvinfer1::IExecutionContext* execution_context = engine->createExecutionContext();

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    DeviceBuffer input_ids;
    DeviceBuffer logits;
    DeviceBuffer cache_primary;
    DeviceBuffer cache_secondary;
    CUDA_CHECK(cudaMalloc(&input_ids.data,
                          static_cast<size_t>(kMaxBatch) * kMaxSequence * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&logits.data, static_cast<size_t>(kMaxBatch) * kVocab * sizeof(float)));
    const size_t cache_bytes =
        static_cast<size_t>(kMaxBatch) * kKvElementsPerToken * kMaxSequence * sizeof(uint16_t);
    CUDA_CHECK(cudaMalloc(&cache_primary.data, cache_bytes));
    CUDA_CHECK(cudaMalloc(&cache_secondary.data, cache_bytes));

    // * 示例 token；实际由 tokenizer 生成。batch 可以是引擎 profile 范围内的其他值。
    const std::vector<std::vector<int32_t>> prompts = {
        {151644, 872, 198, 9707},
        {151644, 10234, 198, 3705},
        {151644, 279, 198, 3207},
    };
    const int batch_size = static_cast<int>(prompts.size());
    const int prompt_length = static_cast<int>(prompts[0].size());
    std::vector<int32_t> prompt_tokens;
    for (const std::vector<int32_t>& prompt : prompts) {
        if (static_cast<int>(prompt.size()) != prompt_length) {
            std::cerr << "this example requires equal prompt lengths\n";
            return 1;
        }
        prompt_tokens.insert(prompt_tokens.end(), prompt.begin(), prompt.end());
    }

    // past_cache 指向本步输入的历史 KV；present_cache 指向本步输出的完整 KV。
    // 两者都是预分配的显存 buffer，每步结束后只交换指针，不复制 KV 数据。
    void* past_cache = cache_primary.data;
    void* present_cache = cache_secondary.data;

    // * Prefill：一次处理整个 batch 的 prompt，建立 KV cache。
    run_step(execution_context, stream, input_ids, logits, past_cache, present_cache,
             prompt_tokens.data(), batch_size, prompt_length, 0);
    std::swap(past_cache, present_cache);
    std::vector<int32_t> next_tokens = greedy_sample(logits.data, batch_size, stream);
    int past_length = prompt_length;

    std::vector<std::vector<int32_t>> generated_tokens(batch_size);
    std::vector<bool> finished(batch_size, false);

    // * Decode：每步每条序列只输入一个 token；采样不在 TensorRT engine 内。
    for (int step = 0; step < kMaxNewTokens && past_length < kMaxSequence; ++step) {
        std::vector<int32_t> decode_tokens(batch_size, kEndOfSentenceToken);
        bool all_finished = true;

        for (int batch_index = 0; batch_index < batch_size; ++batch_index) {
            const int32_t token = next_tokens[batch_index];
            if (!finished[batch_index] && token != kEndOfSentenceToken) {
                generated_tokens[batch_index].push_back(token);
                decode_tokens[batch_index] = token;
                all_finished = false;
            } else {
                finished[batch_index] = true;
            }
        }

        if (all_finished) {
            break;
        }

        run_step(execution_context, stream, input_ids, logits, past_cache, present_cache,
                 decode_tokens.data(), batch_size, 1, past_length);
        std::swap(past_cache, present_cache);
        next_tokens = greedy_sample(logits.data, batch_size, stream);
        ++past_length;
    }

    for (int batch_index = 0; batch_index < batch_size; ++batch_index) {
        std::cout << "request " << batch_index << ": ";
        for (int32_t token : generated_tokens[batch_index]) {
            std::cout << token << " ";
        }
        std::cout << "\n";
    }

    delete execution_context;
    delete engine;
    delete runtime;
    cudaStreamDestroy(stream);
    return 0;
}

// 手写 TensorRT C++ LLM 推理骨架 (TRT 10.x, batch=1, 增量 KV cache decode)
//
// 引擎契约 (必须与你的导出/网络定义一致):
//   输入:  input_ids        int32 [1, seq]
//          past_key_values  fp16  [L, 2, Hkv, pastLen, D]   (拼接式 KV; 真实导出常为每层
//          .key/.value)
//   输出:  logits           fp32  [1, V]                    (仅最后位置, lm_head 前 gather)
//          present_key_values fp16 [L, 2, Hkv, pastLen+seq, D]
//   假设引擎内部处理 causal mask 与 RoPE (或另加 cos/sin/mask 输入, 见 tensorrtx/qwen3)
//
// * 使用方法:
// *  1) 构建 (需已安装 TensorRT 10.x 与 CUDA, 头文件/库在默认搜索路径):
// *       g++ -O2 -std=c++17 hello_llm.cpp -o trt_chat -lnvinfer -lcudart
// *     若不在默认路径, 追加 -I<TensorRT>/include -L<TensorRT>/lib -I/usr/local/cuda/include
// *  2) 准备引擎: 先用 trtexec 或自己的导出脚本生成与上述契约一致的 model.engine
// *  3) 运行 (prompt 以 token id 形式传入, 空格分隔):
// *       ./trt_chat model.engine 151644 872 198 9707 151645
// *     程序执行 prefill + 最多 256 步 greedy decode (遇 EOS 151645 提前停止),
// *     将生成的 token id 以空格分隔打印到 stdout; 实际使用时送 tokenizer 解码为文本
// *  注意: kLayers/kKvHeads/kHeadDim/kVocab/kEos 等常量必须与引擎模型一致, 换模型需同步修改
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#define CUDA_CHECK(x)                                                     \
    do {                                                                  \
        cudaError_t e = (x);                                              \
        if (e != cudaSuccess) {                                           \
            std::cerr << "CUDA error: " << cudaGetErrorString(e) << "\n"; \
            std::exit(1);                                                 \
        }                                                                 \
    } while (0)

class Logger : public nvinfer1::ILogger {
    void log(Severity s, char const* msg) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << "[TRT] " << msg << "\n";
    }
};

// 模型常量 — 必须与引擎一致 (实际应从 config.json / 引擎元数据读取)
constexpr int kLayers = 32, kKvHeads = 8, kHeadDim = 128;
constexpr int kVocab = 151936, kMaxSeq = 4096, kEos = 151645;  // Qwen3 词表/EOS 示例
constexpr size_t kKvElemsPerToken = (size_t)kLayers * 2 * kKvHeads * kHeadDim;

static nvinfer1::Dims dims(std::initializer_list<int64_t> v) {
    nvinfer1::Dims d{};
    d.nbDims = (int32_t)v.size();
    std::copy(v.begin(), v.end(), d.d);
    return d;
}

struct DevBuf {
    void* p = nullptr;
    ~DevBuf() {
        if (p) cudaFree(p);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " model.engine tok1 tok2 ...\n";
        return 1;
    }
    // prompt 已 tokenize (实际用 tokenizer.cpp / HF tokenizers C++ 绑定编码文本)
    std::vector<int32_t> prompt;
    for (int i = 2; i < argc; ++i) {
        prompt.push_back(std::atoi(argv[i]));
    }

    // 1. 加载引擎 + 创建执行上下文
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Logger logger;
    auto* runtime = nvinfer1::createInferRuntime(logger);
    auto* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    auto* ctx = engine->createExecutionContext();
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 2. 分配缓冲: KV 双缓冲, 每步指针交换, 避免 present→past 的 D2D 拷贝
    DevBuf dInput, dLogits, dKvA, dKvB;
    CUDA_CHECK(cudaMalloc(&dInput.p, (size_t)kMaxSeq * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dLogits.p, (size_t)kVocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dKvA.p, kKvElemsPerToken * kMaxSeq * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dKvB.p, kKvElemsPerToken * kMaxSeq * sizeof(uint16_t)));
    void* past = dKvA.p;
    void* present = dKvB.p;
    std::vector<float> hLogits(kVocab);

    // 单步前向: 喂 seq 个 token + pastLen 历史 KV, 返回 greedy token
    auto runStep = [&](int32_t const* tokens, int seq, int pastLen) -> int32_t {
        CUDA_CHECK(cudaMemcpyAsync(dInput.p, tokens, seq * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream));
        ctx->setInputShape("input_ids", dims({1, seq}));
        ctx->setInputShape("past_key_values", dims({kLayers, 2, kKvHeads, pastLen, kHeadDim}));
        ctx->setTensorAddress("input_ids", dInput.p);
        ctx->setTensorAddress("past_key_values", past);
        ctx->setTensorAddress("logits", dLogits.p);
        ctx->setTensorAddress("present_key_values", present);
        if (!ctx->enqueueV3(stream)) {
            std::cerr << "enqueueV3 failed\n";
            std::exit(1);
        }
        // 注意: hLogits 是 pageable 内存, D2H 到 pageable 时 Async 实际会阻塞到拷贝完成;
        // 真异步需 cudaHostAlloc 的 pinned 内存。Jetson Orin 等统一内存平台上,
        // 可用 cudaHostAlloc 缓冲直接绑定 logits 输出, 省掉这次拷贝 (零拷贝)
        CUDA_CHECK(cudaMemcpyAsync(hLogits.data(), dLogits.p, kVocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::swap(past, present);  // present 成为下一步的 past, 零拷贝
        // greedy argmax (生产应在 GPU 上做 top-k/top-p/temperature 采样, 避免全词表 D2H)
        return (int32_t)(std::max_element(hLogits.begin(), hLogits.end()) - hLogits.begin());
    };

    // 3. Prefill: 整段 prompt 一次前向, 建立 KV cache
    //    pastLen=0 表示无历史 KV; 引擎只输出 prompt 最后位置的 logits,
    //    argmax 得到的就是第 1 个生成 token; 此后 KV 长度 = prompt 长度
    int pastLen = (int)prompt.size();
    int32_t token = runStep(prompt.data(), (int)prompt.size(), /*pastLen=*/0);

    // 4. Decode: 每步只喂 1 个新 token, 复用历史 KV (增量, 非全量重算)
    //    每步计算量 O(1) token × O(pastLen) attention, 而非重算整段序列;
    //    KV cache 用空间换时间, 这也是显存随生成长度线性增长的原因
    std::vector<int32_t> out;
    // 双重上限: 最多生成 256 个新 token, 且总序列长 (prompt+生成) 不超过 kMaxSeq
    for (int t = 0; t < 256 && pastLen < kMaxSeq; ++t) {
        if (token == kEos) break;  // 模型输出结束符, 提前停止
        out.push_back(token);
        // 喂上一步的 token, 带上 pastLen 长度的历史 KV, 得到下一个 token
        token = runStep(&token, 1, pastLen);
        ++pastLen;  // 本步 token 的 KV 已追加进 cache, 历史长度 +1
    }

    // 5. 输出 token ids (实际送 tokenizer decode 成文本)
    for (auto id : out) std::cout << id << " ";
    std::cout << "\n";

    delete ctx;
    delete engine;
    delete runtime;
    cudaStreamDestroy(stream);
    return 0;
}
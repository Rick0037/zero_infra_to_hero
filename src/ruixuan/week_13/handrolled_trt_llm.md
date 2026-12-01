# 手写 TensorRT C++ API + 自写 decode 循环：LLM 推理实现指南

> 适用 TensorRT 10.x。API 签名已对照官方 `NvInferRuntime.h` 核实；参考实现已读源码核实。
> 背景：TRT-LLM 1.2 移除 TensorRT 后端、1.3 移除 C++ Executor API 后，"纯 C++ 跑 TRT 引擎的 LLM 运行时" 官方主推只剩 Edge-LLM，但手写路线永远可行——Edge-LLM 本质就是这条路的产品化。

---

## 1. 核心设计决策：KV cache 放哪

这是手写路线的第一个分叉，决定整个代码形态：

| 方案 | 引擎 I/O | C++ 侧负担 | 谁在用 |
|---|---|---|---|
| **A. 显式 KV I/O** | `past_kv` 进、`present_kv` 出 | 自己管 KV 缓冲、每步喂历史 | tensorrtx、多数手写 demo |
| **B. Plugin 内部管 KV** | 只有 tokens/logits | 几乎不管 KV | DriveOS LLM SDK 的 `AttentionPlugin`、Edge-LLM、TRT-LLM |

- **方案 A**：不用写 plugin，适合入门和理解机制。
- **方案 B**：生产形态（paged KV、in-place 更新、零拷贝），但要写 `IPluginV3` + KV 池管理，工作量大。

本文骨架走 **方案 A**，并讲清楚 B 差在哪。

---

## 2. 引擎契约

引擎必须暴露以下 I/O（骨架假设，需与你的导出/网络定义一致）：

| 张量 | 类型 / 形状 | 说明 |
|---|---|---|
| `input_ids`（输入） | int32 `[1, seq]` | batch=1 |
| `past_key_values`（输入） | fp16 `[L, 2, Hkv, pastLen, D]` | 拼接式 KV；真实导出常为每层 `.key/.value` |
| `logits`（输出） | fp32 `[1, V]` | **只输出最后位置**（lm_head 前 gather），否则 prefill 时 seq×vocab 缓冲巨大 |
| `present_key_values`（输出） | fp16 `[L, 2, Hkv, pastLen+seq, D]` | 历史 + 新 token 的 KV |

假设引擎内部处理 causal mask 与 RoPE（或另加 `cos/sin/mask` 输入，见 tensorrtx/qwen3 的做法）。

---

## 3. decode 循环核心

```cpp
auto runStep = [&](int32_t const* tokens, int seq, int pastLen) -> int32_t {
    cudaMemcpyAsync(dInput, tokens, seq*4, cudaMemcpyHostToDevice, stream);
    ctx->setInputShape("input_ids", dims({1, seq}));
    ctx->setInputShape("past_key_values", dims({kLayers,2,kKvHeads,pastLen,kHeadDim}));
    ctx->setTensorAddress("input_ids", dInput);
    ctx->setTensorAddress("past_key_values", past);
    ctx->setTensorAddress("logits", dLogits);
    ctx->setTensorAddress("present_key_values", present);
    ctx->enqueueV3(stream);                       // TRT 10.x 执行 API
    cudaMemcpyAsync(hLogits, dLogits, kVocab*4, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    std::swap(past, present);                     // 双缓冲指针交换, 省掉 D2D 拷贝
    return argmax(hLogits);                       // greedy
};

// Prefill: 整段 prompt 一次前向, pastLen=0, 建立 KV
int32_t token = runStep(prompt.data(), prompt.size(), 0);
int pastLen = prompt.size();

// Decode: 每步只喂 1 个新 token + 复用历史 KV (增量, 不是全量重算)
for (int t = 0; t < 256; ++t) {
    if (token == kEos) break;
    out.push_back(token);
    token = runStep(&token, 1, pastLen);          // seq=1 是 decode 快的根本原因
    ++pastLen;
}
```

**prefill/decode 不对称**（面试要点）：

- prefill 算 N 个 token → **compute-bound**；
- decode 每步只算 1 个 token，但要读全部历史 KV → **bandwidth-bound**。

这正是边缘平台（如 Thor 273 GB/s 共享 LPDDR）的带宽瓶颈所在。

### 诚实的坑（骨架做了简化）

- `pastLen=0` 要求引擎 optimization profile 的 min 允许 0；有的导出 prefill/decode 用两个 profile 甚至两个引擎。
- 真实 Qwen/Llama 导出是**每层** `past_key_values.i.key/value` + GQA（`Hkv≠H`），循环绑定即可；RoPE/mask 有的引擎内部处理，有的像 tensorrtx 那样显式传 `cos/sin/mask`。
- greedy CPU argmax 是简化；生产在 GPU 上做 top-k/top-p 采样，避免全词表 D2H。
- batch=1；多 batch 要处理不同长度的 mask + KV 布局 `[batch,...]`。

---

## 4. 引擎从哪来（三条路）

### 4.1 ONNX 导出 + trtexec（最快）

导出带 past/present KV 的 ONNX，然后：

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 \
  --minShapes=input_ids:1x1,past_key_values:32x2x8x0x128 \
  --optShapes=input_ids:1x128,past_key_values:32x2x8x128x128 \
  --maxShapes=input_ids:1x1,past_key_values:32x2x8x4096x128
```

### 4.2 TRT network API 逐层搭（tensorrtx 风格）

权重导成 `.wts`，C++ 里 `network->addMatrixMultiply/...` 搭网络，可插自定义 plugin。

### 4.3 Plugin 管 KV（方案 B）

写 attention plugin 持有 KV 池，引擎 I/O 只剩 tokens/logits。

---

## 5. 可对照的参考实现（已核实）

### tensorrtx/qwen3

<https://github.com/wang-xinyu/tensorrtx/tree/main/qwen3>

Qwen3-0.6B 手写 TRT C++，含 `apply_rotary_pos_emb` plugin + tokenizer.cpp。

**但注意**（已读 `qwen3.cpp` 源码核实）：

- `generate()` 每步重跑整段 `input_ids`；
- KV 输入 shape 恒为 0（`Dims4{...,0,...}`）；
- 类名就叫 `Qwen3PrefillRunner`。

也就是说它是**全量重算**（O(N²)），KV 管线搭了但没用上。拿它学引擎搭建和 API mechanics 很好，decode 循环要换成本文的增量版。

### DriveOS LLM SDK

<https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/drive-os-linux-sdk/embedded-software-components/DRIVE_AGX_SoC/LLM_SDK/llm_sdk.html>

方案 B 的官方样例：`AttentionPlugin` 节点带 `kv_cache_capacity` 字段，KV 在 plugin 内管理。

---

## 6. 离生产还差什么（= Edge-LLM 的价值）

手写骨架缺：

- paged KV（显存碎片）
- 连续批处理（多请求）
- GPU 采样
- 投机解码
- KV 复用

把这些补齐就是 Edge-LLM 做的事。

**连到 dequant 方向**：W4A16 在这条路线里发生在你写的 GEMM plugin 内——DriveOS 文档明说 TRT 原生 INT4 GEMV 慢，所以用 `int4GroupwiseGemmPlugin` 把 dq+GEMM 融合，这正是 dequant kernel 工作的落点。

---

## 7. Takeaway

手写路线 = **"引擎暴露 KV I/O + C++ 写 prefill/decode 循环 + 双缓冲管 KV"**，核心是 decode 每步只算 1 token 复用历史 KV；tensorrtx/qwen3 可参考但它是全量重算，生产形态（plugin 管 KV + paged + 批处理）就是 Edge-LLM。

---

## 附录：完整骨架代码

构建：

```bash
g++ -O2 -std=c++17 handrolled_trt_llm.cpp -o trt_chat -lnvinfer -lcudart
```

运行（prompt 已 tokenize）：

```bash
./trt_chat model.engine tok1 tok2 tok3 ...
```

```cpp
// 手写 TensorRT C++ LLM 推理骨架 (TRT 10.x, batch=1, 增量 KV cache decode)
//
// 引擎契约 (必须与你的导出/网络定义一致):
//   输入:  input_ids        int32 [1, seq]
//          past_key_values  fp16  [L, 2, Hkv, pastLen, D]   (拼接式 KV; 真实导出常为每层 .key/.value)
//   输出:  logits           fp32  [1, V]                    (仅最后位置, lm_head 前 gather)
//          present_key_values fp16 [L, 2, Hkv, pastLen+seq, D]
//   假设引擎内部处理 causal mask 与 RoPE (或另加 cos/sin/mask 输入, 见 tensorrtx/qwen3)
//
// 构建: g++ -O2 -std=c++17 handrolled_trt_llm.cpp -o trt_chat -lnvinfer -lcudart
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#define CUDA_CHECK(x)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t e = (x);                                                                                           \
        if (e != cudaSuccess)                                                                                          \
        {                                                                                                              \
            std::cerr << "CUDA error: " << cudaGetErrorString(e) << "\n";                                              \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

class Logger : public nvinfer1::ILogger
{
    void log(Severity s, char const* msg) noexcept override
    {
        if (s <= Severity::kWARNING)
            std::cerr << "[TRT] " << msg << "\n";
    }
};

// 模型常量 — 必须与引擎一致 (实际应从 config.json / 引擎元数据读取)
constexpr int kLayers = 32, kKvHeads = 8, kHeadDim = 128;
constexpr int kVocab = 151936, kMaxSeq = 4096, kEos = 151645; // Qwen3 词表/EOS 示例
constexpr size_t kKvElemsPerToken = (size_t) kLayers * 2 * kKvHeads * kHeadDim;

static nvinfer1::Dims dims(std::initializer_list<int64_t> v)
{
    nvinfer1::Dims d{};
    d.nbDims = (int32_t) v.size();
    std::copy(v.begin(), v.end(), d.d);
    return d;
}

struct DevBuf
{
    void* p = nullptr;
    ~DevBuf()
    {
        if (p)
            cudaFree(p);
    }
};

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "usage: " << argv[0] << " model.engine tok1 tok2 ...\n";
        return 1;
    }
    // prompt 已 tokenize (实际用 tokenizer.cpp / HF tokenizers C++ 绑定编码文本)
    std::vector<int32_t> prompt;
    for (int i = 2; i < argc; ++i)
        prompt.push_back(std::atoi(argv[i]));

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
    CUDA_CHECK(cudaMalloc(&dInput.p, (size_t) kMaxSeq * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dLogits.p, (size_t) kVocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dKvA.p, kKvElemsPerToken * kMaxSeq * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dKvB.p, kKvElemsPerToken * kMaxSeq * sizeof(uint16_t)));
    void* past = dKvA.p;
    void* present = dKvB.p;
    std::vector<float> hLogits(kVocab);

    // 单步前向: 喂 seq 个 token + pastLen 历史 KV, 返回 greedy token
    auto runStep = [&](int32_t const* tokens, int seq, int pastLen) -> int32_t {
        CUDA_CHECK(cudaMemcpyAsync(dInput.p, tokens, seq * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ctx->setInputShape("input_ids", dims({1, seq}));
        ctx->setInputShape("past_key_values", dims({kLayers, 2, kKvHeads, pastLen, kHeadDim}));
        ctx->setTensorAddress("input_ids", dInput.p);
        ctx->setTensorAddress("past_key_values", past);
        ctx->setTensorAddress("logits", dLogits.p);
        ctx->setTensorAddress("present_key_values", present);
        if (!ctx->enqueueV3(stream))
        {
            std::cerr << "enqueueV3 failed\n";
            std::exit(1);
        }
        CUDA_CHECK(cudaMemcpyAsync(hLogits.data(), dLogits.p, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::swap(past, present); // present 成为下一步的 past, 零拷贝
        // greedy argmax (生产应在 GPU 上做 top-k/top-p/temperature 采样, 避免全词表 D2H)
        return (int32_t) (std::max_element(hLogits.begin(), hLogits.end()) - hLogits.begin());
    };

    // 3. Prefill: 整段 prompt 一次前向, 建立 KV cache
    int pastLen = (int) prompt.size();
    int32_t token = runStep(prompt.data(), (int) prompt.size(), /*pastLen=*/0);

    // 4. Decode: 每步只喂 1 个新 token, 复用历史 KV (增量, 非全量重算)
    std::vector<int32_t> out;
    for (int t = 0; t < 256 && pastLen < kMaxSeq; ++t)
    {
        if (token == kEos)
            break;
        out.push_back(token);
        token = runStep(&token, 1, pastLen);
        ++pastLen;
    }

    // 5. 输出 token ids (实际送 tokenizer decode 成文本)
    for (auto id : out)
        std::cout << id << " ";
    std::cout << "\n";

    delete ctx;
    delete engine;
    delete runtime;
    cudaStreamDestroy(stream);
    return 0;
}
```

---

## Sources

- [tensorrtx/qwen3（已读源码核实）](https://github.com/wang-xinyu/tensorrtx/tree/main/qwen3)
- [DriveOS LLM SDK 文档（AttentionPlugin / INT4 plugin）](https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/drive-os-linux-sdk/embedded-software-components/DRIVE_AGX_SoC/LLM_SDK/llm_sdk.html)
- [TensorRT 10.13 NvInferRuntime.h（API 签名核实）](https://github.com/NVIDIA/TensorRT/blob/release/10.13/include/NvInferRuntime.h)
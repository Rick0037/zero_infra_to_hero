// FP16 Linear：output = input × weightᵀ，使用 FP32 累加。
// 构建：nvcc -O2 -std=c++17 cublas_linear_fp16.cu -o cublas_linear_fp16 -lcublas -lcudart
// 运行：./cublas_linear_fp16
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <iostream>

int main() {
    constexpr int token_count = 2;
    constexpr int input_features = 3;
    constexpr int output_features = 2;

    // input: [2, 3]，两个 token。
    const half input_host[token_count * input_features] = {
        __float2half(1.0f), __float2half(2.0f), __float2half(3.0f),
        __float2half(4.0f), __float2half(5.0f), __float2half(6.0f),
    };

    // PyTorch Linear 权重布局：[output_features, input_features] = [2, 3]。
    const half weight_host[output_features * input_features] = {
        __float2half(1.0f), __float2half(0.0f), __float2half(1.0f),
        __float2half(0.0f), __float2half(1.0f), __float2half(1.0f),
    };

    half* input_device = nullptr;
    half* weight_device = nullptr;
    half* output_device = nullptr;
    cudaMalloc(&input_device, sizeof(input_host));
    cudaMalloc(&weight_device, sizeof(weight_host));
    cudaMalloc(&output_device, token_count * output_features * sizeof(half));
    cudaMemcpy(input_device, input_host, sizeof(input_host), cudaMemcpyHostToDevice);
    cudaMemcpy(weight_device, weight_host, sizeof(weight_host), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // cuBLAS 是列主序：计算 outputᵀ = weight × inputᵀ，等价于行主序 input × weightᵀ。
    cublasStatus_t status = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, output_features, token_count, input_features,
        &alpha, weight_device, CUDA_R_16F, input_features, input_device, CUDA_R_16F,
        input_features, &beta, output_device, CUDA_R_16F, output_features,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cublasGemmEx failed: " << status << "\n";
        return 1;
    }

    half output_host[token_count * output_features];
    cudaMemcpy(output_host, output_device, sizeof(output_host), cudaMemcpyDeviceToHost);

    // 预期输出：4 5 10 11。
    for (int token_index = 0; token_index < token_count; ++token_index) {
        for (int output_index = 0; output_index < output_features; ++output_index) {
            const int element_index = token_index * output_features + output_index;
            std::cout << __half2float(output_host[element_index]) << " ";
        }
        std::cout << "\n";
    }

    cublasDestroy(handle);
    cudaFree(input_device);
    cudaFree(weight_device);
    cudaFree(output_device);
    return 0;
}

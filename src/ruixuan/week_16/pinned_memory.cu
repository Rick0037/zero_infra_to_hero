#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>

__global__ void add_two(const float* input, float* output, const int N_size) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    if (gid < N_size) {
        output[gid] = input[gid] + 2;
    }
    return;
}

int main() {
    constexpr int N = 50;
    constexpr size_t byte_count = N * sizeof(float);

    //* -----1. host pined memory
    float* host_input = nullptr;
    float* host_output = nullptr;

    // 页锁定内存可由 DMA 直接访问，配合非默认 stream 使用异步拷贝。

    cudaHostAlloc((void**)&host_input, byte_count, cudaHostAllocDefault);
    cudaHostAlloc((void**)&host_output, byte_count, cudaHostAllocDefault);

    for (int element_index = 0; element_index < byte_count; ++element_index) {
        host_input[element_index] = element_index;
    }

    //* ---2. device memory
    float* device_input = nullptr;
    float* device_output = nullptr;
    cudaMalloc(&device_input, byte_count);
    cudaMalloc(&device_output, byte_count);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaMemcpyAsync(device_input, host_input, byte_count, cudaMemcpyHostToDevice, stream);
    add_two<<<1, byte_count, 0, stream>>>(device_input, device_output, byte_count);
    // 把 device_output 的 byte_count 字节异步拷贝到 pinned host_output，并排在当前 stream 的 kernel
    // 后执行。
    cudaMemcpyAsync(host_output, device_output, byte_count, cudaMemcpyDeviceToHost, stream);

    // 等待该 stream 中的 H2D、kernel、D2H 全部完成。
    cudaStreamSynchronize(stream);

    for (int element_index = 0; element_index < byte_count; ++element_index) {
        std::printf("%.1f ", host_output[element_index]);
    }
    std::printf("\n");

    cudaStreamDestroy(stream);
    cudaFree(device_input);
    cudaFree(device_output);
    cudaFreeHost(host_input);
    cudaFreeHost(host_output);
    return 0;
}

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

// 标量版本：每个线程加载 1 个 float
__global__ void scalar_copy(float* dst, float* src, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        dst[tid] = src[tid];
    }
}

// 向量化版本：每个线程加载 4 个 float
__global__ void vectorized_copy(float* dst, float* src, int N) {
    int gid = threadIdx.x + blockIdx.x * blockDim.x;
    for (int i = gid; i < N / 4; i += blockDim.x * gridDim.x) {
        float4 temp_value = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<float4*>(dst)[i] = temp_value;
    }

    // * start at  N / 4 * 4 + gid
    for (int i = N / 4 * 4 + gid; i < N; i += blockDim.x * gridDim.x) {
        dst[i] = src[i];
    }
}

__device__ float warp_level_reduce(float value) {
    for (int offset = 16; offset >= 1; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void vectorized_sum(float* input, float* output, int N) {
    int gid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;

    for (int i = gid; i < N / 4; i += stride) {
        float4 temp_value = reinterpret_cast<const float4*>(input)[i];
        sum += temp_value.x + temp_value.y + temp_value.z + temp_value.w;
    }

    // 处理尾部不足4个的元素
    for (int i = N / 4 * 4 + gid; i < N; i += stride) {
        sum += input[i];
    }

    sum = warp_level_reduce(sum);

    __shared__ float smem[32];

    int warp_idx = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if (lane_id == 0) {
        smem[warp_idx] = sum;
    }
    __syncthreads();

    if (warp_idx == 0) {
        sum = lane_id < (blockDim.x / 32) ? smem[lane_id] : 0.0;
    }
    __syncthreads();

    if (warp_idx == 0) {
        sum = warp_level_reduce(sum);
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }

    return;
}

int main() {
    constexpr int element_count = 103;  // 故意取 4 的倍数以外，验证尾部处理
    constexpr int thread_count = 128;
    constexpr int block_count = 4;

    std::vector<float> host_src(element_count);
    for (int element_index = 0; element_index < element_count; ++element_index) {
        host_src[element_index] = static_cast<float>(element_index + 1);
    }
    std::vector<float> host_scalar_dst(element_count, -1.0f);
    std::vector<float> host_vector_dst(element_count, -1.0f);
    std::vector<float> host_block_sums(block_count, 0.0f);

    const size_t byte_count = element_count * sizeof(float);
    float* device_src = nullptr;
    float* device_scalar_dst = nullptr;
    float* device_vector_dst = nullptr;
    float* device_block_sums = nullptr;
    cudaMalloc(&device_src, byte_count);
    cudaMalloc(&device_scalar_dst, byte_count);
    cudaMalloc(&device_vector_dst, byte_count);
    cudaMalloc(&device_block_sums, block_count * sizeof(float));
    cudaMemcpy(device_src, host_src.data(), byte_count, cudaMemcpyHostToDevice);

    scalar_copy<<<block_count, thread_count>>>(device_scalar_dst, device_src, element_count);
    vectorized_copy<<<block_count, thread_count>>>(device_vector_dst, device_src, element_count);
    vectorized_sum<<<block_count, thread_count>>>(device_src, device_block_sums, element_count);

    cudaError_t error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    cudaMemcpy(host_scalar_dst.data(), device_scalar_dst, byte_count, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_vector_dst.data(), device_vector_dst, byte_count, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_block_sums.data(), device_block_sums, block_count * sizeof(float),
               cudaMemcpyDeviceToHost);

    bool scalar_ok = true;
    bool vector_ok = true;
    for (int element_index = 0; element_index < element_count; ++element_index) {
        if (host_scalar_dst[element_index] != host_src[element_index]) {
            scalar_ok = false;
        }
        if (host_vector_dst[element_index] != host_src[element_index]) {
            vector_ok = false;
        }
    }

    // 1 + 2 + ... + element_count
    const float expected_sum =
        static_cast<float>(element_count) * static_cast<float>(element_count + 1) / 2.0f;
    float reduced_sum = 0.0f;
    for (float block_sum : host_block_sums) {
        reduced_sum += block_sum;
    }
    const bool sum_ok = reduced_sum == expected_sum;

    std::printf("scalar: %s, vectorized: %s, vectorized_sum: %s (got %.0f, expected %.0f)\n",
                scalar_ok ? "PASS" : "FAIL", vector_ok ? "PASS" : "FAIL",
                sum_ok ? "PASS" : "FAIL", reduced_sum, expected_sum);

    cudaFree(device_src);
    cudaFree(device_scalar_dst);
    cudaFree(device_vector_dst);
    cudaFree(device_block_sums);
    return (scalar_ok && vector_ok && sum_ok) ? 0 : 1;
}
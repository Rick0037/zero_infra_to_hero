#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

#include <vector>

__device__ float warp_level_reduce(float value) {
    for (int offset = 16; offset >= 1; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void BlockReduce(const float* input, float* output, int SIZE) {
    // 1024 / 32 = 512 / 16 = 256 / 8 = 128 / 4 = 64 / 2 = 32
    __shared__ float smem[32];
    int warp_idx = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    int gid = threadIdx.x + blockDim.x * blockIdx.x;
    float temp_value{0.0};
    for (int i = gid; i < SIZE; i += blockDim.x * gridDim.x) {
        temp_value += input[i];
    }

    temp_value = warp_level_reduce(temp_value);
    if (lane_id == 0) {
        smem[warp_idx] = temp_value;
    }
    __syncthreads();

    int numWarps = blockDim.x / 32;
    if (warp_idx == 0) {
        temp_value = (lane_id < numWarps) ? smem[lane_id] : 0.0;
        temp_value = warp_level_reduce(temp_value);
    }
    __syncthreads();

    //! 每个block 只用他得第一个 lane 写入最终得output
    if (threadIdx.x == 0) {
        output[blockIdx.x] = temp_value;
    }

    return;
}

int main() {
    constexpr int element_count = 1 << 20;
    constexpr int thread_count = 256;
    constexpr int block_count = (element_count + thread_count - 1) / thread_count;

    std::vector<float> host_input(element_count, 1.0f);
    std::vector<float> host_block_sums(block_count);

    float* device_input = nullptr;
    float* device_block_sums = nullptr;
    cudaMalloc(&device_input, element_count * sizeof(float));
    cudaMalloc(&device_block_sums, block_count * sizeof(float));
    cudaMemcpy(device_input, host_input.data(), element_count * sizeof(float),
               cudaMemcpyHostToDevice);

    BlockReduce<<<block_count, thread_count>>>(device_input, device_block_sums, element_count);

    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        // printf(stderr, "launch failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        // printf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    cudaMemcpy(host_block_sums.data(), device_block_sums, block_count * sizeof(float),
               cudaMemcpyDeviceToHost);

    float final_sum = 0.0f;
    for (float block_sum : host_block_sums) {
        final_sum += block_sum;
    }

    const float expected_sum = static_cast<float>(element_count);
    printf("sum = %.0f, expected = %.0f, %s\n", final_sum, expected_sum,
           final_sum == expected_sum ? "PASS" : "FAIL");

    cudaFree(device_input);
    cudaFree(device_block_sums);
    return final_sum == expected_sum ? 0 : 1;
}

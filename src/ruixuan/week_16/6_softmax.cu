#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

__device__ float warp_level_sum(float val) {
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ float reduce_sum(const float* input_start, const float max_value, int count) {
    int tid = threadIdx.x;
    float sum_value = 0.0;
    for (int j = tid; j < count; j += blockDim.x) {
        sum_value += std::exp(input_start[j] - max_value);
    }
    sum_value = warp_level_sum(sum_value);
    __shared__ float smem[32];
    int lane_id = tid % 32;
    int warp_idx = tid / 32;
    if (lane_id == 0) {
        smem[warp_idx] = sum_value;
    }
    __syncthreads();

    if (warp_idx == 0) {
        sum_value = (lane_id < (blockDim.x / 32)) ? smem[lane_id] : 0.0;
    }
    __syncthreads();

    if (warp_idx == 0) {
        sum_value = warp_level_sum(sum_value);
        smem[warp_idx] = sum_value;
    }
    __syncthreads();
    sum_value = smem[0];

    return sum_value;
}

__device__ float warp_level_max(float val) {
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ float block_max(const float* input_strat, int cols) {
    int tid = threadIdx.x;
    float max_value = -INFINITY;
    for (int j = tid; j < cols; j += blockDim.x) {
        max_value = fmax(max_value, input_strat[j]);
    }
    max_value = warp_level_max(max_value);
    __shared__ float smem[32];
    int lane_id = tid % 32;
    int warp_idx = tid / 32;
    if (lane_id == 0) {
        smem[warp_idx] = max_value;
    }
    __syncthreads();

    if (warp_idx == 0) {
        max_value = (lane_id < (blockDim.x / 32)) ? smem[lane_id] : -INFINITY;
    }
    __syncthreads();

    if (warp_idx == 0) {
        max_value = warp_level_max(max_value);
        smem[warp_idx] = max_value;
    }
    __syncthreads();
    max_value = smem[0];

    return max_value;
}

// input: [rows, cols]，output: [rows, cols]，逐行 softmax
__global__ void softmax(const float* input, float* output, int rows, int cols) {
    // 自己写 kernel
    int bid = blockIdx.x;

    int tid = threadIdx.x;
    for (int i = bid; i < rows; i += gridDim.x) {
        const float* input_start = input + i * cols;
        float* output_start = output + i * cols;
        float max_value = block_max(input_start, cols);

        float sum = reduce_sum(input_start, max_value, cols);

        for (int j = tid; j < cols; j += blockDim.x) {
            output_start[j] = std::exp(input_start[j] - max_value) / sum;
        }
    }
}

// v0：一个线程处理一行 先求 max 之后求exp(x-max) 求和, 最后 除一下
__global__ void softmax_v0(const float* input, float* output, int rows, int cols) {
    // 自己写 kernel
    int tid = threadIdx.x;
    for (int i = tid; i < rows; i += blockDim.x) {
        const float* row_start = input + i * cols;
        float* output_start = output + i * cols;
        float max_value = -INFINITY;
        for (int j = 0; j < cols; j++) {
            max_value = fmax(max_value, row_start[j]);
        }
        float sum = 0.0;
        for (int j = 0; j < cols; j++) {
            sum += std::exp(row_start[j] - max_value);
        }
        for (int j = 0; j < cols; j++) {
            output_start[j] = std::exp(row_start[j] - max_value) / sum;
        }
    }
}

int main() {
    constexpr int rows = 1024;
    constexpr int cols = 4096;
    constexpr int block_size = 256;
    constexpr double tolerance = 1e-4;

    const int element_count = rows * cols;
    std::vector<float> host_input(element_count);
    for (int element_index = 0; element_index < element_count; ++element_index) {
        host_input[element_index] = static_cast<float>(element_index % 100) / 10.0f - 5.0f;
    }

    std::vector<float> host_result(element_count);
    for (int row = 0; row < rows; ++row) {
        float max_value = host_input[row * cols];
        for (int col = 1; col < cols; ++col) {
            max_value = std::fmax(max_value, host_input[row * cols + col]);
        }
        double sum = 0.0;
        for (int col = 0; col < cols; ++col) {
            const float exp_value = std::exp(host_input[row * cols + col] - max_value);
            host_result[row * cols + col] = exp_value;
            sum += exp_value;
        }
        for (int col = 0; col < cols; ++col) {
            host_result[row * cols + col] = static_cast<float>(host_result[row * cols + col] / sum);
        }
    }

    const size_t byte_count = static_cast<size_t>(element_count) * sizeof(float);
    float* device_input = nullptr;
    float* device_output = nullptr;
    cudaMalloc(&device_input, byte_count);
    cudaMalloc(&device_output, byte_count);
    cudaMemcpy(device_input, host_input.data(), byte_count, cudaMemcpyHostToDevice);

    softmax<<<rows, block_size>>>(device_input, device_output, rows, cols);

    cudaError_t error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    std::vector<float> host_output(element_count);
    cudaMemcpy(host_output.data(), device_output, byte_count, cudaMemcpyDeviceToHost);

    bool softmax_ok = true;
    for (int element_index = 0; element_index < element_count; ++element_index) {
        const double diff = std::fabs(host_output[element_index] - host_result[element_index]);
        if (!(diff <= tolerance)) {
            softmax_ok = false;
        }
    }
    std::printf("softmax: %s\n", softmax_ok ? "PASS" : "FAIL");

    softmax_v0<<<rows, 1>>>(device_input, device_output, rows, cols);
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    cudaMemcpy(host_output.data(), device_output, byte_count, cudaMemcpyDeviceToHost);
    bool softmax_v0_ok = true;
    for (int element_index = 0; element_index < element_count; ++element_index) {
        const double diff = std::fabs(host_output[element_index] - host_result[element_index]);
        if (!(diff <= tolerance)) {
            softmax_v0_ok = false;
        }
    }
    std::printf("softmax_v0: %s\n", softmax_v0_ok ? "PASS" : "FAIL");

    cudaFree(device_input);
    cudaFree(device_output);
    return (softmax_ok && softmax_v0_ok) ? 0 : 1;
}

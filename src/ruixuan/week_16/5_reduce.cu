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

// input: [count]，output: [block_count]，每个 block 的部分和，由 host 汇总
__global__ void reduce_sum(const float* input, float* output, int count) {
    // 自己写 kernel
    int gid = threadIdx.x + blockDim.x * blockIdx.x;
    int count_4 = count / 4;
    const float4* temp_start = reinterpret_cast<const float4*>(input);
    float4 temp_value{};
    float sum{0.0};

    for (int i = gid; i < count_4; i += blockDim.x * gridDim.x) {
        temp_value = temp_start[i];
        sum += temp_value.x + temp_value.y + temp_value.w + temp_value.z;
    }

    for (int i = gid + count_4 * 4; i < count; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    sum = warp_level_sum(sum);

    __shared__ float smem[32];

    int lane_id = threadIdx.x % 32;
    int warp_index = threadIdx.x / 32;

    if (lane_id == 0) {
        smem[warp_index] = sum;
    }
    __syncthreads();

    if (warp_index == 0) {
        sum = lane_id < (blockDim.x / 32) ? smem[lane_id] : 0.0;
        sum = warp_level_sum(sum);
    }

    if (threadIdx.x == 0) {
        // atomicAdd(output, sum);
        output[blockIdx.x] = sum;
    }
    return;
}

int main() {
    constexpr int count = 1 << 25;
    constexpr int block_size = 256;
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    int active_blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_sm, reduce_sum, block_size, 0);
    const int block_count = sm_count * active_blocks_per_sm * 8;

    std::vector<float> host_input(count);
    for (int element_index = 0; element_index < count; ++element_index) {
        host_input[element_index] = 1.0f;
    }

    double host_result = 0.0;
    for (int element_index = 0; element_index < count; ++element_index) {
        host_result += host_input[element_index];
    }

    const size_t input_byte_count = count * sizeof(float);
    const size_t output_byte_count = static_cast<size_t>(block_count) * sizeof(float);
    float* device_input = nullptr;
    float* device_output = nullptr;
    cudaMalloc(&device_input, input_byte_count);
    cudaMalloc(&device_output, output_byte_count);
    cudaMemcpy(device_input, host_input.data(), input_byte_count, cudaMemcpyHostToDevice);

    reduce_sum<<<block_count, block_size>>>(device_input, device_output, count);

    cudaError_t error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    std::vector<float> host_block_sums(block_count);
    cudaMemcpy(host_block_sums.data(), device_output, output_byte_count, cudaMemcpyDeviceToHost);
    double device_result = 0.0;
    for (int block_index = 0; block_index < block_count; ++block_index) {
        device_result += host_block_sums[block_index];
    }

    const double diff = std::fabs(device_result - host_result);
    const bool reduce_ok = diff <= host_result * 1e-5;
    std::printf("device_result: %f, host_result: %f\n", device_result, host_result);
    std::printf("reduce: %s\n", reduce_ok ? "PASS" : "FAIL");

    // 计时：预热后重复启动，按读写字节数估算有效带宽
    constexpr int warmup_iterations = 10;
    constexpr int test_iterations = 100;
    // 每次计时前用 256MB buffer 刷掉 L2，避免输入驻留缓存
    constexpr size_t flush_byte_count = 256ULL << 20;
    void* flush_buffer = nullptr;
    cudaMalloc(&flush_buffer, flush_byte_count);
    for (int iter = 0; iter < warmup_iterations; ++iter) {
        cudaMemset(flush_buffer, 0, flush_byte_count);
        reduce_sum<<<block_count, block_size>>>(device_input, device_output, count);
    }

    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);
    double total_milliseconds = 0.0;
    for (int iter = 0; iter < test_iterations; ++iter) {
        cudaMemset(flush_buffer, 0, flush_byte_count);
        cudaEventRecord(start_event);
        reduce_sum<<<block_count, block_size>>>(device_input, device_output, count);
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);
        float elapsed_milliseconds = 0.0f;
        cudaEventElapsedTime(&elapsed_milliseconds, start_event, stop_event);
        total_milliseconds += elapsed_milliseconds;
    }

    const double average_milliseconds = total_milliseconds / test_iterations;
    const double moved_bytes = static_cast<double>(input_byte_count) + output_byte_count;
    const double bandwidth_gbps = moved_bytes / (average_milliseconds * 1e-3) / 1e9;
    std::printf("elapsed: %.4f ms, bandwidth: %.1f GB/s\n", average_milliseconds, bandwidth_gbps);

    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(flush_buffer);
    cudaFree(device_input);
    cudaFree(device_output);
    return reduce_ok ? 0 : 1;
}

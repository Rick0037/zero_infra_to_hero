#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

constexpr int TILE_SIZE = 32;

// input: [rows, cols]，output: [cols, rows]
__global__ void native_transpose(const float* input, float* output, int rows, int cols) {
    int gid = threadIdx.x + blockDim.x * blockIdx.x;

    for (int i = gid; i < rows * cols; i += gridDim.x * blockDim.x) {
        int current_row = i / cols;
        int current_col = i % cols;
        output[current_col * rows + current_row] = input[i];
    }

    return;
}

// input: [rows, cols]，output: [cols, rows]
__global__ void transpose_tiled(const float* input, float* output, int rows, int cols) {
    //* 加 padding
    __shared__ float smem[TILE_SIZE][TILE_SIZE + 1];

    int current_col = blockIdx.x * TILE_SIZE + threadIdx.x;
    int current_row = blockIdx.y * TILE_SIZE + threadIdx.y;

    if (current_row < rows && current_col < cols) {
        smem[threadIdx.x][threadIdx.y] = input[current_row * cols + current_col];
    }
    __syncthreads();

    current_row = blockIdx.x * TILE_SIZE + threadIdx.x;
    current_col = blockIdx.y * TILE_SIZE + threadIdx.y;

    if (current_row < cols && current_col < rows) {
        output[current_col * rows + current_row] = smem[threadIdx.x][threadIdx.y];
    }
    return;
}

int main() {
    constexpr int rows = 100;
    constexpr int cols = 73;

    std::vector<float> host_input(rows * cols);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            host_input[row * cols + col] = static_cast<float>(row * cols + col);
        }
    }
    std::vector<float> host_output(cols * rows, -1.0f);

    const size_t input_byte_count = rows * cols * sizeof(float);
    const size_t output_byte_count = cols * rows * sizeof(float);
    float* device_input = nullptr;
    float* device_output = nullptr;
    cudaMalloc(&device_input, input_byte_count);
    cudaMalloc(&device_output, output_byte_count);
    cudaMemcpy(device_input, host_input.data(), input_byte_count, cudaMemcpyHostToDevice);

    const dim3 block(TILE_SIZE, TILE_SIZE);
    const dim3 grid((cols + TILE_SIZE - 1) / TILE_SIZE, (rows + TILE_SIZE - 1) / TILE_SIZE);
    // native_transpose<<<grid, block>>>(device_input, device_output, rows, cols);
    transpose_tiled<<<grid, block>>>(device_input, device_output, rows, cols);

    cudaError_t error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    cudaMemcpy(host_output.data(), device_output, output_byte_count, cudaMemcpyDeviceToHost);

    bool transpose_ok = true;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (host_output[col * rows + row] != host_input[row * cols + col]) {
                transpose_ok = false;
            }
        }
    }
    std::printf("transpose: %s\n", transpose_ok ? "PASS" : "FAIL");

    cudaFree(device_input);
    cudaFree(device_output);
    return transpose_ok ? 0 : 1;
}

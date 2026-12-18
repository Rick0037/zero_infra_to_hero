#include <cstdio>

// template <int SHARED_SIZE>

// __device__ int warp_level_sum_reduce(int val) {
//     // Warp 内规约求和
//     for (int offset = 16; offset > 0; offset >>= 1) {
//         val += __shfl_down_sync(0xffffffff, val, offset);
//         //* 向低的位置进行求和 __shfl_down_sync
//     }
//     return val;
// }

__global__ void cuda() {
    // printf("Hello CUDA! thread %d, block %d\n", threadIdx.x, blockIdx.x);
    extern __shared__ float shared_data[];
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int MAX_SIZE = 100000;
    // loop-style
    for (int i = gid; i < MAX_SIZE; i += gridDim.x * blockDim.x) {
        printf("gid is %d \n", i);
    }
    return;
}

__global__ void shared_test() {
    __shared__ float smem[256];
    int gid = threadIdx.x + blockIdx.x * blockDim.x;
    if (gid < 256) {
        smem[gid] = gid;
    }
    __syncthreads();

    return;
}

// template <int SIZE>
// __global__ void cuda_test_1() {
//     printf("threadidis %d, size is %d\n", threadIdx.x, SIZE);
//     return;
// }
int main() {
    dim3 grid(3, 1);
    dim3 block(3, 1);
    constexpr int SHARED_SIZE = 50;
    cuda<<<grid, block, SHARED_SIZE * sizeof(float)>>>();
    // kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args...);
    // cuda_test_1<SHARED_SIZE><<<grid, block>>>();
    cudaDeviceSynchronize();
    shared_test<<<grid, block>>>();
    cudaDeviceSynchronize();
    /*
    // 分配设备内存
    float* device_data;
    float* h_data;
    size_t size = 50 * sizeof(float);
    h_data = (float*)malloc(50 * sizeof(float));
    cudaMalloc(&device_data, size);
    float* h_result = (float*)malloc(50 * sizeof(float));
    // Host → Device 传输
    cudaMemcpy(device_data, h_data, size, cudaMemcpyHostToDevice);

    // Device → Host 传输
    cudaMemcpy(h_result, device_data, size, cudaMemcpyDeviceToHost);

    // 释放设备内存
    cudaFree(device_data);
    free(h_data);
    free(h_result);
    */
    return 0;
}

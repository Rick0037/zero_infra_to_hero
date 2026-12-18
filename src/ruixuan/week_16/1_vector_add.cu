#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void vector_add(const float* a, const float* b, float* c, const int N_SIZE) {
    int gid = threadIdx.x + blockIdx.x * blockDim.x;

    if (gid < N_SIZE) {
        c[gid] = a[gid] + b[gid];
    }
    return;
}

int main() {
    float *a_array{nullptr}, *b_array{nullptr}, *c_array{nullptr};

    constexpr int SIZE = 500;
    int byte_size = SIZE * sizeof(float);
    a_array = (float*)malloc(byte_size);
    b_array = (float*)malloc(byte_size);
    c_array = (float*)malloc(byte_size);

    for (int i = 0; i < SIZE; i++) {
        a_array[i] = float(i);
        b_array[i] = float(i);
        c_array[i] = 0.0;
    }

    float *d_a_array, *d_b_array, *d_c_array{};

    cudaMalloc((void**)&d_a_array, byte_size);
    cudaMalloc((void**)&d_b_array, byte_size);
    cudaMalloc((void**)&d_c_array, byte_size);

    // cudaMemcpy(d_a_array, a_array, byte_size, cudaMemcpyHostToDevice);
    // cudaMemcpy(d_b_array, b_array, byte_size, cudaMemcpyHostToDevice);
    // vector_add<<<1, SIZE>>>(d_a_array, d_b_array, d_c_array, SIZE);

    //*--------------------------
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    // 计时开始
    cudaEventRecord(start);
    // 要计时的操作
    cudaMemcpy(d_a_array, a_array, byte_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b_array, b_array, byte_size, cudaMemcpyHostToDevice);
    vector_add<<<1, SIZE>>>(d_a_array, d_b_array, d_c_array, SIZE);
    cudaMemcpy(c_array, d_c_array, byte_size, cudaMemcpyDeviceToHost);

    // 计时结束
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    // 计算耗时
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("GPU Kernel time: %.4f ms\n", milliseconds);
    // 清理
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    //*--------------------------
    //! kernel GPU Kernel time: 0.0942 ms
    //! e2e GPU Kernel time: 0.1387 ms

    // cudaMemcpy(c_array, d_c_array, byte_size, cudaMemcpyDeviceToHost);

    cudaFree(d_a_array);
    cudaFree(d_b_array);
    cudaFree(d_c_array);

    // for (int i = 0; i < SIZE; i++) {
    //     printf("i is %d, c[i] is %f \n", i, c_array[i]);
    // }

    free(a_array);
    free(b_array);
    free(c_array);

    return 0;
}
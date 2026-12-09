#include <argparser.hpp>
#include <utils.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <string>
#include <cassert>

template<int TILE>
__global__ void tiled_matmul(const float* a, const float* b, float* c, const int m, const int n, const int k){
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int tr = threadIdx.y;
    int tc = threadIdx.x;
    
    float res = 0.0f;
    for(int t = 0; t < k; t += TILE){
        tile_a[tr][tc] = t + tc < k && row < m ? a[row * k + t + tc] : 0.0f;
        tile_b[tr][tc] = t + tr < k && col < n ? b[(t + tr) * n + col] : 0.0f;
        __syncthreads();
        for(int s = 0; s < TILE; ++s){
            res += tile_a[tr][s] * tile_b[s][tc];
        }
        __syncthreads();
    }
    if (row < m && col < n){
        c[row * n + col] = res;
    }
}

int main(int argc, char* argv[]) {
    int repeats = 10;
    bool cpu_test = false;
    argparse::ArgumentParser parser("CUDA matrix multiplication benchmark. Enter the tile size on stdin.");
    parser.add_argument({"-r", "--repeats", "repeats"}, repeats, "Number of benchmark runs.", 1);
    parser.add_flag({"-c", "--cpu", "mode"}, cpu_test, "Verify the GPU result against the CPU reference.", "cpu", "gpu");
    if (const auto status = parser.parse_args(argc, argv)) {
        return *status;
    }

    printDeviceProps();
    constexpr size_t size_m = 2048;
    constexpr size_t size_k = 1024;
    constexpr size_t size_n = 1024;
    constexpr size_t bytes_a = size_m * size_k * sizeof(float);
    constexpr size_t bytes_b = size_n * size_k * sizeof(float);
    constexpr size_t bytes_c = size_m * size_n * sizeof(float);
    std::printf("Matmul test %zux%zu @ %zux%zu\n", size_m, size_k, size_k, size_n);
    int tile_size = 32;
    std::printf("Tile size: \n");
    std::cin >> tile_size;

    std::vector<float> a, b, res(size_m*size_n);
    float *device_a, *device_b, *device_c;
    for(int i = 0; i < size_m; ++i){
        for(int j = 0; j < size_k; ++j){
            a.push_back(static_cast<float>(j) / 0.5f);
        }
    }
    for(int i = 0; i < size_k; ++i){
        for(int j = 0; j < size_n; ++j){
            b.push_back(static_cast<float>(j) / 2.5f);
        }
    }
    CUDA_CHECK(cudaMalloc(&device_a, bytes_a));
    CUDA_CHECK(cudaMalloc(&device_b, bytes_b));
    CUDA_CHECK(cudaMalloc(&device_c, bytes_c));

    CUDA_CHECK(cudaMemcpy(device_a, a.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, b.data(), bytes_b, cudaMemcpyHostToDevice));



    const auto launch_kernel = [&]() {
        switch (tile_size){
            case 8: {
                dim3 block(8, 8);
                dim3 grid(cdiv(size_n, 8), cdiv(size_m, 8)); // CUDA index is in reverse order
                tiled_matmul<8><<<grid, block, 0>>>(device_a, device_b, device_c, size_m, size_n, size_k); // params in C++ index order
                break;
            }
            case 16: {
                dim3 block(16, 16);
                dim3 grid(cdiv(size_n, 16), cdiv(size_m, 16));
                tiled_matmul<16><<<grid, block, 0>>>(device_a, device_b, device_c, size_m, size_n, size_k);
                break;
            }
            case 32: {
                dim3 block(32, 32);
                dim3 grid(cdiv(size_n, 32), cdiv(size_m, 32));
                tiled_matmul<32><<<grid, block, 0>>>(device_a, device_b, device_c, size_m, size_n, size_k);
                break;
            }
            default: {
                std::fprintf(stderr, "tile_size=%d is not implemented", tile_size);
                std::exit(EXIT_FAILURE);
                break;
            }
        }
        CUDA_CHECK(cudaGetLastError());
    };

    const auto [gpu_total_ms, gpu_avg_ms] = kernelTimer(launch_kernel, repeats);

    CUDA_CHECK(cudaMemcpy(res.data(), device_c, bytes_c, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));

    if (cpu_test) {
        const auto cpu_result = reference_matmul(a, b, size_m, size_n, size_k, gpu_avg_ms);
        const bool matches = verify_matmul(res, cpu_result, size_m, size_n);
        return matches ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

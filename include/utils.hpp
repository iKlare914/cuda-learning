#pragma once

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
#include <tuple>
#include <functional>
#include <ctime>
#include <span>

// Report the exact CUDA call and source line if an experiment fails.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t error = (call);                                        \
        if (error != cudaSuccess) {                                             \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call,   \
                         cudaGetErrorString(error));                            \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (false)

// constexpr function can be evaluated at compile time, but can also be used at runtime.
inline constexpr int cdiv(int a, int b){
    return (a + b - 1) / b;
}

#ifdef __CUDACC__
// Device counterpart of cdiv; a >= 0, b > 0, and a + b - 1 must fit in int.
__device__ __forceinline__ constexpr int cdiv_device(int a, int b){
    return (a + b - 1) / b;
}
#endif

void printDeviceProps();

std::tuple<float, float> kernelTimer(std::function<void()> kernel, int repeats, std::function<void()> = {});

enum class MatrixLayout { RowMajor, ColumnMajor };

// Compute a packed FP32 reference for C(M, N) = A(M, K) * B(K, N).
std::vector<float> reference_matmul(std::span<const float> a, std::span<const float> b,
                                    int m, int n, int k, float gpu_avg_ms = 0.0f,
                                    MatrixLayout a_layout = MatrixLayout::RowMajor,
                                    MatrixLayout b_layout = MatrixLayout::RowMajor,
                                    MatrixLayout c_layout = MatrixLayout::RowMajor);

// Compare two packed M-by-N host matrices with the same layout.
// Each element allows an absolute error of atol + rtol * abs(cpu_result[i]).
bool verify_matmul(std::span<const float> gpu_result, std::span<const float> cpu_result,
                   int m, int n, MatrixLayout layout = MatrixLayout::RowMajor,
                   double atol = 1e-8, double rtol = 0.0);


#include "utils.hpp"

#include <cstddef>

void printDeviceProps(){
    cudaDeviceProp deviceProp;
    CUDA_CHECK(cudaGetDeviceProperties(&deviceProp, 0));
    std::printf("GPU: %s (compute capability %d.%d)\n", deviceProp.name,
                deviceProp.major, deviceProp.minor);
    std::printf("device max thread per block: %d\n", deviceProp.maxThreadsPerBlock);
    std::printf("device max thread per SM: %d\n", deviceProp.maxThreadsPerMultiProcessor);
    std::printf("device SM shared memory per block (Bytes): %zu\n", deviceProp.sharedMemPerBlock);
    std::printf("device SM shared memory per block opt-in (Bytes): %zu\n", deviceProp.sharedMemPerBlockOptin);
    std::printf("device SM count: %d\n", deviceProp.multiProcessorCount);
    std::printf("Registers per SM: %d\n", deviceProp.regsPerMultiprocessor);
    std::printf("Registers per block limit: %d\n", deviceProp.regsPerBlock);
    std::printf("Threads per warp: %d\n", deviceProp.warpSize);
    assert(deviceProp.warpSize == 32);
}

std::tuple<float, float> kernelTimer(std::function<void()> kernel, int repeats, std::function<void()> init) {
    float gpu_ms = 0.0f;
    const int warm_up = repeats == 1 ? 0 : 2;
    for (int i = 0; i < warm_up; ++i) {
        if (init) init();
        kernel();
    }

    for(int i = 0; i < repeats; ++i){
        if (init) init();
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));

        kernel();

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float cur_gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&cur_gpu_ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        gpu_ms += cur_gpu_ms;
    }

    float gpu_avg_ms = gpu_ms / repeats;
    std::printf("GPU kernel: %.5f ms (average of %d runs, excludes transfers)\n",
                gpu_avg_ms, repeats);
    return std::make_tuple(gpu_ms, gpu_avg_ms);
}

bool verify_matmul(std::span<const float> gpu_result, std::span<const float> cpu_result,
                   int m, int n, MatrixLayout layout, double atol, double rtol) {
    if (m < 0 || n < 0) {
        throw std::invalid_argument("Matrix dimensions must be nonnegative");
    }
    const auto rows = static_cast<std::size_t>(m);
    const auto cols = static_cast<std::size_t>(n);
    if (gpu_result.size() != rows * cols || cpu_result.size() != rows * cols) {
        throw std::invalid_argument("Matrix dimensions do not match result sizes");
    }
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0.0 || rtol < 0.0) {
        throw std::invalid_argument("Matrix comparison tolerances must be finite and nonnegative");
    }

    const bool row_major = layout == MatrixLayout::RowMajor;
    for (std::size_t i = 0; i < cpu_result.size(); ++i) {
        const double gpu_value = gpu_result[i];
        const double cpu_value = cpu_result[i];
        const double diff = std::fabs(gpu_value - cpu_value);
        const double allowed_error = atol + rtol * std::fabs(cpu_value);
        if (!std::isfinite(gpu_value) || !std::isfinite(cpu_value) || diff > allowed_error) {
            const std::size_t row = row_major ? i / cols : i % rows;
            const std::size_t col = row_major ? i % cols : i / rows;
            std::fprintf(stderr,
                         "FAIL at [%zu, %zu]: GPU=%.9g, CPU=%.9g, "
                         "abs_error=%.17g, allowed_error=%.17g\n",
                         row, col, gpu_value, cpu_value, diff, allowed_error);
            return false;
        }
    }
    std::printf("PASS: all %zu elements match CPU results (atol=%.9g, rtol=%.9g)\n",
                cpu_result.size(), atol, rtol);
    return true;
}

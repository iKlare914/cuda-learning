#include "utils.hpp"

#include <cstddef>

#include <cutlass/layout/matrix.h>
#include "cutlass/cutlass/util/reference/host/gemm.h"

namespace {

// Preserve fused FP32 accumulation independent of host compiler settings.
struct FusedFloat {
    float value;

    FusedFloat() = default;
    FusedFloat(float value) : value(value) {}
    explicit operator float() const { return value; }
};

} // namespace

template <>
struct cutlass::multiply_add<FusedFloat> {
    FusedFloat operator()(FusedFloat a, FusedFloat b, FusedFloat c) const {
        return std::fma(a.value, b.value, c.value);
    }
};

std::vector<float> reference_matmul(std::span<const float> a, std::span<const float> b,
                                    int m, int n, int k, float gpu_avg_ms,
                                    MatrixLayout a_layout, MatrixLayout b_layout,
                                    MatrixLayout c_layout) {
    if (m < 0 || n < 0 || k < 0) {
        throw std::invalid_argument("Matrix dimensions must be nonnegative");
    }
    const auto rows = static_cast<std::size_t>(m);
    const auto cols = static_cast<std::size_t>(n);
    const auto inner = static_cast<std::size_t>(k);
    if (a.size() != rows * inner || b.size() != inner * cols) {
        throw std::invalid_argument("Matrix dimensions do not match input sizes");
    }

    using Layout = cutlass::layout::AffineRankN<2>;
    using Gemm = cutlass::reference::host::Gemm<
        const float, Layout, const float, Layout, float, Layout, float, FusedFloat>;
    const auto packed_layout = [](MatrixLayout layout, int rows, int cols) {
        return layout == MatrixLayout::RowMajor ? Layout(cols, 1) : Layout(1, rows);
    };

    const auto cpu_start = std::chrono::steady_clock::now();
    std::vector<float> result(rows * cols, 0.0f);
    Gemm{}({m, n, k}, 1.0f,
           {a.data(), packed_layout(a_layout, m, k)},
           {b.data(), packed_layout(b_layout, k, n)},
           0.0f, {result.data(), packed_layout(c_layout, m, n)});
    const auto cpu_stop = std::chrono::steady_clock::now();
    const double cpu_ms =
        std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count();
    std::printf("CPU matmul: %.3f ms (includes result allocation)\n", cpu_ms);
    if (gpu_avg_ms > 0.0f) {
        std::printf("CPU time / GPU kernel time: %.2fx\n", cpu_ms / gpu_avg_ms);
    }
    return result;
}

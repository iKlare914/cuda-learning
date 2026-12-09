#include <argparser.hpp>
#include <utils.hpp>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <cassert>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

#include <cute/tensor.hpp>

// #include <cutlass/util/print_error.hpp>
// #include <cutlass/util/GPU_Clock.hpp>
// #include <cutlass/util/helper_cuda.hpp>

template <class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class AThreadLayout,
          class TB, class BStride, class BSmemLayout, class BThreadLayout,
          class TC, class CStride, class CSmemLayout, class CThreadLayout,
          class Alpha, class Beta>
__global__ static __launch_bounds__(decltype(size(CThreadLayout{}))::value)
void gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
                 const TA* tA, AStride dA, ASmemLayout sA_layout, AThreadLayout tA_layout,
                 const TB* tB, BStride dB, BSmemLayout sB_layout, BThreadLayout tB_layout, 
                 TC* tC, CStride dC, CSmemLayout sC_layout, CThreadLayout tC_layout,
                 Alpha alpha, Beta beta)
{
    using namespace cute;

    CUTE_STATIC_ASSERT_V(rank(shape_MNK) == _3{}); // (M, N, K)
    CUTE_STATIC_ASSERT_V(rank(cta_tiler) == _3{}); // (BLK_M, BLK_N, BLK_K)

    CUTE_STATIC_ASSERT_V(is_static<AThreadLayout>{});
    CUTE_STATIC_ASSERT_V(is_static<BThreadLayout>{});
    CUTE_STATIC_ASSERT_V(is_static<CThreadLayout>{});

    CUTE_STATIC_ASSERT_V(size(tA_layout) == size(tC_layout)); // Numthreads
    CUTE_STATIC_ASSERT_V(size(tB_layout) == size(tC_layout)); // NumThreads

    CUTE_STATIC_ASSERT_V((size<0>(cta_tiler) % size<0>(AThreadLayout{})) == _0{}); // BLK_M / TM
    CUTE_STATIC_ASSERT_V((size<2>(cta_tiler) % size<1>(AThreadLayout{})) == _0{}); // BLK_K / TK
    CUTE_STATIC_ASSERT_V((size<1>(cta_tiler) % size<0>(BThreadLayout{})) == _0{}); // BLK_N / TN
    CUTE_STATIC_ASSERT_V((size<2>(cta_tiler) % size<1>(BThreadLayout{})) == _0{}); // BLK_K / TK
    CUTE_STATIC_ASSERT_V((size<0>(cta_tiler) % size<0>(CThreadLayout{})) == _0{}); // BLK_M / TM
    CUTE_STATIC_ASSERT_V((size<1>(cta_tiler) % size<1>(CThreadLayout{})) == _0{}); // BLK_N / TN
    
    CUTE_STATIC_ASSERT_V(is_static<ASmemLayout>{});
    CUTE_STATIC_ASSERT_V(is_static<BSmemLayout>{});
    CUTE_STATIC_ASSERT_V(is_static<CSmemLayout>{});

    CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<0>(CSmemLayout{}) == size<0>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(CSmemLayout{}) == size<1>(cta_tiler));

    // make sure stride is compatible to shape of matrices
    CUTE_STATIC_ASSERT_V(congruent(select<0, 2>(shape_MNK), dA));
    CUTE_STATIC_ASSERT_V(congruent(select<1, 2>(shape_MNK), dB));
    CUTE_STATIC_ASSERT_V(congruent(select<0, 1>(shape_MNK), dC));
    

    // make tensors

    Tensor mA = make_tensor(make_gmem_ptr(tA), select<0, 2>(shape_MNK), dA);
    Tensor mB = make_tensor(make_gmem_ptr(tB), select<1, 2>(shape_MNK), dB);
    Tensor mC = make_tensor(make_gmem_ptr(tC), select<0, 1>(shape_MNK), dC);

    // get tile for each block
    auto coord = make_coord(blockIdx.x, blockIdx.y, _); // (blockIdx.x, blockIdx.y) -> (m, n) 
    Tensor gA = local_tile(mA, cta_tiler, coord, Step<_1, X, _1>{}); // (BLK_M, BLK_K, k) , k = K / BLK_K
    Tensor gB = local_tile(mB, cta_tiler, coord, Step< X, _1, _1>{}); // (BLK_N, BLK_K, k)
    Tensor gC = local_tile(mC, cta_tiler, coord, Step<_1, _1, X>{}); // (BLK_M, BLK_N)

    __shared__ TA smemA[cosize_v<ASmemLayout>];
    __shared__ TB smemB[cosize_v<BSmemLayout>];

    Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout); // (BLK_M, BLK_K)
    Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout); // (BLK_N, BLK_K)

    Tensor tAsA = local_partition(sA, tA_layout, threadIdx.x); // (TM, TK) TM/TK here is number of element that a thread is responsible to, different from before
    Tensor tAgA = local_partition(gA, tA_layout, threadIdx.x); // (TM, TK, k)
    Tensor tBsB = local_partition(sB, tB_layout, threadIdx.x); // (TN, TK)
    Tensor tBgB = local_partition(gB, tB_layout, threadIdx.x); // (TN, TK, k)

    CUTE_STATIC_ASSERT_V(size<0>(tAgA) == size<0>(tAsA));
    CUTE_STATIC_ASSERT_V(size<1>(tAgA) == size<1>(tAsA));
    CUTE_STATIC_ASSERT_V(size<0>(tBgB) == size<0>(tBsB));
    CUTE_STATIC_ASSERT_V(size<1>(tBgB) == size<1>(tBsB));

    Tensor tCgC = local_partition(gC, tC_layout, threadIdx.x); // (TM, TN)

    Tensor tCsA = local_partition(sA, tC_layout, threadIdx.x, Step<_1, X>{}); // (TM, BLK_K) 
    Tensor tCsB = local_partition(sB, tC_layout, threadIdx.x, Step< X,_1>{}); // (TN, BLK_K) 
    Tensor tCrC = make_tensor_like(tCgC); // (TM, TN)
    
    CUTE_STATIC_ASSERT_V(size<0>(tCrC) == size<0>(tCgC));
    CUTE_STATIC_ASSERT_V(size<0>(tCrC) == size<0>(tCsA));
    CUTE_STATIC_ASSERT_V(size<1>(tCrC) == size<1>(tCgC));
    CUTE_STATIC_ASSERT_V(size<1>(tCrC) == size<0>(tCsB));
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCsB));

    for (int i = 0; i < size<2>(gA); ++i) {
        copy(AutoCopyAsync{}, tAgA(_, _, i), tAsA); // gA (TM, TK, kth-tile) -> sA (TM, TK)
        copy(AutoCopyAsync{}, tBgB(_, _, i), tBsB); // gB (TN, TK, kth-tile) -> sB (TN, TK)

        cp_async_fence();
        cp_async_wait<0>(); // 等到剩余0组commit group
        __syncthreads();
        gemm(tCsA, tCsB, tCrC);
        __syncthreads();
    }

    // Epilouge
    axpby(alpha, tCrC, beta, tCgC); // bug C is const
}


template <class TA, class TB, class TC,
          class Alpha, class Beta>
void gemm_nt(int m, int n, int k,
             const TA* A, const TB* B, TC* C,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    using namespace cute;
    auto M = int(m);
    auto N = int(n);
    auto K = int(k);

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(_1{}, m); // m-major
    auto dB = make_stride(_1{}, n); // n-major
    auto dC = make_stride(_1{}, m); // m-major

    auto dM = _128{};
    auto dN = _128{};
    auto dK = _8{};
    auto cta_tiler = make_tile(dM, dN, dK); // (BLK_M, BLK_N, BLK_K)
    // Smem layout
    auto sA_layout = make_layout(make_shape(dM, dK), LayoutRight{}); // k-major
    auto sB_layout = make_layout(make_shape(dN, dK), LayoutRight{}); // k-major
    auto sC_layout = make_layout(make_shape(dM, dN)); // m-major

    // thread layout
    auto tA_layout = make_layout(make_shape(_32{}, _8{}), LayoutRight{}); // k-major
    auto tB_layout = make_layout(make_shape(_32{}, _8{}), LayoutRight{}); // k-major
    auto tC_layout = make_layout(make_shape(_16{}, _16{})); // m-major

    dim3 dimGrid(cdiv(M, dM), cdiv(N, dN));
    dim3 dimBlock(size(tC_layout));
    gemm_device<<<dimGrid, dimBlock, 0, stream>>>(problem_shape, cta_tiler,
                                                  A, dA, sA_layout, tA_layout,
                                                  B, dB, sB_layout, tB_layout,
                                                  C, dC, sC_layout, tC_layout,
                                                  alpha, beta); // template is auto induced
} 

template <class TA, class TB, class TC,
          class Alpha, class Beta>
void gemm_tn(int m, int n, int k,
             const TA* A, const TB* B, TC* C,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    using namespace cute;
    auto M = int(m);
    auto N = int(n);
    auto K = int(k);

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(k, _1{}); // k-major
    auto dB = make_stride(k, _1{}); // k-major
    auto dC = make_stride(_1{}, m); // m-major

    auto dM = _128{};
    auto dN = _128{};
    auto dK = _8{};
    auto cta_tiler = make_tile(dM, dN, dK); // (BLK_M, BLK_N, BLK_K)
    // Smem layout
    auto sA_layout = make_layout(make_shape(dM, dK), LayoutRight{}); // k-major
    auto sB_layout = make_layout(make_shape(dN, dK), LayoutRight{}); // k-major
    auto sC_layout = make_layout(make_shape(dM, dN)); // m-major

    // thread layout
    auto tA_layout = make_layout(make_shape(_32{}, _8{}), LayoutRight{}); // k-major
    auto tB_layout = make_layout(make_shape(_32{}, _8{}), LayoutRight{}); // k-major
    auto tC_layout = make_layout(make_shape(_16{}, _16{})); // m-major

    dim3 dimGrid(cdiv(M, dM), cdiv(N, dN));
    dim3 dimBlock(size(tC_layout));
    gemm_device<<<dimGrid, dimBlock, 0, stream>>>(problem_shape, cta_tiler,
                                                  A, dA, sA_layout, tA_layout,
                                                  B, dB, sB_layout, tB_layout,
                                                  C, dC, sC_layout, tC_layout,
                                                  alpha, beta);
} 

template<class T>
void dataGen(thrust::host_vector<T> &vec, int n) {
    for(int i = 0; i < n; ++i) {
        vec[i] = (T)((float)((rand() % 10000) + 1) / 10000.0f);
    }

}

template <class TA, class TB, class TC,
          class Alpha, class Beta>
void gemm_host(int m, int n, int k,
             const TA* A, const TB* B, TC* C,
             Alpha alpha, Beta beta, bool use_tn,
             cudaStream_t stream = 0)
{
    if (use_tn) {
        gemm_tn(m, n, k,
                A, B, C,
                alpha, beta, stream);
    } else {
        gemm_nt(m, n, k,
                A, B, C,
                alpha, beta, stream);
    }
}

int main(int argc, char* argv[]) {
    int repeats = 1;
    std::string layout = "nt";
    bool cpu_test = false;
    argparse::ArgumentParser parser("CuTe matrix multiplication benchmark. Enter M, N, and K on stdin.");
    parser.add_argument({"-r", "--repeats", "repeats"}, repeats, "Number of benchmark runs.", 1);
    parser.add_argument({"-l", "--layout", "layout"}, layout, "Input matrix layout.", {"nt", "tn"});
    parser.add_flag({"-c", "--cpu", "mode"}, cpu_test, "Verify the GPU result against the CPU reference.", "cpu", "gpu");
    if (const auto status = parser.parse_args(argc, argv)) {
        return *status;
    }

    const bool use_tn = layout == "tn";
    printDeviceProps();
    int m, n, k;
    std::cout << "M, N, K = \n";
    std::cin >> m >> n >> k;

    using TA = float;
    using TB = float;
    using TC = float;
    using Alpha = float;
    using Beta = float;

    Alpha alpha = 1.0f;
    Beta beta = 0.0f;

    thrust::host_vector<TA> h_A(m*k);
    thrust::host_vector<TB> h_B(n*k);
    thrust::host_vector<TC> h_C(m*n);

    dataGen<TA>(h_A, m*k);
    dataGen<TB>(h_B, n*k);
    dataGen<TC>(h_C, m*n);

    thrust::device_vector<TA> d_A = h_A;
    thrust::device_vector<TB> d_B = h_B;
    thrust::device_vector<TC> d_C = h_C;

    auto launch_kernel = [&](){
        gemm_host(m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta, use_tn, 0);
    };

    const auto [gpu_total_ms, gpu_avg_ms] = kernelTimer(launch_kernel, repeats);
    CUTE_CHECK_LAST();

    if (cpu_test) {
        const thrust::host_vector<TC> res = d_C;
        const auto a_layout = use_tn ? MatrixLayout::RowMajor : MatrixLayout::ColumnMajor;
        // CuTe views B as (N, K). The CPU reference uses logical B(K, N).
        const auto b_layout = use_tn ? MatrixLayout::ColumnMajor : MatrixLayout::RowMajor;
        constexpr auto c_layout = MatrixLayout::ColumnMajor;
        const auto cpu_result = reference_matmul({h_A.data(), h_A.size()},
                                                {h_B.data(), h_B.size()},
                                                m, n, k, gpu_avg_ms, a_layout, b_layout, c_layout);
        const bool matches = verify_matmul({res.data(), res.size()}, cpu_result, m, n, c_layout);
        return matches ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

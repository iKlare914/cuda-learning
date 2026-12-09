#include <argparser.hpp>
#include <utils.hpp>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <cassert>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

#include <cute/tensor.hpp>

template <class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class ATileCopy,
          class TB, class BStride, class BSmemLayout, class BTileCopy,
          class TC, class CStride, class CSmemLayout, class CTileMMA,
          class Alpha, class Beta>
__global__ __launch_bounds__(decltype(size(CTileMMA{}))::value)
void gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
                 const TA* tA, AStride dA, ASmemLayout sA_layout, ATileCopy tile_copy_A,
                 const TB* tB, BStride dB, BSmemLayout sB_layout, BTileCopy tile_copy_B,
                 TC* tC, CStride dC, CSmemLayout sC_layout, CTileMMA tile_mma_C,
                 Alpha alpha, Beta beta)
{
    using namespace cute;
    CUTE_STATIC_ASSERT_V(rank(shape_MNK) == _3{}); // (M, N, K)
    CUTE_STATIC_ASSERT_V(rank(cta_tiler) == _3{}); // (BLK_M, BLK_N, BLK_K)

    CUTE_STATIC_ASSERT_V(size(tile_mma_C) == size(tile_copy_A)); // Numthreads
    CUTE_STATIC_ASSERT_V(size(tile_mma_C) == size(tile_copy_B)); // NumThreads

    static_assert(is_static<ASmemLayout>::value);
    static_assert(is_static<BSmemLayout>::value);
    static_assert(is_static<CSmemLayout>::value);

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

    Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout);
    Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout);
    
    // provide tensor that this thread is responsible for
    ThrCopy thr_copy_a = tile_copy_A.get_slice(threadIdx.x);
    Tensor tAsA = thr_copy_a.partition_D(sA); // (CPY, CPY_M, CPY_K), CPY is mode of element to be copied in a tile
    Tensor tAgA = thr_copy_a.partition_S(gA); // (CPY, CPY_M, CPY_K, k)
    Tensor tArA = make_fragment_like(tAsA); // (CPY, CPY_M, CPY_K) in register, for software pipeline, different from make_tensor_like, it will force the first mode to be LayoutLeft{}

    ThrCopy thr_copy_b = tile_copy_B.get_slice(threadIdx.x);
    Tensor tBsB = thr_copy_b.partition_D(sB); // (CPY, CPY_N, CPY_K)
    Tensor tBgB = thr_copy_b.partition_S(gB); // (CPY, CPY_N, CPY_K, k)
    Tensor tBrB = make_fragment_like(tBsB); // (CPY, CPY_N, CPY_K)

    CUTE_STATIC_ASSERT_V(size<1>(tAgA) == size<1>(tAsA));                // CPY_M
    CUTE_STATIC_ASSERT_V(size<1>(tAgA) == size<1>(tArA));                // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tAgA) == size<2>(tAsA));                // CPY_K
    CUTE_STATIC_ASSERT_V(size<2>(tAgA) == size<2>(tArA));                // CPY_K
    CUTE_STATIC_ASSERT_V(size<1>(tBgB) == size<1>(tBsB));                // CPY_N
    CUTE_STATIC_ASSERT_V(size<1>(tBgB) == size<1>(tBrB));                // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tBgB) == size<2>(tBsB));                // CPY_K
    CUTE_STATIC_ASSERT_V(size<2>(tBgB) == size<2>(tBrB));                // CPY_K

    // start first copy, will sync later
    copy(tile_copy_A, tAgA(_, _, _, 0), tArA);
    copy(tile_copy_B, tBgB(_, _, _, 0), tBrB);

    ThrMMA thr_mma = tile_mma_C.get_slice(threadIdx.x);
    Tensor tCsA = thr_mma.partition_A(sA); // (MMA, MMA_M, MMA_K)
    Tensor tCsB = thr_mma.partition_B(sB); // (MMA, MMA_N, MMA_K)
    Tensor tCgC = thr_mma.partition_C(gC); // (MMA, MMA_M, MMA_N)
    Tensor tCrC = thr_mma.make_fragment_C(tCgC); // (MMA, MMA_M, MMA_N) accumulator for tCgC

    CUTE_STATIC_ASSERT_V(  shape(tCrC) ==   shape(tCgC));                // (MMA,MMA_M,MMA_N)
    CUTE_STATIC_ASSERT_V(size<1>(tCgC) == size<1>(tCsA));                // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(tCgC) == size<1>(tCsB));                // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCsB));                // MMA_K

    clear(tCrC); // Clear register accumulator !!!!!

    auto K_TILE_MAX = size<2>(gA); // get loop num for K
    for (int k = 0; k < K_TILE_MAX; ++k) {
        // wait for smem to be comsumed, also for pre-allocated registers (tArA, tBrB)
        __syncthreads();
        copy(tArA, tAsA); // register -> smem
        copy(tBrB, tBsB); // register -> smem
        __syncthreads();
        // now registers tArA and tBrB are free, they can be reused later
        if (k + 1 < K_TILE_MAX) {
            // software pipeline
            copy(tile_copy_A, tAgA(_, _, _, k + 1), tArA);
            copy(tile_copy_B, tBgB(_, _, _, k + 1), tBrB);
        }
        
        gemm(tile_mma_C, tCsA, tCsB, tCrC);
    }

    // Epilouge
    axpby(alpha, tCrC, beta, tCgC);
}

template <class TA, class TB, class TC,
          class Alpha, class Beta>
void gemm_nt(int m, int n, int k,
             const TA* tA, const TB* tB, TC* tC,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    using namespace cute;
    auto M = int(m);
    auto N = int(n);
    auto K = int(k); 

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(_1{}, M);
    auto dB = make_stride(_1{}, N);
    auto dC = make_stride(_1{}, M);

    auto bM = _128{};
    auto bN = _128{};
    auto bK = _8{};

    auto cta_tiler = make_tile(bM, bN, bK);

    auto sA_layout = make_layout(make_shape(bM, bK)); // LayoutLeft
    auto sB_layout = make_layout(make_shape(bN, bK));
    auto sC_layout = make_layout(make_shape(bM, bN));

    TiledCopy tile_copy_A = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TA>{},
                                            Layout<Shape<_32, _8>>{}, Layout<Shape<_4, _1>>{}); // CopyAtom + ThreadLayout + ValueLayout, LayoutLeft here
    TiledCopy tile_copy_B = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TB>{},
                                            Layout<Shape<_32, _8>>{}, Layout<Shape<_4, _1>>{}); // CopyAtom + ThreadLayout + ValueLayout, LayoutLeft here
    TiledMMA tile_mma_C = make_tiled_mma(UniversalFMA<TC, TA, TB>{}, Layout<Shape<_16, _16, _1>>{}); // 1x1x1 FMA, 16x on M, 16x on N, 1x on K
    dim3 gridDim(cdiv(M, bM), cdiv(N, bN));
    dim3 blockDim(size(tile_mma_C));
    gemm_device<<<gridDim, blockDim, 0, stream>>>(
        problem_shape, cta_tiler,
        tA, dA, sA_layout, tile_copy_A,
        tB, dB, sB_layout, tile_copy_B,
        tC, dC, sC_layout, tile_mma_C,
        alpha, beta
    );
}

template <class TA, class TB, class TC,
          class Alpha, class Beta>
void gemm_tn(int m, int n, int k,
             const TA* tA, const TB* tB, TC* tC,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    using namespace cute;
    auto M = int(m);
    auto N = int(n);
    auto K = int(k); 

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(K, _1{});
    auto dB = make_stride(K, _1{});
    auto dC = make_stride(_1{}, M);

    auto bM = _128{};
    auto bN = _128{};
    auto bK = _8{};

    auto cta_tiler = make_tile(bM, bN, bK);

    auto sA_layout = make_layout(make_shape(bM, bK), LayoutRight{}); // LayoutRight
    auto sB_layout = make_layout(make_shape(bN, bK), LayoutRight{});
    auto sC_layout = make_layout(make_shape(bM, bN));
    // FROM CUTE TUTORIAL, but cannot use vectorization to optimize rw speed
    // TiledCopy tile_copy_A = make_tiled_copy(Copy_Atom<UniversalCopy<TA>, TA>{},
    //                                         Layout<Shape<_32, _8>, Stride<_8, _1>>{},
    //                                          Layout<Shape<_1, _1>>{}); // CopyAtom + ThreadLayout + ValueLayout
    // TiledCopy tile_copy_B = make_tiled_copy(Copy_Atom<UniversalCopy<TB>, TB>{},
    //                                         Layout<Shape<_32, _8>, Stride<_8, _1>>{},
    //                                          Layout<Shape<_1, _1>>{}); // CopyAtom + ThreadLayout + ValueLayout 

    // CUSTROMIZED vectorization version, but slower???
    TiledCopy tile_copy_A = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TA>{},
                                            Layout<Shape<_128, _2>, Stride<_2, _1>>{},
                                             Layout<Shape<_1, _4>>{}); // CopyAtom + ThreadLayout + ValueLayout
    TiledCopy tile_copy_B = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TB>{},
                                            Layout<Shape<_128, _2>, Stride<_2, _1>>{},
                                             Layout<Shape<_1, _4>>{}); // CopyAtom + ThreadLayout + ValueLayout 

    TiledMMA tile_mma_C = make_tiled_mma(UniversalFMA<TC, TA, TB>{}, Layout<Shape<_16, _16, _1>>{}); // 1x1x1 FMA, 16x on M, 16x on N, 1x on K
    dim3 gridDim(cdiv(M, bM), cdiv(N, bN));
    dim3 blockDim(size(tile_mma_C));
    gemm_device<<<gridDim, blockDim, 0, stream>>>(
        problem_shape, cta_tiler,
        tA, dA, sA_layout, tile_copy_A,
        tB, dB, sB_layout, tile_copy_B,
        tC, dC, sC_layout, tile_mma_C,
        alpha, beta
    );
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

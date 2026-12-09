/*
0 bank conflicts
*/
#define DEBUG 1

#include <argparser.hpp>
#include <utils.hpp>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <cassert>
#include <type_traits>
#include <vector>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

#include <cute/tensor.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/pointer_flagged.hpp>

template<typename AElementType, typename BElementType, typename ASmemLayout, typename BSmemLayout, int stages, int alignment_A = 128, int alignment_B = 128>
struct SharedStorage {
    alignas(alignment_A) cute::ArrayEngine<AElementType, cute::cosize_v<ASmemLayout>> Asmem;
    alignas(alignment_B) cute::ArrayEngine<BElementType, cute::cosize_v<BSmemLayout>> Bsmem;
    alignas(16) cute::uint64_t Atma_load_mbar[stages];
    alignas(16) cute::uint64_t Btma_load_mbar[stages];
};

template <int stages, int A_alignment, int B_alignment,
          class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class ATMACopy,
          class TB, class BStride, class BSmemLayout, class BTMACopy,
          class TC, class CStride, class CSmemLayout, class CTileMMA,
          class Alpha, class Beta>
__global__ __launch_bounds__(decltype(size(CTileMMA{}))::value)
void gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
                 const TA* tA, AStride dA, ASmemLayout sA_layout, CUTE_GRID_CONSTANT ATMACopy const tma_copy_A,
                 const TB* tB, BStride dB, BSmemLayout sB_layout, CUTE_GRID_CONSTANT BTMACopy const tma_copy_B,
                 TC* tC, CStride dC, CSmemLayout sC_layout, CTileMMA tile_mma_C,
                 Alpha alpha, Beta beta)
{
    using namespace cute;
    static_assert(stages > 0);
    CUTE_STATIC_ASSERT_V(rank(shape_MNK) == _3{}); // (M, N, K)
    CUTE_STATIC_ASSERT_V(rank(cta_tiler) == _3{}); // (BLK_M, BLK_N, BLK_K)

    static_assert(is_static<ASmemLayout>::value);
    static_assert(is_static<BSmemLayout>::value);
    static_assert(is_static<CSmemLayout>::value);

    CUTE_STATIC_ASSERT_V(rank(ASmemLayout{}) == _3{});
    CUTE_STATIC_ASSERT_V(rank(BSmemLayout{}) == _3{});
    CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<2>(ASmemLayout{}) == Int<stages>{});
    CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<2>(BSmemLayout{}) == Int<stages>{});
    CUTE_STATIC_ASSERT_V(size<0>(CSmemLayout{}) == size<0>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(CSmemLayout{}) == size<1>(cta_tiler));

    // make sure stride is compatible to shape of matrices
    CUTE_STATIC_ASSERT_V(congruent(select<0, 2>(shape_MNK), dA));
    CUTE_STATIC_ASSERT_V(congruent(select<1, 2>(shape_MNK), dB));
    CUTE_STATIC_ASSERT_V(congruent(select<0, 1>(shape_MNK), dC));

    // make tensors
    // TMA requires special handling of strides to deal with coord codomain mapping
    // Represent the full tensors -- get these from TMA
    Tensor mA = tma_copy_A.get_tma_tensor(select<0, 2>(shape_MNK)); // (M, K)
    Tensor mB = tma_copy_B.get_tma_tensor(select<1, 2>(shape_MNK)); // (N, K)
    Tensor mC = make_tensor(make_gmem_ptr(tC), select<0, 1>(shape_MNK), dC); // (M, N)

    // get tile for each block
    auto coord = make_coord(blockIdx.x, blockIdx.y, _); // (blockIdx.x, blockIdx.y) -> (m, n) 
    Tensor gA = local_tile(mA, cta_tiler, coord, Step<_1, X, _1>{}); // (BLK_M, BLK_K, k) , k = K / BLK_K
    Tensor gB = local_tile(mB, cta_tiler, coord, Step< X, _1, _1>{}); // (BLK_N, BLK_K, k)
    Tensor gC = local_tile(mC, cta_tiler, coord, Step<_1, _1, X>{}); // (BLK_M, BLK_N)
    // prevent K loop smaller than stages
    assert(size<2>(gA) >= stages);

    auto cta_tma_a = tma_copy_A.get_slice(_0{}); // only one thread need tma slice
    auto cta_tma_b = tma_copy_B.get_slice(_0{}); // only one thread need tma slice

    // Dynamic shared memory buffer
    using SharedStorage = SharedStorage<TA, TB, ASmemLayout, BSmemLayout, stages, A_alignment, B_alignment>;
    extern __shared__ __align__(alignof(SharedStorage)) char shared_memory[];
    SharedStorage& smem = *reinterpret_cast<SharedStorage*>(shared_memory);
    Tensor sA = make_tensor(make_smem_ptr(smem.Asmem.begin()), sA_layout); // (BLK_M, BLK_K, stages)
    Tensor sB = make_tensor(make_smem_ptr(smem.Bsmem.begin()), sB_layout); // (BLK_N, BLK_K, stages)
    Tensor tAsA = cta_tma_a.partition_D(sA); // (TMA, TMA_M, TMA_K, stages)
    Tensor tBsB = cta_tma_b.partition_D(sB); // (TMA, TMA_N, TMA_K, stages)
    Tensor tAgA = cta_tma_a.partition_S(gA); // (TMA, TMA_M, TMA_K, k)
    Tensor tBgB = cta_tma_b.partition_S(gB); // (TMA, TMA_N, TMA_K, k)

    #if DEBUG
        if (thread0()) {
            print("tAgA:                    "); print(tAgA);            print("\n");
            print("TMA Box size for sA:     "); print(shape<0>(tAgA));  print("\n");
            print("TMA Box nums for sA:     "); print(size<1>(tAgA) * size<2>(tAgA)); print("\n");
            print("tBgB:                    "); print(tBgB);            print("\n");
            print("TMA Box size for sB:     "); print(shape<0>(tBgB));  print("\n");
            print("TMA Box nums for sB:     "); print(size<1>(tBgB) * size<2>(tBgB)); print("\n");
        }
    #endif
    // prefill pipeline and init barriers
    constexpr size_t kTmaTransactionBytes_a = size(ASmemLayout{}(_, _, _0{})) * sizeof(TA);
    constexpr size_t kTmaTransactionBytes_b = size(BSmemLayout{}(_, _, _0{})) * sizeof(TB);
    bool is_warp_zero = threadIdx.x / 32 == 0;
    #pragma unroll stages
    for (int s = 0; s < stages; ++s) {
        // elect one thread in a block
        if (is_warp_zero && elect_one_sync()) {
            cute::uint64_t& mbar_a = smem.Atma_load_mbar[s];
            cute::uint64_t& mbar_b = smem.Btma_load_mbar[s];
            mbar_a = 0; mbar_b = 0;

            initialize_barrier(mbar_a, 1);
            initialize_barrier(mbar_b, 1);
            set_barrier_transaction_bytes(mbar_a, kTmaTransactionBytes_a);
            set_barrier_transaction_bytes(mbar_b, kTmaTransactionBytes_b);

            // start tma copy
            copy(tma_copy_A.with(mbar_a), tAgA(_, _, _, s), tAsA(_, _, _, s));
            copy(tma_copy_B.with(mbar_b), tBgB(_, _, _, s), tBsB(_, _, _, s));
            // barriers Phase 0 -> Phase 1 when completed
        }
    }

    ThrMMA thr_mma = tile_mma_C.get_slice(threadIdx.x);
    Tensor tCgC = thr_mma.partition_C(gC); // (MMA, MMA_M, MMA_N)
    Tensor tCrC = thr_mma.make_fragment_C(tCgC); // (MMA, MMA_M, MMA_N) accumulator for tCgC
    #if DEBUG
        if (thread0()) {
            print("tCgC:    "); print(tCgC); print("\n");
            print("tCrC:    "); print(tCrC); print("\n");
        }
    #endif
    CUTE_STATIC_ASSERT_V(  shape(tCrC) ==   shape(tCgC));                // (MMA,MMA_M,MMA_N)
    // CUTE_STATIC_ASSERT_V(size<1>(tCgC) == size<1>(tCsA));                // MMA_M
    // CUTE_STATIC_ASSERT_V(size<2>(tCgC) == size<1>(tCsB));                // MMA_N
    // CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCsB));                // MMA_K

    clear(tCrC); // Clear register accumulator !!!!!
    int phase_bit = 0;
    auto K_TILE_MAX = size<2>(gA); // get loop num for K
    __syncthreads(); // wait for barrier init
    for (int k = 0, stage = 0, fetch_tile = stages; k < K_TILE_MAX; ++k, ++fetch_tile) {
        Tensor tCsA = thr_mma.partition_A(sA(_, _, stage)); // (MMA, MMA_M, MMA_K)
        Tensor tCsB = thr_mma.partition_B(sB(_, _, stage)); // (MMA, MMA_N, MMA_K)
        wait_barrier(smem.Atma_load_mbar[stage], phase_bit); // fliped phase bit will reset pending arrive, so barrier update in fetch stage branch does not need a syncthread
        wait_barrier(smem.Btma_load_mbar[stage], phase_bit);
        gemm(tile_mma_C, tCsA, tCsB, tCrC);
        __syncthreads(); // wait for tensor to be consumed by gemm
        if (fetch_tile < K_TILE_MAX && is_warp_zero && elect_one_sync()) {
            int write_stage = fetch_tile % stages;
            auto& mbar_a = smem.Atma_load_mbar[write_stage];
            auto& mbar_b = smem.Btma_load_mbar[write_stage];
            set_barrier_transaction_bytes(mbar_a, kTmaTransactionBytes_a);
            set_barrier_transaction_bytes(mbar_b, kTmaTransactionBytes_b);
            copy(tma_copy_A.with(mbar_a), tAgA(_, _, _, fetch_tile), tAsA(_, _, _, write_stage));
            copy(tma_copy_B.with(mbar_b), tBgB(_, _, _, fetch_tile), tBsB(_, _, _, write_stage));
        }
        ++stage;
        if (stage == stages) {
            stage = 0;
            phase_bit ^= 1;
        }
    }

    // Epilouge
    axpby(alpha, tCrC, beta, tCgC);
}

template <int stages, int ASmemAlignment, int BSmemAlignment, class ASwizzle, class BSwizzle,
          class bM, class bN, class bK,
          class TA, class TB, class TC, class Alpha, class Beta>
void gemm_nt(int m, int n, int k,
             const TA* tA, const TB* tB, TC* tC,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    using namespace cute;
    static_assert(is_static<bM>::value);
    static_assert(is_static<bN>::value);
    static_assert(is_static<bK>::value);

    auto M = int(m);
    auto N = int(n);
    auto K = int(k); 

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(_1{}, M);
    auto dB = make_stride(_1{}, N);
    auto dC = make_stride(_1{}, M);

    // The innermost TMA box dimension must fit in the swizzle width.
    static_assert(bM{} * sizeof(TA) <= (16u << ASwizzle::num_bits));
    static_assert(bN{} * sizeof(TB) <= (16u << BSwizzle::num_bits));
    static_assert(ASmemAlignment % 128 == 0);
    static_assert(BSmemAlignment % 128 == 0);
    // check for tma dim requirement (element num < 256 for all dims)
    static_assert(bM{} < 256);
    static_assert(bN{} < 256);
    static_assert(bK{} < 256);
    // Each stage must start at a 128-byte-aligned address.
    static_assert((bM{} * bK{} * sizeof(TA)) % 128 == 0);
    static_assert((bN{} * bK{} * sizeof(TB)) % 128 == 0);

    auto cta_tiler = make_tile(bM{}, bN{}, bK{});
    
    // smem_ptr_flag_bits<sizeof_bits_v<TA>> treat offset at byte level, otherwise it will be element level. However tma swizzle use byte level and accept M in [4, 5, 6]
    auto sA_layout = composition(ASwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TA>>{},
                                 make_layout(make_shape(bM{}, bK{}, Int<stages>{}),
                                             make_stride(_1{}, bM{}, bM{} * bK{})));
    auto sB_layout = composition(BSwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TB>>{},
                                 make_layout(make_shape(bN{}, bK{}, Int<stages>{}),
                                             make_stride(_1{}, bN{}, bN{} * bK{})));
    auto sC_layout = make_layout(make_shape(bM{}, bN{}));

    auto mA = make_tensor(make_gmem_ptr(tA), make_layout(make_shape(M, K), dA));
    auto mB = make_tensor(make_gmem_ptr(tB), make_layout(make_shape(N, K), dB));
    auto tma_copy_A = make_tma_copy(SM90_TMA_LOAD{}, mA, sA_layout(_, _, _0{}));
    auto tma_copy_B = make_tma_copy(SM90_TMA_LOAD{}, mB, sB_layout(_, _, _0{}));
    // Keep the warp arrangement within the CTA tile for smaller NT swizzles.
    using MmaWarpsM = decltype(cute::min(_2{}, bM{} / _16{}));
    using MmaWarpsN = decltype(cute::min(_4{}, bN{} / _8{}));
    TiledMMA tile_mma_C = make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{},
                                        Layout<Shape<MmaWarpsM, MmaWarpsN, _1>>{});
    dim3 gridDim(cdiv(M, bM{}), cdiv(N, bN{}));
    dim3 blockDim(size(tile_mma_C));
    using Storage = SharedStorage<TA, TB, decltype(sA_layout), decltype(sB_layout),
                                  stages, ASmemAlignment, BSmemAlignment>;
    constexpr size_t smem_size = sizeof(Storage);
    gemm_device<stages, ASmemAlignment, BSmemAlignment><<<gridDim, blockDim, smem_size, stream>>>(
        problem_shape, cta_tiler,
        tA, dA, sA_layout, tma_copy_A,
        tB, dB, sB_layout, tma_copy_B,
        tC, dC, sC_layout, tile_mma_C,
        alpha, beta
    );
}

template <int stages, int ASmemAlignment, int BSmemAlignment, class ASwizzle, class BSwizzle,
          class bM, class bN, class bK,
          class TA, class TB, class TC, class Alpha, class Beta>
void gemm_tn(int m, int n, int k,
             const TA* tA, const TB* tB, TC* tC,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    using namespace cute;
    static_assert(is_static<bM>::value);
    static_assert(is_static<bN>::value);
    static_assert(is_static<bK>::value);

    auto M = int(m);
    auto N = int(n);
    auto K = int(k); 

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(K, _1{});
    auto dB = make_stride(K, _1{});
    auto dC = make_stride(_1{}, M);

    // The innermost TMA box dimension must fit in the swizzle width.
    static_assert(bK{} * sizeof(TA) <= (16u << ASwizzle::num_bits));
    static_assert(bK{} * sizeof(TB) <= (16u << BSwizzle::num_bits));
    static_assert(ASmemAlignment % 128 == 0);
    static_assert(BSmemAlignment % 128 == 0);
    // check for tma dim requirement (element num < 256 for all dims)
    static_assert(bM{} < 256);
    static_assert(bN{} < 256);
    static_assert(bK{} < 256);
    // Each stage must start at a 128-byte-aligned address.
    static_assert((bM{} * bK{} * sizeof(TA)) % 128 == 0);
    static_assert((bN{} * bK{} * sizeof(TB)) % 128 == 0);

    auto cta_tiler = make_tile(bM{}, bN{}, bK{});

    // smem_ptr_flag_bits<sizeof_bits_v<TA>> treat offset at byte level, otherwise it will be element level. However tma swizzle use byte level and accept M in [4, 5, 6]
    auto sA_layout = composition(ASwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TA>>{},
                                 make_layout(make_shape(bM{}, bK{}, Int<stages>{}),
                                             make_stride(bK{}, _1{}, bM{} * bK{})));
    auto sB_layout = composition(BSwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TB>>{},
                                 make_layout(make_shape(bN{}, bK{}, Int<stages>{}),
                                             make_stride(bK{}, _1{}, bN{} * bK{})));
    auto sC_layout = make_layout(make_shape(bM{}, bN{}));
    auto mA = make_tensor(make_gmem_ptr(tA), make_layout(make_shape(M, K), dA));
    auto mB = make_tensor(make_gmem_ptr(tB), make_layout(make_shape(N, K), dB));
    auto tma_copy_A = make_tma_copy(SM90_TMA_LOAD{}, mA, sA_layout(_, _, _0{}));
    auto tma_copy_B = make_tma_copy(SM90_TMA_LOAD{}, mB, sB_layout(_, _, _0{}));
    // 8 x 32 = 256 threads
    TiledMMA tile_mma_C = make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{}, Layout<Shape<_2, _4, _1>>{}); // 16x8x16 MMA, 16x on M, 8x on N, 16x on K
    dim3 gridDim(cdiv(M, bM{}), cdiv(N, bN{}));
    dim3 blockDim(size(tile_mma_C));
    using Storage = SharedStorage<TA, TB, decltype(sA_layout), decltype(sB_layout),
                                  stages, ASmemAlignment, BSmemAlignment>;
    constexpr size_t smem_size = sizeof(Storage);
    gemm_device<stages, ASmemAlignment, BSmemAlignment><<<gridDim, blockDim, smem_size, stream>>>(
        problem_shape, cta_tiler,
        tA, dA, sA_layout, tma_copy_A,
        tB, dB, sB_layout, tma_copy_B,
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

template <bool UseTN, class ASwizzle, class BSwizzle, class bM, class bN, class bK,
          class TA, class TB, class TC, class Alpha, class Beta>
void gemm_host(int m, int n, int k,
             const TA* A, const TB* B, TC* C,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    static_assert(ASwizzle::num_base == 4 && BSwizzle::num_base == 4,
                  "Expected 16-byte TMA swizzle atoms");
    constexpr int stages = 2;
    constexpr int ASmemAlignment = 128;
    constexpr int BSmemAlignment = 128;
    if constexpr (UseTN) {
        gemm_tn<stages, ASmemAlignment, BSmemAlignment, ASwizzle, BSwizzle, bM, bN, bK>(
            m, n, k, A, B, C, alpha, beta, stream);
    } else {
        gemm_nt<stages, ASmemAlignment, BSmemAlignment, ASwizzle, BSwizzle, bM, bN, bK>(
            m, n, k, A, B, C, alpha, beta, stream);
    }
}

int main(int argc, char* argv[]) {
    int repeats = 1;
    std::string layout = "nt";
    bool cpu_test = false;
    std::string swizzle_type = "s128B";
    argparse::ArgumentParser parser("CuTe matrix multiplication benchmark. Enter M, N, and K on stdin.");
    parser.add_argument({"-r", "--repeats", "repeats"}, repeats, "Number of benchmark runs.", 1);
    parser.add_argument({"-l", "--layout", "layout"}, layout, "Input matrix layout.", {"nt", "tn"});
    parser.add_argument({"-s", "--swizzle", "swizzle"}, swizzle_type, "Shared-memory swizzle.", {"s32B", "s64B", "s128B"});
    parser.add_flag({"-c", "--cpu", "mode"}, cpu_test, "Verify the GPU result against the CPU reference.", "cpu", "gpu");
    if (const auto status = parser.parse_args(argc, argv)) {
        return *status;
    }

    const bool use_tn = layout == "tn";
    printDeviceProps();
    int m, n, k;
    std::cout << "M, N, K = \n";
    std::cin >> m >> n >> k;

    using TA = cutlass::bfloat16_t;
    using TB = cutlass::bfloat16_t;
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

    auto launch_kernel = [&]<bool UseTN>(std::bool_constant<UseTN>) {
        // TMA and swizzled shared-memory pointers use byte addresses.
        using Swizzle128B = cute::Swizzle<3, 4, 3>;
        using Swizzle64B  = cute::Swizzle<2, 4, 3>;
        using Swizzle32B  = cute::Swizzle<1, 4, 3>;
        if (swizzle_type == "s128B") {
            using bM = cute::_64;
            using bN = cute::_64;
            using bK = cute::_64;
            gemm_host<UseTN, Swizzle128B, Swizzle128B, bM, bN, bK>(
                m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta);
        } else if (swizzle_type == "s64B") {
            using bM = std::conditional_t<UseTN, cute::_128, cute::_32>;
            using bN = std::conditional_t<UseTN, cute::_128, cute::_32>;
            using bK = std::conditional_t<UseTN, cute::_32, cute::_128>;
            gemm_host<UseTN, Swizzle64B, Swizzle64B, bM, bN, bK>(
                m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta);
        } else if (swizzle_type == "s32B") {
            using bM = std::conditional_t<UseTN, cute::_128, cute::_16>;
            using bN = std::conditional_t<UseTN, cute::_128, cute::_16>;
            using bK = std::conditional_t<UseTN, cute::_16, cute::_128>;
            gemm_host<UseTN, Swizzle32B, Swizzle32B, bM, bN, bK>(
                m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta);
        }
    };

    const auto [gpu_total_ms, gpu_avg_ms] = kernelTimer([&] {
        if (use_tn) {
            launch_kernel(std::true_type{});
        } else {
            launch_kernel(std::false_type{});
        }
    }, repeats);
    CUTE_CHECK_LAST();

    if (cpu_test) {
        const thrust::host_vector<TC> res = d_C;
        const auto a_layout = use_tn ? MatrixLayout::RowMajor : MatrixLayout::ColumnMajor;
        // CuTe views B as (N, K). The CPU reference uses logical B(K, N).
        const auto b_layout = use_tn ? MatrixLayout::ColumnMajor : MatrixLayout::RowMajor;
        constexpr auto c_layout = MatrixLayout::ColumnMajor;
        const std::vector<float> a_cpu(h_A.begin(), h_A.end());
        const std::vector<float> b_cpu(h_B.begin(), h_B.end());
        const auto cpu_result = reference_matmul(a_cpu, b_cpu, m, n, k, gpu_avg_ms,
                                                a_layout, b_layout, c_layout);
        constexpr double atol = 1e-5;
        constexpr double rtol = 2e-5;
        const bool matches = verify_matmul({res.data(), res.size()}, cpu_result, m, n,
                                           c_layout, atol, rtol);
        return matches ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

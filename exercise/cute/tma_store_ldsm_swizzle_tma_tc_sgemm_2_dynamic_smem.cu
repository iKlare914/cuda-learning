/*
LDSM_LOAD from smem -> rmem, register pipeline was used, tma store was used
BF16 Matmul + FP32 Accumulation
*/
#ifndef DEBUG
#define DEBUG 0
#endif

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

template<typename AElementType, typename BElementType,
         typename ASmemLayout, typename BSmemLayout,
         int stages,
         int alignment_A = 128, int alignment_B = 128>
struct MainloopStorage {
    alignas(alignment_A) cute::ArrayEngine<AElementType, cute::cosize_v<ASmemLayout>> Asmem;
    alignas(alignment_B) cute::ArrayEngine<BElementType, cute::cosize_v<BSmemLayout>> Bsmem;
    alignas(16) cute::uint64_t tma_load_mbar[stages];
};

template<typename CElementType, typename CSmemLayout,
         int stages, int alignment_C = 128>
struct EpilougeStorage {
    alignas(alignment_C) cute::ArrayEngine<CElementType, cute::cosize_v<CSmemLayout>> Csmem;
    alignas(16) cute::uint64_t tma_load_mbar[stages];
};

template<typename AElementType, typename BElementType, typename CElementType,
         typename ASmemLayout, typename BSmemLayout, typename CSmemLayout, 
         int mainloop_stages, int epilouge_stages, 
         int alignment_A = 128, int alignment_B = 128, int alignment_C = 128>
struct SharedStorage {
    union {
        MainloopStorage<AElementType, BElementType, ASmemLayout, BSmemLayout, mainloop_stages, alignment_A, alignment_B> mainloop;
        EpilougeStorage<CElementType, CSmemLayout, epilouge_stages, alignment_C> epilouge;
    };
};

// Designed for BF16 matmul and FP32 accumulate
template <int mainloop_stages, int epilouge_stages, bool delay_refill,
          int A_alignment, int B_alignment, int C_alignment, bool use_prefetch,
          class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class ATMACopy, class ASmemLDSMCopyAtom,
          class TB, class BStride, class BSmemLayout, class BTMACopy, class BSmemLDSMCopyAtom,
          class TC, class CStride, class CSmemLayout, class CTileMMA,
          class Epi_bM, class Epi_bN,
          class Epi_LoadCSmemLayout, class Epi_StoreCSmemLayout, class Epi_TMACopy, class Epi_TMAStore, 
          class Alpha, class Beta>
__global__ __launch_bounds__(decltype(size(CTileMMA{}))::value)
void gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
                 const TA* tA, AStride dA, ASmemLayout sA_layout, CUTE_GRID_CONSTANT ATMACopy const tma_copy_A, ASmemLDSMCopyAtom const ldsm_copy_A_atom,
                 const TB* tB, BStride dB, BSmemLayout sB_layout, CUTE_GRID_CONSTANT BTMACopy const tma_copy_B, BSmemLDSMCopyAtom const ldsm_copy_B_atom,
                 TC* tC, CStride dC, CSmemLayout sC_layout, CTileMMA tile_mma_C,
                 Epi_bM epi_bM, Epi_bN epi_bN,
                 Epi_LoadCSmemLayout epi_sC_layout_load, Epi_StoreCSmemLayout epi_sC_layout_store, CUTE_GRID_CONSTANT Epi_TMACopy const epi_tma_copy_C, CUTE_GRID_CONSTANT Epi_TMAStore const epi_tma_store_C, 
                 Alpha alpha, Beta beta)
{
    using namespace cute;
    static_assert(mainloop_stages > 0);
    static_assert(epilouge_stages > 0);
    CUTE_STATIC_ASSERT_V(rank(shape_MNK) == _3{}); // (M, N, K)
    CUTE_STATIC_ASSERT_V(rank(cta_tiler) == _3{}); // (BLK_M, BLK_N, BLK_K)

    static_assert(is_static<ASmemLayout>::value);
    static_assert(is_static<BSmemLayout>::value);
    static_assert(is_static<CSmemLayout>::value);

    CUTE_STATIC_ASSERT_V(rank(ASmemLayout{}) == _3{});
    CUTE_STATIC_ASSERT_V(rank(BSmemLayout{}) == _3{});
    CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<2>(ASmemLayout{}) == Int<mainloop_stages>{});
    CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));
    CUTE_STATIC_ASSERT_V(size<2>(BSmemLayout{}) == Int<mainloop_stages>{});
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
    const int K_TILE_MAX = size<2>(gA);

    auto cta_tma_a = tma_copy_A.get_slice(_0{}); // only one thread need tma slice
    auto cta_tma_b = tma_copy_B.get_slice(_0{}); // only one thread need tma slice

    // Dynamic shared memory buffer
    using SharedStorage = ::SharedStorage<TA, TB, TC, ASmemLayout, BSmemLayout, Epi_LoadCSmemLayout,
                                          mainloop_stages, epilouge_stages, A_alignment, B_alignment, C_alignment>;
    extern __shared__ __align__(alignof(SharedStorage)) char shared_memory[];
    SharedStorage& smem = *reinterpret_cast<SharedStorage*>(shared_memory);
    Tensor sA = make_tensor(make_smem_ptr(smem.mainloop.Asmem.begin()), sA_layout); // (BLK_M, BLK_K, mainloop_stages)
    Tensor sB = make_tensor(make_smem_ptr(smem.mainloop.Bsmem.begin()), sB_layout); // (BLK_N, BLK_K, mainloop_stages)
    Tensor tAsA = cta_tma_a.partition_D(sA); // (TMA, TMA_M, TMA_K, mainloop_stages)
    Tensor tBsB = cta_tma_b.partition_D(sB); // (TMA, TMA_N, TMA_K, mainloop_stages)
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
    const bool is_tma_issuer = threadIdx.x / 32 == 0 && elect_one_sync();
    #pragma unroll mainloop_stages
    for (int s = 0; s < mainloop_stages; ++s) {
        // elect one thread in a block
        if (s < K_TILE_MAX && is_tma_issuer) {
            cute::uint64_t& mbar = smem.mainloop.tma_load_mbar[s];
            mbar = 0;

            initialize_barrier(mbar, 1);
            set_barrier_transaction_bytes(mbar, kTmaTransactionBytes_a + kTmaTransactionBytes_b);

            // start tma copy
            copy(tma_copy_A.with(mbar), tAgA(_, _, _, s), tAsA(_, _, _, s));
            copy(tma_copy_B.with(mbar), tBgB(_, _, _, s), tBsB(_, _, _, s));
            // barriers Phase 0 -> Phase 1 when completed
        }
    }

    ThrMMA thr_mma = tile_mma_C.get_slice(threadIdx.x);
    Tensor tCgC = thr_mma.partition_C(gC); // (MMA, MMA_M, MMA_N)
    Tensor tCrC = thr_mma.make_fragment_C(tCgC); // (MMA, MMA_M, MMA_N) accumulator for tCgC
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0)); // (MMA, MMA_M, MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0)); // (MMA, MMA_N, MMA_K)
    // calculate inner K loop num
    constexpr int K_BLOCK_MAX = size<2>(tCrA);
    constexpr bool enable_prefetch = use_prefetch && K_BLOCK_MAX > 1;
    #if DEBUG
        if (thread0()) {
            if (K_BLOCK_MAX == 1) {
                print("Register prefetch disabled\n");
            } else {
                print("Register prefetch enabled\n");
            }
            print("tCgC:    "); print(tCgC); print("\n");
            print("tCrA:    "); print(tCrA); print("\n");
            print("tCrB:    "); print(tCrB); print("\n");
            print("tCrC:    "); print(tCrC); print("\n");
        }
    #endif

    // make LDSM copy
    TiledCopy ldsm_copy_A = make_tiled_copy_A(ldsm_copy_A_atom, tile_mma_C);
    TiledCopy ldsm_copy_B = make_tiled_copy_B(ldsm_copy_B_atom, tile_mma_C);
    ThrCopy s2r_thr_copy_A = ldsm_copy_A.get_slice(threadIdx.x);
    ThrCopy s2r_thr_copy_B = ldsm_copy_B.get_slice(threadIdx.x);
    Tensor tXsA = s2r_thr_copy_A.partition_S(sA); // (CPY, MMA_M, MMA_K, mainloop_stages)
    Tensor tXsB = s2r_thr_copy_B.partition_S(sB); // (CPY, MMA_N, MMA_K, mainloop_stages)
    // retile changes view rather than data
    Tensor tXrA = s2r_thr_copy_A.retile_D(tCrA); // (CPY, MMA_M, MMA_K)
    Tensor tXrB = s2r_thr_copy_B.retile_D(tCrB); // (CPY, MMA_N, MMA_K)

    #if DEBUG
        if (thread0()) {
            print("tXsA:    "); print(tXsA); print("\n");
            print("tXsB:    "); print(tXsB); print("\n");
            print("tXrA:    "); print(tXrA); print("\n");
            print("tXrB:    "); print(tXrB); print("\n");
            print("tCrA:    "); print(tCrA); print("\n");
            print("tCrB:    "); print(tCrB); print("\n");
        }
    #endif

    CUTE_STATIC_ASSERT_V(  shape(tCrC) ==   shape(tCgC));                // (MMA,MMA_M,MMA_N)
    // CUTE_STATIC_ASSERT_V(size<1>(tCgC) == size<1>(tCsA));                // MMA_M
    // CUTE_STATIC_ASSERT_V(size<2>(tCgC) == size<1>(tCsB));                // MMA_N
    // CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCsB));                // MMA_K


    clear(tCrC); // Clear register accumulator !!!!!
    int phase_bit = 0;
    auto prefetch_register = [&](int stage, int fetch_k, bool wait) -> void {
        // wait for stage
        if (wait) { // implicit wait for tma
            wait_barrier(smem.mainloop.tma_load_mbar[stage], phase_bit); // fliped phase bit will reset pending arrive, so barrier update in fetch stage branch does not need a syncthread
        }
        copy(ldsm_copy_A_atom, tXsA(_, _, fetch_k, stage), tXrA(_, _, fetch_k));
        copy(ldsm_copy_B_atom, tXsB(_, _, fetch_k, stage), tXrB(_, _, fetch_k));
    };

    // Prefetch registers
    __syncthreads(); // wait for barrier init
    // wait for first stage
    bool enable_wait = true;
    if constexpr (enable_prefetch) prefetch_register(_0{}, _0{}, enable_wait);
    for (int k = 0, stage = 0, fetch_tile = mainloop_stages; k < K_TILE_MAX; ++k, ++fetch_tile) {
        #pragma unroll K_BLOCK_MAX
        for (int inner_k_loop = 0, fetch_register_k = int(enable_prefetch); inner_k_loop < K_BLOCK_MAX; ++inner_k_loop, ++fetch_register_k) {
            bool is_final_k = false;
            if constexpr (enable_prefetch) {
                if (fetch_register_k == K_BLOCK_MAX) {
                    enable_wait = true;
                    fetch_register_k = 0;
                    ++stage;
                    if (stage == mainloop_stages) {
                        stage = 0;
                        phase_bit ^= 1;
                    }
                    is_final_k = k == K_TILE_MAX - 1;
                }
                // last inner k in last K tile does not need prefetch
                if (!is_final_k) prefetch_register(stage, fetch_register_k, enable_wait);
            } else {
                prefetch_register(stage, fetch_register_k, true);
                if (fetch_register_k == K_BLOCK_MAX - 1) {
                    ++stage;
                    if (stage == mainloop_stages) {
                        stage = 0;
                        phase_bit ^= 1;
                    }
                }
            }
            enable_wait = false;
            gemm(tile_mma_C, tCrA(_, _, inner_k_loop), tCrB(_, _, inner_k_loop), tCrC);
        }
        __syncthreads(); // wait for tensor to be consumed by gemm
        if (fetch_tile < K_TILE_MAX && is_tma_issuer) {
            int write_stage = fetch_tile % mainloop_stages;
            auto& mbar = smem.mainloop.tma_load_mbar[write_stage];
            set_barrier_transaction_bytes(mbar, kTmaTransactionBytes_a + kTmaTransactionBytes_b);
            copy(tma_copy_A.with(mbar), tAgA(_, _, _, fetch_tile), tAsA(_, _, _, write_stage));
            copy(tma_copy_B.with(mbar), tBgB(_, _, _, fetch_tile), tBsB(_, _, _, write_stage));
        }
    }

    // Epilouge
    auto epi_tiler = make_tile(epi_bM, epi_bN);
    auto epi_coord = make_coord(blockIdx.x, blockIdx.y);
    Tensor e_mC = epi_tma_copy_C.get_tma_tensor(select<0, 1>(shape_MNK)); // (M, N)
    Tensor e_gC = local_tile(e_mC, select<0, 1>(cta_tiler), epi_coord); // (BLK_M, BLK_N)
    Tensor e_gC_epi = flat_divide(e_gC, epi_tiler); // (EPI_M, EPI_N, NUM_EM, NUM_EN) NUM_X = BLK_X / EPI_X
    Tensor e_gC_pipe = group_modes<2, 4>(e_gC_epi); // (EPI_M, EPI_N, (NUM_EM, NUM_EN)) == (..., EPI)
    Tensor e_sC_load = make_tensor(make_smem_ptr(smem.epilouge.Csmem.begin()), epi_sC_layout_load); // (EPI_M, EPI_N, epilouge_stages)

    // TMA LOAD PARTITION
    auto epi_tma_copy = epi_tma_copy_C.get_slice(_0{});
    Tensor e_tLCgC = epi_tma_copy.partition_S(e_gC_pipe); // (TMA, TMA_M, TMA_N, EPI)
    Tensor e_tLCsC = epi_tma_copy.partition_D(e_sC_load); // (TMA, TMA_M, TMA_N, epilouge_stages)

    #if DEBUG
        if (thread0()) {
            print("e_tLCgC:                         "); print(e_tLCgC);            print("\n");
            print("e_tLCsC:                         "); print(e_tLCgC);            print("\n");
            print("TMA Box size for e_sC_load:      "); print(shape<0>(e_tLCsC));  print("\n");
            print("TMA Box nums for e_sC_load:      "); print(size<1>(e_tLCgC) * size<2>(e_tLCgC)); print("\n");
        }
    #endif

    constexpr int EPI_NUM = size<3>(e_tLCgC);
    constexpr size_t kTmaTransactionBytes_c = sizeof(TC) * size(epi_tiler);
    static_assert(EPI_NUM >= size<3>(e_tLCsC)); // EPI >= epi_stages
    static_assert(size<1>(e_tLCgC) == size<1>(e_tLCsC));
    static_assert(size<0>(e_tLCgC) == size<0>(e_tLCsC));
    
    // TMA STORE PARTITION, same gmem
    auto epi_tma_store = epi_tma_store_C.get_slice(_0{});
    Tensor e_sC_store = make_tensor(make_smem_ptr(smem.epilouge.Csmem.begin()), epi_sC_layout_store);
    Tensor e_tSCgC = epi_tma_store.partition_D(e_gC_pipe); // (TMA, TMA_M, TMA_N, EPI)
    Tensor e_tSCsC = epi_tma_store.partition_S(e_sC_store); // (TMA, TMA_M, TMA_N, epilouge_stages)
    static_assert(EPI_NUM >= size<3>(e_tSCsC)); // EPI >= epi_stages
    static_assert(size<3>(e_tSCsC) == size<3>(e_tLCsC)); // same epi stages
    static_assert(size<1>(e_tSCgC) == size<1>(e_tSCsC));
    static_assert(size<0>(e_tSCgC) == size<0>(e_tSCsC));

    // Leave one stage free for refill while the newest store is still reading SMEM.
    constexpr int pending_stores = (delay_refill && epilouge_stages > 1) ? 1 : 0;
    constexpr int prefill_tiles = epilouge_stages - pending_stores;
    const bool load_c = beta != Beta{0};
    #pragma unroll epilouge_stages
    for (int s = 0; s < epilouge_stages; ++s) {
        if (load_c && is_tma_issuer) {
            cute::uint64_t& mbar = smem.epilouge.tma_load_mbar[s];
            mbar = 0;

            // The initially empty stage also needs a barrier for its first refill.
            initialize_barrier(mbar, 1);
            if (s < prefill_tiles) {
                set_barrier_transaction_bytes(mbar, kTmaTransactionBytes_c);
                copy(epi_tma_copy_C.with(mbar), e_tLCgC(_, _, _, s), e_tLCsC(_, _, _, s));
            }
        }
    }

    // Derive per-thread repeats from one epilogue tile, including repeats within a TiledMMA.
    Tensor tCsC_load = thr_mma.partition_C(e_sC_load); // (MMA, M_REP, N_REP, epilouge_stage)
    Tensor tCsC_store = thr_mma.partition_C(e_sC_store); // (MMA, M_REP, N_REP, epilouge_stages) same shape as tCsC_load, but stride may be different

    #if DEBUG
        if (thread0()) {
            print("tCsC_load:   "); print(tCsC_load); print("\n");
            print("tCsC_store:   "); print(tCsC_store); print("\n");
        }
    #endif
    auto acc_tiler = make_tile(size<0>(tCrC), size<1>(tCsC_load), size<2>(tCsC_load));
    Tensor tCrC_epi = flat_divide(tCrC, acc_tiler); // (MMA, M_REP, N_REP, 1, NUM_EM, NUM_EN)
    static_assert(size<4>(tCrC_epi) == size<2>(e_gC_epi));
    static_assert(size<5>(tCrC_epi) == size<3>(e_gC_epi));
    Tensor tCrC_pipe = group_modes<3, 6>(tCrC_epi); // (MMA, M_REP, N_REP, (1, NUM_EM, NUM_EN)) Same linear tile index as e_gC_pipe
    Tensor e_tCrD = make_fragment_like(tCsC_store(_, _, _, _0{}));

    if (load_c) {
        __syncthreads(); // Wait for the C load barriers to be initialized.
    }

    int epi_phase_bit = 0;
    for (int s = 0, stage = 0, fetch_tile = prefill_tiles; s < EPI_NUM; ++s, ++fetch_tile) {
        Tensor acc = tCrC_pipe(_, _, _, s);
        if (load_c) {
            wait_barrier(smem.epilouge.tma_load_mbar[stage], epi_phase_bit);
            copy(AutoVectorizingCopy{}, tCsC_load(_, _, _, stage), e_tCrD);
        }
        // axpby writes alpha * acc without reading e_tCrD when beta is zero.
        axpby(alpha, acc, beta, e_tCrD);
        // Finish reading C or wait for the issuer to release a reused store stage.
        if (load_c || s >= epilouge_stages) {
            __syncthreads();
        }
        copy(AutoVectorizingCopy{}, e_tCrD, tCsC_store(_, _, _, stage));

        tma_store_fence(); // Generic Proxy -> Async Proxy
        __syncthreads(); // make sure smem was updated

        if (is_tma_issuer) {
            copy(epi_tma_store_C, e_tSCsC(_, _, _, stage), e_tSCgC(_, _, _, s));
            tma_store_arrive();
            tma_store_wait<pending_stores>();

            if (load_c && fetch_tile < EPI_NUM) {
                const int write_stage = fetch_tile % epilouge_stages;
                auto& mbar = smem.epilouge.tma_load_mbar[write_stage];
                set_barrier_transaction_bytes(mbar, kTmaTransactionBytes_c);
                copy(epi_tma_copy_C.with(mbar), e_tLCgC(_, _, _, fetch_tile), e_tLCsC(_, _, _, write_stage));
            }
        }

        ++stage;
        if (stage == epilouge_stages) {
            stage = 0;
            epi_phase_bit ^= 1;
        }
    }
    if constexpr (pending_stores > 0) {
        if (is_tma_issuer) tma_store_wait<0>();
    }
}

template <bool Transpose, class Element, class LayoutTV>
constexpr auto make_ldsm_copy_atom(LayoutTV const&)
{
    using namespace cute;
    // Each LDSM .m8n8.b16 matrix contributes one 32-bit register per thread.
    constexpr int bits = size<1>(LayoutTV{}) * sizeof_bits_v<Element>;
    static_assert(bits == 32 || bits == 64 || bits == 128,
                  "Per-thread MMA values must fit in one x1, x2, or x4 LDSM");

    using LdsmX1 = std::conditional_t<Transpose, SM75_U16x2_LDSM_T, SM75_U32x1_LDSM_N>;
    using LdsmX2 = std::conditional_t<Transpose, SM75_U16x4_LDSM_T, SM75_U32x2_LDSM_N>;
    using LdsmX4 = std::conditional_t<Transpose, SM75_U16x8_LDSM_T, SM75_U32x4_LDSM_N>;
    using Ldsm = std::conditional_t<bits == 128, LdsmX4,
                 std::conditional_t<bits == 64, LdsmX2, LdsmX1>>;
    return Copy_Atom<Ldsm, Element>{};
}

template <size_t SmemSize, class Kernel>
static void configure_gemm_kernel(Kernel kernel, unsigned block_size, [[maybe_unused]] dim3 grid_dim)
{
    if constexpr (SmemSize > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemSize));
    }
#if DEBUG
    int ctas_per_sm;
    int device;
    int sm_count;
    cudaFuncAttributes attrs{};
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, block_size, SmemSize));
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    const size_t grid_ctas = static_cast<size_t>(grid_dim.x) * grid_dim.y * grid_dim.z;
    const double waves = static_cast<double>(grid_ctas) / (sm_count * ctas_per_sm);
    std::printf("RESOURCES smem=%zu threads=%u regs=%d local=%zu ctas_per_sm=%d "
                "sm_count=%d grid_ctas=%zu waves=%.2f\n",
                SmemSize, block_size, attrs.numRegs, attrs.localSizeBytes, ctas_per_sm,
                sm_count, grid_ctas, waves);
#endif
}

template <int stages, int ASmemAlignment, int BSmemAlignment, bool use_prefetch, class ASwizzle, class BSwizzle,
          class bM, class bN, class bK,
          class TA, class TB, class TC, class Alpha, class Beta>
void gemm_nt(int m, int n, int k,
             const TA* tA, const TB* tB, TC* tC,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    // using namespace cute;
    // static_assert(is_static<bM>::value);
    // static_assert(is_static<bN>::value);
    // static_assert(is_static<bK>::value);

    // auto problem_shape = make_shape(m, n, k);

    // // A(M, K) is M-major and the CuTe view of B(N, K) is N-major.
    // // Their leading dimensions must give 16-byte-aligned TMA strides.
    // auto dA = make_stride(_1{}, m);
    // auto dB = make_stride(_1{}, n);
    // auto dC = make_stride(n, _1{});

    // // The innermost TMA box dimension must fit in the swizzle width.
    // static_assert(bM{} * sizeof(TA) <= (16u << ASwizzle::num_bits));
    // static_assert(bN{} * sizeof(TB) <= (16u << BSwizzle::num_bits));
    // // Smem address must be at least 128B aligned
    // static_assert(ASmemAlignment % 128 == 0);
    // static_assert(BSmemAlignment % 128 == 0);
    // // Each dimension must have at most 256 element
    // static_assert(bM{} < 256 && bN{} < 256 && bK{} < 256);
    // // Each stage must start at a 128-byte-aligned address.
    // static_assert((bM{} * bK{} * sizeof(TA)) % 128 == 0);
    // static_assert((bN{} * bK{} * sizeof(TB)) % 128 == 0);


    // auto cta_tiler = make_tile(bM{}, bN{}, bK{});

    // // TMA swizzles byte addresses. Keep M and N contiguous in shared memory.
    // auto sA_layout = composition(ASwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TA>>{},
    //                              make_layout(make_shape(bM{}, bK{}, Int<stages>{}),
    //                                          make_stride(_1{}, bM{}, bM{} * bK{})));
    // auto sB_layout = composition(BSwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TB>>{},
    //                              make_layout(make_shape(bN{}, bK{}, Int<stages>{}),
    //                                          make_stride(_1{}, bN{}, bN{} * bK{})));
    // auto sC_layout = make_layout(make_shape(bM{}, bN{}));
    // auto mA = make_tensor(make_gmem_ptr(tA), make_layout(make_shape(m, k), dA));
    // auto mB = make_tensor(make_gmem_ptr(tB), make_layout(make_shape(n, k), dB));
    // auto tma_copy_A = make_tma_copy(SM90_TMA_LOAD{}, mA, sA_layout(_, _, _0{}));
    // auto tma_copy_B = make_tma_copy(SM90_TMA_LOAD{}, mB, sB_layout(_, _, _0{}));

    // // Keep the MMA tile within the CTA tile for smaller NT swizzles.
    // using MmaWarpsM = decltype(cute::min(_2{}, bM{} / _16{}));
    // using MmaWarpsN = decltype(cute::min(_4{}, bN{} / _8{}));
    // constexpr TiledMMA tile_mma_C = make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{},
    //                                               Layout<Shape<MmaWarpsM, MmaWarpsN, _1>>{});
    // static_assert(bM{} % tile_size<0>(tile_mma_C) == _0{});
    // static_assert(bN{} % tile_size<1>(tile_mma_C) == _0{});
    // static_assert(bK{} % tile_size<2>(tile_mma_C) == _0{});
    // auto ldsm_copy_A = make_ldsm_copy_atom<true, TA>(tile_mma_C.get_layoutA_TV());
    // auto ldsm_copy_B = make_ldsm_copy_atom<true, TB>(tile_mma_C.get_layoutB_TV());

    // dim3 gridDim(cdiv(m, bM{}), cdiv(n, bN{}));
    // dim3 blockDim(size(tile_mma_C));
    // using Storage = SharedStorage<TA, TB, decltype(sA_layout), decltype(sB_layout),
    //                               stages, ASmemAlignment, BSmemAlignment>;
    // constexpr size_t smem_size = sizeof(Storage);
    // auto kernel_fptr = &gemm_device<stages, ASmemAlignment, BSmemAlignment, use_prefetch,
    //     decltype(problem_shape), decltype(cta_tiler),
    //     TA, decltype(dA), decltype(sA_layout), decltype(tma_copy_A), decltype(ldsm_copy_A),
    //     TB, decltype(dB), decltype(sB_layout), decltype(tma_copy_B), decltype(ldsm_copy_B),
    //     TC, decltype(dC), decltype(sC_layout), std::remove_const_t<decltype(tile_mma_C)>, Alpha, Beta>;

    // configure_gemm_kernel<smem_size>(kernel_fptr, blockDim.x, gridDim);
    // kernel_fptr<<<gridDim, blockDim, smem_size, stream>>>(
    //     problem_shape, cta_tiler,
    //     tA, dA, sA_layout, tma_copy_A, ldsm_copy_A,
    //     tB, dB, sB_layout, tma_copy_B, ldsm_copy_B,
    //     tC, dC, sC_layout, tile_mma_C,
    //     alpha, beta
    // );
    assert(false && "Not implemented");
}

template <int mainloop_stages, int epilouge_stages, bool delay_refill,
          int ASmemAlignment, int BSmemAlignment, int CSmemAlignment, bool use_prefetch, class ASwizzle, class BSwizzle, class CSwizzle,
          class bM, class bN, class bK, class epi_bM, class epi_bN, class epi_TMABox_m, class epi_TMABox_n,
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
    static_assert(is_static<epi_bM>::value);
    static_assert(is_static<epi_bN>::value);
    static_assert(is_static<epi_TMABox_m>::value && is_static<epi_TMABox_n>::value);
    // tma box must divide epi tile evenly
    static_assert(epi_bM{} % epi_TMABox_m{} == _0{} && epi_bN{} % epi_TMABox_n{} == _0{});
    // epi tile must divide cta tile evenly
    static_assert(bM{} % epi_bM{} == _0{} && bN{} % epi_bN{} == _0{});

    auto M = int(m);
    auto N = int(n);
    auto K = int(k); 

    auto problem_shape = make_shape(M, N, K);

    auto dA = make_stride(K, _1{});
    auto dB = make_stride(K, _1{});
    auto dC = make_stride(N, _1{});
    // The innermost TMA box dimension must fit in the swizzle width.
    static_assert(bK{} * sizeof(TA) <= (16u << ASwizzle::num_bits));
    static_assert(bK{} * sizeof(TB) <= (16u << BSwizzle::num_bits));
    static_assert(epi_TMABox_n{} * sizeof(TC) <= (16u << CSwizzle::num_bits));
    // Smem address must be at least 128B aligned
    static_assert(ASmemAlignment % 128 == 0);
    static_assert(BSmemAlignment % 128 == 0);
    static_assert(CSmemAlignment % 128 == 0);
    // check for tma dim requirement (element num < 256 for all dims)
    static_assert(bM{} < 256);
    static_assert(bN{} < 256);
    static_assert(bK{} < 256);
    static_assert(epi_TMABox_m{} < 256);
    // Each stage must start at a 128-byte-aligned address.
    static_assert((bM{} * bK{} * sizeof(TA)) % 128 == 0);
    static_assert((bN{} * bK{} * sizeof(TB)) % 128 == 0);
    static_assert((epi_TMABox_m{} * epi_TMABox_n{} * sizeof(TC)) % 128 == 0);

    auto cta_tiler = make_tile(bM{}, bN{}, bK{});

    // smem_ptr_flag_bits<sizeof_bits_v<TA>> treat offset at byte level, otherwise it will be element level. However tma swizzle use byte level and accept M in [4, 5, 6]
    auto sA_layout = composition(ASwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TA>>{},
                                 make_layout(make_shape(bM{}, bK{}, Int<mainloop_stages>{}),
                                             make_stride(bK{}, _1{}, bM{} * bK{})));
    auto sB_layout = composition(BSwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TB>>{},
                                 make_layout(make_shape(bN{}, bK{}, Int<mainloop_stages>{}),
                                             make_stride(bK{}, _1{}, bN{} * bK{})));
    auto sC_layout = make_layout(make_shape(bM{}, bN{}));

    auto epi_sC_layout_atom = composition(CSwizzle{}, smem_ptr_flag_bits<sizeof_bits_v<TC>>{},
                                      make_layout(make_shape(epi_TMABox_m{}, epi_TMABox_n{}),
                                                  make_stride(epi_TMABox_n{}, _1{})));
    auto epi_sC_layout_load = tile_to_shape(epi_sC_layout_atom, make_tile(epi_bM{}, epi_bN{}, Int<epilouge_stages>{}));
    auto epi_sC_layout_store = tile_to_shape(epi_sC_layout_atom, make_tile(epi_bM{}, epi_bN{}, Int<epilouge_stages>{})); // same as load here
    static_assert(cosize(epi_sC_layout_load(_, _, _0{})) == cosize(epi_sC_layout_store(_, _, _0{}))); // reuse smem in stage granularity, cosize per stage must be identical 
    static_assert(stride<2>(get_nonswizzle_portion(epi_sC_layout_load)) == stride<2>(get_nonswizzle_portion(epi_sC_layout_store))); // reuse smem in stage granularity, stride/offset of per stage must be identical

    auto mA = make_tensor(make_gmem_ptr(tA), make_layout(make_shape(M, K), dA));
    auto mB = make_tensor(make_gmem_ptr(tB), make_layout(make_shape(N, K), dB));
    auto epi_mC = make_tensor(make_gmem_ptr(tC), make_layout(make_shape(M, N), dC));
    auto tma_copy_A = make_tma_copy(SM90_TMA_LOAD{}, mA, sA_layout(_, _, _0{}));
    auto tma_copy_B = make_tma_copy(SM90_TMA_LOAD{}, mB, sB_layout(_, _, _0{}));
    auto epi_tma_copy_C = make_tma_copy(SM90_TMA_LOAD{}, epi_mC, epi_sC_layout_load(_, _, _0{}));
    auto epi_tma_store_C = make_tma_copy(SM90_TMA_STORE{}, epi_mC, epi_sC_layout_store(_, _, _0{}));
    // 8 x 32 = 256 threads
    // LDSM_A x4 | LDSM_B x 2
    // constexpr TiledMMA tile_mma_C = make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{}, Layout<Shape<_2, _4, _1>>{}); // 32x32x16
    // 4 x 32 = 128 threads
    // LDSM_A x4 | LDSM_B x4
    TiledMMA tile_mma_C = make_tiled_mma(SM80_16x8x16_F32BF16BF16F32_TN{}, 
                                                    Layout<Shape<_2, _2, _1>>{}, 
                                                    Tile<_32, _32, _16>{}); // 32x32x16

    #if DEBUG
        print("LDSM bits A: %d\n", int(size<1>(tile_mma_C.get_layoutA_TV()) * sizeof_bits_v<TA>));
        print("LDSM bits B: %d\n", int(size<1>(tile_mma_C.get_layoutB_TV()) * sizeof_bits_v<TB>));
    #endif
    static_assert(bM{} % tile_size<0>(tile_mma_C) == _0{} && epi_bM{} % tile_size<0>(tile_mma_C) == _0{});
    static_assert(bN{} % tile_size<1>(tile_mma_C) == _0{} && epi_bN{} % tile_size<1>(tile_mma_C) == _0{});
    static_assert(bK{} % tile_size<2>(tile_mma_C) == _0{});
    auto ldsm_copy_A = make_ldsm_copy_atom<false, TA>(tile_mma_C.get_layoutA_TV());
    auto ldsm_copy_B = make_ldsm_copy_atom<false, TB>(tile_mma_C.get_layoutB_TV());

    dim3 gridDim(cdiv(M, bM{}), cdiv(N, bN{}));
    dim3 blockDim(size(tile_mma_C));
    using Storage = SharedStorage<TA, TB, TC, decltype(sA_layout), decltype(sB_layout), decltype(epi_sC_layout_load),
                                  mainloop_stages, epilouge_stages, ASmemAlignment, BSmemAlignment, CSmemAlignment>;
    constexpr size_t smem_size = sizeof(Storage);
    auto kernel_fptr = &gemm_device<mainloop_stages, epilouge_stages, delay_refill,
        ASmemAlignment, BSmemAlignment, CSmemAlignment, use_prefetch,
        decltype(problem_shape), decltype(cta_tiler),
        TA, decltype(dA), decltype(sA_layout), decltype(tma_copy_A), decltype(ldsm_copy_A),
        TB, decltype(dB), decltype(sB_layout), decltype(tma_copy_B), decltype(ldsm_copy_B),
        TC, decltype(dC), decltype(sC_layout), decltype(tile_mma_C),
        epi_bM, epi_bN, decltype(epi_sC_layout_load), decltype(epi_sC_layout_store),
        decltype(epi_tma_copy_C), decltype(epi_tma_store_C), Alpha, Beta>;

    configure_gemm_kernel<smem_size>(kernel_fptr, blockDim.x, gridDim);
    kernel_fptr<<<gridDim, blockDim, smem_size, stream>>>(
        problem_shape, cta_tiler,
        tA, dA, sA_layout, tma_copy_A, ldsm_copy_A,
        tB, dB, sB_layout, tma_copy_B, ldsm_copy_B,
        tC, dC, sC_layout, tile_mma_C,
        epi_bM{}, epi_bN{}, epi_sC_layout_load, epi_sC_layout_store, epi_tma_copy_C, epi_tma_store_C,
        alpha, beta
    );
}

template<class T>
void dataGen(thrust::host_vector<T> &vec, int n) {
    for(int i = 0; i < n; ++i) {
        vec[i] = (T)((float)((rand() % 10000) + 1) / 10000.0f);
    }

}

template <bool UseTN, bool UsePrefetch, class ASwizzle, class BSwizzle, class bM, class bN, class bK,
          class TA, class TB, class TC, class Alpha, class Beta>
void gemm_host(int m, int n, int k,
             const TA* A, const TB* B, TC* C,
             Alpha alpha, Beta beta,
             cudaStream_t stream = 0)
{
    static_assert(ASwizzle::num_base == 4 && BSwizzle::num_base == 4,
                  "Expected 16-byte TMA swizzle atoms");
    constexpr int mainloop_stages = 2;
    constexpr int ASmemAlignment = 128;
    constexpr int BSmemAlignment = 128;
    if constexpr (UseTN) {
        constexpr int epilouge_stages = 2;
        constexpr bool delay_refill = true; // Single-stage epilogues always refill immediately.
        constexpr int CSmemAlignment = 128;
        using CSwizzle = ASwizzle;
        using epi_bM = cute::_32;
        using epi_bN = cute::_32;
        // One contiguous FP32 box row spans the selected swizzle width.
        using epi_TMABox_n = cute::Int<(16u << CSwizzle::num_bits) / sizeof(TC)>;
        gemm_tn<mainloop_stages, epilouge_stages, delay_refill, ASmemAlignment, BSmemAlignment, CSmemAlignment,
                UsePrefetch, ASwizzle, BSwizzle, CSwizzle, bM, bN, bK, epi_bM, epi_bN, epi_bM, epi_TMABox_n>(
            m, n, k, A, B, C, alpha, beta, stream);
    } else {
        gemm_nt<mainloop_stages, ASmemAlignment, BSmemAlignment, UsePrefetch, ASwizzle, BSwizzle, bM, bN, bK>(
            m, n, k, A, B, C, alpha, beta, stream);
    }
}

int main(int argc, char* argv[]) {
    int repeats = 1;
    std::string layout = "tn";
    bool cpu_test = false;
    bool use_prefetch = false;
    std::string swizzle_type = "s128B";
    argparse::ArgumentParser parser("CuTe matrix multiplication benchmark. Enter M, N, and K on stdin.");
    parser.add_argument({"-r", "--repeats", "repeats"}, repeats, "Number of benchmark runs.", 1);
    parser.add_argument({"-l", "--layout", "layout"}, layout, "Input matrix layout.", {"nt", "tn"});
    parser.add_flag({"-p", "--prefetch", "prefetch"}, use_prefetch, "Enable register prefetch.");
    parser.add_argument({"-s", "--swizzle", "swizzle"}, swizzle_type, "Shared-memory swizzle.", {"s32B", "s64B", "s128B"});
    parser.add_flag({"-c", "--cpu", "mode"}, cpu_test, "Verify the GPU result against the CPU reference.", "cpu", "gpu");
    if (const auto status = parser.parse_args(argc, argv)) {
        return *status;
    }

    const bool use_tn = layout == "tn";
    if (!use_tn) {
        std::cerr << "Only TN is implemented for this kernel.\n";
        return EXIT_FAILURE;
    }
    printDeviceProps();
    int m, n, k;
    std::cout << "M, N, K = \n";
    std::cin >> m >> n >> k;

    if (!std::cin || m <= 0 || n <= 0 || k <= 0 || n % 4 != 0 || k % 8 != 0) {
        std::cerr << "Expected positive M, N, K with N divisible by 4 and K divisible by 8 for TMA strides.\n";
        return EXIT_FAILURE;
    }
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

    auto launch_kernel = [&]<bool UseTN, bool UsePrefetch>(std::bool_constant<UseTN>, std::bool_constant<UsePrefetch>) {
        // TMA and swizzled shared-memory pointers use byte addresses.
        using Swizzle128B = cute::Swizzle<3, 4, 3>;
        using Swizzle64B  = cute::Swizzle<2, 4, 3>;
        using Swizzle32B  = cute::Swizzle<1, 4, 3>;
        if (swizzle_type == "s128B") {
            // Slower, SW Power Cap
            // using bM = cute::_64;
            // using bN = cute::_64;
            // using bK = cute::_64;
            // Use the larger tile for TN. The NT TMA box holds at most 64 BF16 elements along M and N.
            using bM = std::conditional_t<UseTN, cute::_96, cute::_64>;
            using bN = bM;
            using bK = cute::_64;
            gemm_host<UseTN, UsePrefetch, Swizzle128B, Swizzle128B, bM, bN, bK>(
                m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta);
        } else if (swizzle_type == "s64B") {
            using bM = std::conditional_t<UseTN, cute::_128, cute::_32>;
            using bN = std::conditional_t<UseTN, cute::_128, cute::_32>;
            using bK = std::conditional_t<UseTN, cute::_32, cute::_128>;
            gemm_host<UseTN, UsePrefetch, Swizzle64B, Swizzle64B, bM, bN, bK>(
                m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta);
        } else if (swizzle_type == "s32B") {
            using bM = std::conditional_t<UseTN, cute::_128, cute::_16>;
            using bN = std::conditional_t<UseTN, cute::_128, cute::_16>;
            using bK = std::conditional_t<UseTN, cute::_16, cute::_128>;
            gemm_host<UseTN, UsePrefetch, Swizzle32B, Swizzle32B, bM, bN, bK>(
                m, n, k, d_A.data().get(), d_B.data().get(), d_C.data().get(), alpha, beta);
        }
    };

    const auto [gpu_total_ms, gpu_avg_ms] = kernelTimer([&] {
        if (use_tn) {
            if (use_prefetch)
                launch_kernel(std::true_type{}, std::true_type{});
            else
                launch_kernel(std::true_type{}, std::false_type{});
        } else {
            if (use_prefetch)
                launch_kernel(std::false_type{}, std::true_type{});
            else
                launch_kernel(std::false_type{}, std::false_type{});
        }
    }, repeats);
    CUTE_CHECK_LAST();

    if (cpu_test) {
        const thrust::host_vector<TC> res = d_C;
        const auto a_layout = use_tn ? MatrixLayout::RowMajor : MatrixLayout::ColumnMajor;
        // CuTe views B as (N, K). The CPU reference uses logical B(K, N).
        const auto b_layout = use_tn ? MatrixLayout::ColumnMajor : MatrixLayout::RowMajor;
        constexpr const auto c_layout = MatrixLayout::RowMajor;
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

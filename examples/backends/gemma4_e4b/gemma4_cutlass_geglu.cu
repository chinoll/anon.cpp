#include "gemma4_cutlass_geglu.cuh"

#include <cstdio>
#include <stdexcept>
#include <string>

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#pragma nv_diag_suppress 2908
#pragma nv_diag_suppress 20012

#include "cutlass/cutlass.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/barrier.h"
#include "cutlass/numeric_types.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"
#include "cute/atom/copy_traits_sm90_tma.hpp"

namespace gemma4 {
namespace {

using namespace cute;

__device__ __forceinline__ float g4c_tanh_approx(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float g4c_rcp_approx(float x) {
    float r;
    // Stage 6G SASS fix: .ftz eliminates 6-insn FSETP/FSEL/FMUL denorm guard on every MUFU.RCP!
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float g4c_rsqrt_approx_ftz(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Stage 6G Round-2 SASS fix: 14-insn branchless SM120 PTX NVFP4 4-elem quantizer!
// Direct separate uint32_t low-byte outputs eliminate PRMT+LOP3+LOP3+SHF unpack overhead!
__device__ __forceinline__ void g4c_nvfp4_quant4_ptx(
    float y0, float y1, float y2, float y3,
    float inv_6gs, float out_gs,
    uint8_t& out_b0, uint8_t& out_b1, uint8_t& out_sf
) {
    float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));

    const float sf_ideal = fminf(am * inv_6gs, 448.0f);
    uint16_t raw16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(raw16) : "f"(sf_ideal), "f"(0.0f));
    const bool nz = (am > 1e-30f);
    uint32_t sf_u32 = static_cast<uint32_t>(raw16) & 0xFFu;
    sf_u32 = nz ? (sf_u32 ? sf_u32 : 1u) : 0u;
    out_sf = static_cast<uint8_t>(sf_u32);

    uint32_t h2_raw;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_raw) : "h"(static_cast<uint16_t>(sf_u32)));
    const float sf_f = __half2float(__ushort_as_half(static_cast<uint16_t>(h2_raw)));
    const float inv_eff = nz ? g4c_rcp_approx(sf_f * out_gs) : 0.0f;

    uint32_t r0, r1;
    asm("{ .reg .b8 b0, b1;                          \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;   \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;   \n"
        "  mov.b32 %0, {b0, 0, 0, 0};                \n"
        "  mov.b32 %1, {b1, 0, 0, 0};               }\n"
        : "=r"(r0), "=r"(r1)
        : "f"(y0 * inv_eff), "f"(y1 * inv_eff), "f"(y2 * inv_eff), "f"(y3 * inv_eff));
    out_b0 = static_cast<uint8_t>(r0);
    out_b1 = static_cast<uint8_t>(r1);
}

__device__ __forceinline__ float g4c_ldcg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int32_t g4c_ld_acq_s32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int32_t g4c_atom_rel_add_s32(int32_t* p, int32_t v) {
    int32_t old;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void g4c_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void g4c_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void g4c_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// ============================================================================
// Stage 6C / 6F-2 Custom SM120 Zero-BF16 CollectiveEpilogue (supports 128x128 & 256x128!):
//   - CTA computes [CTA_M, 128] with 32-col interleaved [gate 0..31, up 0..31, gate 32..63, up 32..63]
//   - Every consumer thread holds paired (gate, up) in its OWN registers -> 0 SHFL, 0 SMEM for GEGLU!
//   - 4-thread Quad computes 16-elem NVFP4 amax via 2x __shfl_xor_sync -> 0 inter-warp sync!
//   - Processes 128 rows at a time in 4,608 B SMEM -> Coop_256x128x128 gets FULL 3 TMA stages!
//   - Uses NamedBarrier::sync(256, EpilogueBarrier) -> Producer TMA warp NEVER stalls!
// ============================================================================
template <class CtaTileMNK_>
struct CollectiveEpilogueGegluNvfp4 {
    using CtaTileMNK = CtaTileMNK_;
    static constexpr int CTA_M = cute::size<0>(CtaTileMNK{});
    static constexpr int CTA_N = cute::size<1>(CtaTileMNK{});
    static constexpr int M_TILES_128 = CTA_M / 128; // 1 for 128x128, 2 for 256x128
    static_assert((CTA_M == 128 || CTA_M == 256) && CTA_N == 128, "Requires 128x128 or 256x128 CTA tile");

    using ElementC = void;
    using StrideC  = cute::Stride<int64_t, cute::_1, int64_t>;
    using ElementD = uint8_t;
    using StrideD  = cute::Stride<int64_t, cute::_1, int64_t>;
    using ThreadEpilogueOp = cutlass::epilogue::fusion::LinearCombination<uint8_t, float, void, float>;

    using LoadPipeline       = cutlass::PipelineAsync<1>;
    using LoadPipelineState  = cutlass::PipelineState<1>;
    using StorePipeline      = cutlass::PipelineTmaStore<1>;
    using StorePipelineState = cutlass::PipelineState<1>;

    static constexpr bool RequiresTransactionBytes = false;
    using PipelineStorage = typename LoadPipeline::SharedStorage;

    struct TensorStorage {
        alignas(128) uint8_t sm_q[128][32]; // 4,096 B
        alignas(128) uint8_t sm_sf[512];    //   512 B (1 exact 128x4 SF atom)
    };

    struct SharedStorage {
        TensorStorage tensors;
    };

    struct Arguments {
        uint8_t* ptr_D_q = nullptr;
        uint8_t* ptr_D_sf = nullptr;
        float alpha = 1.0f;
        float out_act_gs = 1.0f;
        int valid_M = 0;
    };

    using Params = Arguments;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
        return args;
    }

    template <class ProblemShape>
    static bool can_implement(ProblemShape const& problem_shape, Arguments const&) {
        auto [M, N, K, L] = cute::append<4>(problem_shape, 1);
        return (M % CTA_M == 0) && (N % CTA_N == 0);
    }

    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }

    template <class ProblemShape>
    static cutlass::Status initialize_workspace(
        ProblemShape const&, Arguments const&, void*, cudaStream_t, cutlass::CudaHostAdapter* = nullptr) {
        return cutlass::Status::kSuccess;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t get_load_pipe_increment(CtaTileMNK)  { return 1; }
    CUTLASS_HOST_DEVICE static constexpr uint32_t get_store_pipe_increment(CtaTileMNK) { return 1; }
    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const&) {}

    Params const& params;

    CUTLASS_DEVICE CollectiveEpilogueGegluNvfp4(Params const& p, TensorStorage&) : params(p) {}

    CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }

    template <class... Args>
    CUTLASS_DEVICE LoadPipelineState load(LoadPipeline&, LoadPipelineState s, Args&&...) {
        return s;
    }

    CUTLASS_DEVICE void load_tail(LoadPipeline&, LoadPipelineState) {}
    CUTLASS_DEVICE void store_tail(LoadPipeline&, LoadPipelineState, StorePipeline&, StorePipelineState) {}

    template <class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL, class AccEngine, class AccLayout, class TiledMma>
    CUTLASS_DEVICE cute::tuple<LoadPipelineState, StorePipelineState> store(
        LoadPipeline&, LoadPipelineState epi_load_state,
        StorePipeline&, StorePipelineState epi_store_state,
        ProblemShapeMNKL const& problem_shape_MNKL,
        TileShapeMNK const& blk_shape,
        TileCoordMNKL const& blk_coord,
        cute::Tensor<AccEngine, AccLayout> const& accumulators,
        TiledMma const& tiled_mma,
        int thread_idx,
        TensorStorage& smem_epi,
        int = 0)
    {
        auto thr_mma = tiled_mma.get_slice(thread_idx);
        auto cC   = cute::make_identity_tensor(cute::take<0, 2>(blk_shape));
        auto tCcC = thr_mma.partition_C(cC);

        const float alpha      = params.alpha;
        const float alpha_half = 0.5f * alpha;
        const float out_gs     = params.out_act_gs;
        const float inv_6gs    = g4c_rcp_approx(6.0f * out_gs);
        const int valid_M      = params.valid_M;
        const int tid_in_quad  = thread_idx & 3;
        const int m_base       = static_cast<int>(cute::get<0>(blk_coord)) * CTA_M;

        auto geglu_pair = [&](float g_raw, float u_raw) -> float {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            constexpr float kCoeff       = 0.044715f;
            float gx = g_raw * alpha;
            float inner = kSqrt2OverPi * fmaf(kCoeff * gx * gx, gx, gx);
            return (gx * (1.0f + g4c_tanh_approx(inner))) * (u_raw * alpha_half);
        };

        CUTLASS_PRAGMA_UNROLL
        for (int m_half = 0; m_half < M_TILES_128; ++m_half) {
            const int half_m_base = m_base + m_half * 128;

            CUTLASS_PRAGMA_UNROLL
            for (int mi_loc = 0; mi_loc < 2; ++mi_loc) {
                const int m_i = m_half * 2 + mi_loc;
                CUTLASS_PRAGMA_UNROLL
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    const int r_loc  = static_cast<int>(cute::get<0>(tCcC(r_sub * 2, m_i, 0))) - m_half * 128;
                    const bool r_val = (half_m_base + r_loc < valid_M);

                    CUTLASS_PRAGMA_UNROLL
                    for (int blk = 0; blk < 2; ++blk) {
                        const int g_n0 = blk * 4 + 0;
                        const int g_n1 = blk * 4 + 1;
                        const int u_n0 = blk * 4 + 2;
                        const int u_n1 = blk * 4 + 3;

                        const int c_out0 = static_cast<int>(cute::get<1>(tCcC(r_sub * 2, m_i, g_n0))) - blk * 32;
                        const int c_out1 = static_cast<int>(cute::get<1>(tCcC(r_sub * 2, m_i, g_n1))) - blk * 32;
                        const int kb_loc = c_out0 >> 4;

                        const float y0 = r_val ? geglu_pair(accumulators(r_sub * 2 + 0, m_i, g_n0), accumulators(r_sub * 2 + 0, m_i, u_n0)) : 0.0f;
                        const float y1 = r_val ? geglu_pair(accumulators(r_sub * 2 + 1, m_i, g_n0), accumulators(r_sub * 2 + 1, m_i, u_n0)) : 0.0f;
                        const float y2 = r_val ? geglu_pair(accumulators(r_sub * 2 + 0, m_i, g_n1), accumulators(r_sub * 2 + 0, m_i, u_n1)) : 0.0f;
                        const float y3 = r_val ? geglu_pair(accumulators(r_sub * 2 + 1, m_i, g_n1), accumulators(r_sub * 2 + 1, m_i, u_n1)) : 0.0f;

                        uint8_t b0, b1, sf_raw;
                        g4c_nvfp4_quant4_ptx(y0, y1, y2, y3, inv_6gs, out_gs, b0, b1, sf_raw);
                        smem_epi.sm_q[r_loc][c_out0 >> 1] = b0;
                        smem_epi.sm_q[r_loc][c_out1 >> 1] = b1;
                        if (tid_in_quad == 0) {
                            smem_epi.sm_sf[(r_loc & 31) * 16 + (r_loc >> 5) * 4 + kb_loc] = sf_raw;
                        }
                    }
                }
            }

            cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

            const int M_tot      = cute::size<0>(problem_shape_MNKL);
            const int N_out      = cute::size<1>(problem_shape_MNKL) >> 1;
            const int num_kb     = N_out >> 4;
            const int m_tile     = static_cast<int>(cute::get<0>(blk_coord));
            const int n_tile     = static_cast<int>(cute::get<1>(blk_coord));
            const int n_out_base = n_tile * 64;

            const int wr_row   = thread_idx >> 1;
            const int wr_col16 = (thread_idx & 1) * 16;
            if (half_m_base + wr_row < M_tot) {
                uint4 pk = *reinterpret_cast<const uint4*>(&smem_epi.sm_q[wr_row][wr_col16]);
                *reinterpret_cast<uint4*>(
                    params.ptr_D_q + static_cast<size_t>(half_m_base + wr_row) * (N_out >> 1) + (n_out_base >> 1) + wr_col16
                ) = pk;
            }
            if (thread_idx < 128) {
                const size_t num_kt = static_cast<size_t>(num_kb >> 2);
                const size_t sf_base = (static_cast<size_t>(m_tile * M_TILES_128 + m_half) * num_kt + static_cast<size_t>(n_tile)) * 512ull;
                *reinterpret_cast<uint32_t*>(params.ptr_D_sf + sf_base + thread_idx * 4) =
                    *reinterpret_cast<const uint32_t*>(&smem_epi.sm_sf[thread_idx * 4]);
            }

            cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        }
        return {epi_load_state, epi_store_state};
    }
};

// ============================================================================
// Stage 6F-1 Custom SM120 Group-Cooperative 20-CTA Fused Epilogue on Coop_256x128x128:
//   down_proj + PostFFRMSNorm (full FP32!) + ResidualAdd(d_res) -> NVFP4 (dOut_q, dOut_sf)!
//   - Epilogue SMEM = 13,824 B -> keeps FULL 3 TMA stages on Coop_256x128x128!
//   - Hardware SM90_TMA_STORE_2D (32x128 BF16 & 32x64 NVFP4) + cp.async.cg prefetch of d_res!
//   - Deadlock-free by construction: StaticPersistentScheduler AlongN (swizzle=1),
//     sm_count = (real_sm_count / num_nt) * num_nt -> every wave launches exact full N-groups!
//   - Eliminates 40 MiB d_norm_ write/read + 42x k_postnorm_res_2560_to_quant launches!
// ============================================================================
template <class CtaTileMNK_>
struct CollectiveEpilogueDownPostNormRes256 {
    using CtaTileMNK = CtaTileMNK_;
    static constexpr int CTA_M = cute::size<0>(CtaTileMNK{});
    static constexpr int CTA_N = cute::size<1>(CtaTileMNK{});
    static_assert(CTA_M == 256 && CTA_N == 128, "Requires 256x128 CTA tile");

    using ElementC = void;
    using StrideC  = cute::Stride<int64_t, cute::_1, int64_t>;
    using ElementD = uint8_t;
    using StrideD  = cute::Stride<int64_t, cute::_1, int64_t>;
    using ThreadEpilogueOp = cutlass::epilogue::fusion::LinearCombination<uint8_t, float, void, float>;

    using LoadPipeline       = cutlass::PipelineAsync<1>;
    using LoadPipelineState  = cutlass::PipelineState<1>;
    using StorePipeline      = cutlass::PipelineTmaStore<1>;
    using StorePipelineState = cutlass::PipelineState<1>;

    static constexpr bool RequiresTransactionBytes = false;
    using PipelineStorage = typename LoadPipeline::SharedStorage;

    using TmaStoreX32 = decltype(cute::make_tma_copy(
        cute::SM90_TMA_STORE{},
        cute::make_tensor(static_cast<uint16_t*>(nullptr),
                          cute::make_layout(cute::make_shape(int(0), int(0)), cute::make_stride(int64_t(0), cute::_1{}))),
        cute::make_layout(cute::make_shape(cute::_32{}, cute::_128{}), cute::make_stride(cute::_128{}, cute::_1{}))));

    using TmaStoreQ32 = decltype(cute::make_tma_copy(
        cute::SM90_TMA_STORE{},
        cute::make_tensor(static_cast<uint8_t*>(nullptr),
                          cute::make_layout(cute::make_shape(int(0), int(0)), cute::make_stride(int64_t(0), cute::_1{}))),
        cute::make_layout(cute::make_shape(cute::_32{}, cute::_64{}), cute::make_stride(cute::_64{}, cute::_1{}))));

    struct TensorStorage {
        alignas(128) __nv_bfloat16 sm_x[32][128]; // 8,192 B
        alignas(128) uint8_t       sm_q[32][64];  // 2,048 B
        alignas(128) uint8_t       sm_sf[2048];   // 2,048 B (4 exact 128x4 SF atoms!)
        alignas(128) float         sm_ss[256];    // 1,024 B
        alignas(128) float         sm_w[128];     //   512 B
    };

    struct SharedStorage {
        TensorStorage tensors;
    };

    struct Arguments {
        __nv_bfloat16* ptr_res          = nullptr;
        const __nv_bfloat16* ptr_w_post = nullptr;
        uint8_t* ptr_D_q                = nullptr;
        uint8_t* ptr_D_sf               = nullptr;
        float*   ptr_row_ss             = nullptr;
        int32_t* ptr_group_done         = nullptr;
        float alpha                     = 1.0f;
        float eps                       = 1e-6f;
        float out_act_gs                = 1.0f;
        int valid_M                     = 0;
    };

    struct Params {
        TmaStoreX32 tma_x;
        TmaStoreQ32 tma_q;
        __nv_bfloat16* ptr_res;
        const __nv_bfloat16* ptr_w_post;
        uint8_t* ptr_D_sf;
        float*   ptr_row_ss;
        int32_t* ptr_group_done;
        float alpha;
        float eps;
        float out_act_gs;
        int valid_M;
    };

    template <class ProblemShape>
    static Params to_underlying_arguments(ProblemShape const& ps, Arguments const& args, void*) {
        auto [M, N, K, L] = cute::append<4>(ps, 1);
        int rows_x = (args.valid_M > 0 && args.valid_M < M) ? args.valid_M : M;
        auto mX = cute::make_tensor(
            reinterpret_cast<uint16_t*>(args.ptr_res),
            cute::make_layout(cute::make_shape(rows_x, N), cute::make_stride(static_cast<int64_t>(N), cute::_1{})));
        auto tma_x = cute::make_tma_copy(
            cute::SM90_TMA_STORE{}, mX,
            cute::make_layout(cute::make_shape(cute::_32{}, cute::_128{}), cute::make_stride(cute::_128{}, cute::_1{})));
        auto mQ = cute::make_tensor(
            args.ptr_D_q,
            cute::make_layout(cute::make_shape(M, N >> 1), cute::make_stride(static_cast<int64_t>(N >> 1), cute::_1{})));
        auto tma_q = cute::make_tma_copy(
            cute::SM90_TMA_STORE{}, mQ,
            cute::make_layout(cute::make_shape(cute::_32{}, cute::_64{}), cute::make_stride(cute::_64{}, cute::_1{})));
        return {tma_x, tma_q, args.ptr_res, args.ptr_w_post, args.ptr_D_sf, args.ptr_row_ss, args.ptr_group_done,
                args.alpha, args.eps, args.out_act_gs, args.valid_M};
    }

    template <class ProblemShape>
    static bool can_implement(ProblemShape const& ps, Arguments const&) {
        auto [M, N, K, L] = cute::append<4>(ps, 1);
        return (M % 256 == 0) && (N % 128 == 0);
    }

    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }

    template <class ProblemShape>
    static cutlass::Status initialize_workspace(
        ProblemShape const&, Arguments const&, void*, cudaStream_t, cutlass::CudaHostAdapter* = nullptr) {
        return cutlass::Status::kSuccess;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t get_load_pipe_increment(CtaTileMNK)  { return 1; }
    CUTLASS_HOST_DEVICE static constexpr uint32_t get_store_pipe_increment(CtaTileMNK) { return 1; }
    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& p) {
        cute::prefetch_tma_descriptor(p.tma_x.get_tma_descriptor());
        cute::prefetch_tma_descriptor(p.tma_q.get_tma_descriptor());
    }

    Params const& params;

    CUTLASS_DEVICE CollectiveEpilogueDownPostNormRes256(Params const& p, TensorStorage&) : params(p) {}
    CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }

    template <class... Args>
    CUTLASS_DEVICE LoadPipelineState load(LoadPipeline&, LoadPipelineState s, Args&&...) { return s; }

    CUTLASS_DEVICE void load_tail(LoadPipeline&, LoadPipelineState) {}
    CUTLASS_DEVICE void store_tail(LoadPipeline&, LoadPipelineState, StorePipeline&, StorePipelineState) {
        cute::tma_store_wait<0>();
    }

    template <class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL, class AccEngine, class AccLayout, class TiledMma>
    CUTLASS_DEVICE cute::tuple<LoadPipelineState, StorePipelineState> store(
        LoadPipeline&, LoadPipelineState epi_load_state,
        StorePipeline&, StorePipelineState epi_store_state,
        ProblemShapeMNKL const& problem_shape_MNKL,
        TileShapeMNK const& blk_shape,
        TileCoordMNKL const& blk_coord,
        cute::Tensor<AccEngine, AccLayout> const& accumulators,
        TiledMma const& tiled_mma,
        int thread_idx,
        TensorStorage& smem_epi,
        int = 0)
    {
        const int N_tot  = cute::size<1>(problem_shape_MNKL);
        const int num_nt = N_tot >> 7;
        const int num_kb = N_tot >> 4;
        const int m_tile = static_cast<int>(cute::get<0>(blk_coord));
        const int n_tile = static_cast<int>(cute::get<1>(blk_coord));
        const int m_base = m_tile * 256;
        const int n_base = n_tile * 128;

        auto thr_mma = tiled_mma.get_slice(thread_idx);
        auto cC   = cute::make_identity_tensor(cute::take<0, 2>(blk_shape));
        auto tCcC = thr_mma.partition_C(cC);

        const float alpha   = params.alpha;
        const float out_gs  = params.out_act_gs;
        const float inv_6gs = g4c_rcp_approx(6.0f * out_gs);
        const int valid_M   = params.valid_M;
        const int tid_in_quad = thread_idx & 3;

        if (thread_idx == 0) cute::tma_store_wait<0>();
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        if (thread_idx < 128) {
            smem_epi.sm_w[thread_idx] = __bfloat162float(params.ptr_w_post[n_base + thread_idx]);
        }

        // Prefetch first 32 rows of d_res[0..31] DURING sum_sq reduction + 20-CTA group barrier!
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
            int idx = k * 256 + thread_idx;
            int sr = idx >> 4, sc8 = (idx & 15) * 8;
            int gr = m_base + sr;
            if (gr < valid_M) {
                g4c_cp_async_cg_16(&smem_epi.sm_x[sr][sc8],
                                   params.ptr_res + static_cast<size_t>(gr) * N_tot + n_base + sc8);
            }
        }
        g4c_cp_async_commit();

        // Step 1: Full-FP32 partial sum_sq across all 256 rows -> L2 atomicAdd
        CUTLASS_PRAGMA_UNROLL
        for (int m_i = 0; m_i < 4; ++m_i) {
            CUTLASS_PRAGMA_UNROLL
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                float ss = 0.0f;
                CUTLASS_PRAGMA_UNROLL
                for (int n_i = 0; n_i < 8; ++n_i) {
                    float v0 = accumulators(r_sub * 2 + 0, m_i, n_i) * alpha;
                    float v1 = accumulators(r_sub * 2 + 1, m_i, n_i) * alpha;
                    ss += v0 * v0 + v1 * v1;
                }
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                if (tid_in_quad == 0) {
                    int r_loc = static_cast<int>(cute::get<0>(tCcC(r_sub * 2, m_i, 0)));
                    if (m_base + r_loc < valid_M) {
                        atomicAdd(params.ptr_row_ss + m_base + r_loc, ss);
                    }
                }
            }
        }
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        // Step 2: 20-CTA group barrier via GPU-scope release/acquire!
        if (thread_idx == 0) {
            __threadfence();
            g4c_atom_rel_add_s32(params.ptr_group_done + m_tile, 1);
            while (g4c_ld_acq_s32(params.ptr_group_done + m_tile) < num_nt) {}
        }
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        {
            float tot_ss = (m_base + thread_idx < valid_M)
                ? g4c_ldcg_f32(params.ptr_row_ss + m_base + thread_idx)
                : 0.0f;
            smem_epi.sm_ss[thread_idx] = g4c_rsqrt_approx_ftz(tot_ss * (1.0f / static_cast<float>(N_tot)) + params.eps);
        }
        g4c_cp_async_wait0();
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        // Step 3: 4 x 2 passes with hardware SM90_TMA_STORE_2D!
        // Stage 6G Round-2 SASS fix: `#pragma unroll 1` on sub32 halves code size (121 KiB -> ~65 KiB L1 I-Cache fit!)
        // without hurting register indexing of `accumulators(..., m_i, n_i)` (independent of sub32)!
        CUTLASS_PRAGMA_UNROLL
        for (int m_i = 0; m_i < 4; ++m_i) {
            #pragma unroll 1
            for (int sub32 = 0; sub32 < 2; ++sub32) {
                const int row_off = m_i * 64 + sub32 * 32;
                if (!(m_i == 0 && sub32 == 0)) {
                    if (thread_idx == 0) cute::tma_store_wait<0>();
                    cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                    CUTLASS_PRAGMA_UNROLL
                    for (int k = 0; k < 2; ++k) {
                        int idx = k * 256 + thread_idx;
                        int sr = idx >> 4, sc8 = (idx & 15) * 8;
                        int gr = m_base + row_off + sr;
                        if (gr < valid_M) {
                            g4c_cp_async_cg_16(&smem_epi.sm_x[sr][sc8],
                                               params.ptr_res + static_cast<size_t>(gr) * N_tot + n_base + sc8);
                        }
                    }
                    g4c_cp_async_commit();
                    g4c_cp_async_wait0();
                    cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                }

                // Warp-uniform band check: warps 0,1,4,5 own rows [0..31]; warps 2,3,6,7 own rows [32..63]
                const int r_loc0 = static_cast<int>(cute::get<0>(tCcC(0, m_i, 0)));
                if (r_loc0 >= row_off && r_loc0 < row_off + 32) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int r_loc  = static_cast<int>(cute::get<0>(tCcC(r_sub * 2, m_i, 0)));
                        const int sr     = r_loc - row_off;
                        const bool r_val = (m_base + r_loc < valid_M);
                        const float sc_a = alpha * smem_epi.sm_ss[r_loc];

                        CUTLASS_PRAGMA_UNROLL
                        for (int blk = 0; blk < 4; ++blk) {
                            const int n0 = blk * 2, n1 = blk * 2 + 1;
                            const int c0 = static_cast<int>(cute::get<1>(tCcC(r_sub * 2, m_i, n0)));
                            const int c1 = static_cast<int>(cute::get<1>(tCcC(r_sub * 2, m_i, n1)));
                            const int kb_loc = c0 >> 4;
                            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                            if (r_val) {
                                __nv_bfloat162 rx0 = *reinterpret_cast<const __nv_bfloat162*>(&smem_epi.sm_x[sr][c0]);
                                __nv_bfloat162 rx1 = *reinterpret_cast<const __nv_bfloat162*>(&smem_epi.sm_x[sr][c1]);
                                rx0 = __hadd2(rx0, __floats2bfloat162_rn(
                                    accumulators(r_sub * 2 + 0, m_i, n0) * sc_a * smem_epi.sm_w[c0 + 0],
                                    accumulators(r_sub * 2 + 1, m_i, n0) * sc_a * smem_epi.sm_w[c0 + 1]));
                                rx1 = __hadd2(rx1, __floats2bfloat162_rn(
                                    accumulators(r_sub * 2 + 0, m_i, n1) * sc_a * smem_epi.sm_w[c1 + 0],
                                    accumulators(r_sub * 2 + 1, m_i, n1) * sc_a * smem_epi.sm_w[c1 + 1]));
                                *reinterpret_cast<__nv_bfloat162*>(&smem_epi.sm_x[sr][c0]) = rx0;
                                *reinterpret_cast<__nv_bfloat162*>(&smem_epi.sm_x[sr][c1]) = rx1;
                                float2 f0 = __bfloat1622float2(rx0), f1 = __bfloat1622float2(rx1);
                                y0 = f0.x; y1 = f0.y; y2 = f1.x; y3 = f1.y;
                            }

                            uint8_t b0, b1, sf_raw;
                            g4c_nvfp4_quant4_ptx(y0, y1, y2, y3, inv_6gs, out_gs, b0, b1, sf_raw);
                            smem_epi.sm_q[sr][c0 >> 1] = b0;
                            smem_epi.sm_q[sr][c1 >> 1] = b1;
                            if (tid_in_quad == 0) {
                                int mh = r_loc >> 7;
                                int rr = r_loc & 127;
                                smem_epi.sm_sf[(mh * 2 + (kb_loc >> 2)) * 512 + (rr & 31) * 16 + (rr >> 5) * 4 + (kb_loc & 3)] = sf_raw;
                            }
                        }
                    }
                }
                cute::tma_store_fence();
                cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                if (thread_idx == 0) {
                    cute::SM90_TMA_STORE_2D::copy(params.tma_x.get_tma_descriptor(), &smem_epi.sm_x[0][0], n_base, m_base + row_off);
                    cute::SM90_TMA_STORE_2D::copy(params.tma_q.get_tma_descriptor(), &smem_epi.sm_q[0][0], n_base >> 1, m_base + row_off);
                    cute::tma_store_arrive();
                }
            }
        }

        // Flush 4 exact 128x4 SF atoms = 2,048 B (2 uint32 per thread while last TMA Store drains in background!)
        CUTLASS_PRAGMA_UNROLL
        for (int mh = 0; mh < 2; ++mh) {
            const int kt_loc = thread_idx >> 7;
            const int off4   = (thread_idx & 127) * 4;
            const size_t sf_base = (static_cast<size_t>(m_tile * 2 + mh) * (num_kb >> 2) + static_cast<size_t>(n_tile * 2 + kt_loc)) * 512ull;
            *reinterpret_cast<uint32_t*>(params.ptr_D_sf + sf_base + off4) =
                *reinterpret_cast<const uint32_t*>(&smem_epi.sm_sf[(mh * 2 + kt_loc) * 512 + off4]);
        }
        return {epi_load_state, epi_store_state};
    }
};

// ============================================================================
// Stage 6G-1 Custom SM120 1-Barrier Group-Cooperative Epilogue on Coop_256x128x128:
//   o_proj + PostAttnRMSNorm (full FP32!) + ResidualAdd(d_res) + PreFF row_ss2!
//   - Epilogue SMEM = 9,728 B -> keeps FULL 3 TMA stages on Coop_256x128x128 (94,208 B <= 99 KiB)!
//   - Zero register bloat (16 B stack matching FusedDown256), followed by zero-sync k_prenorm_given_ss2!
//   - Eliminates 40 MiB d_norm_ write/read per layer (-3.36 GB/Prefill chunk at M=8192)!
// ============================================================================
template <class CtaTileMNK_>
struct CollectiveEpilogueOProj1Bar256 {
    using CtaTileMNK = CtaTileMNK_;
    static constexpr int CTA_M = cute::size<0>(CtaTileMNK{});
    static constexpr int CTA_N = cute::size<1>(CtaTileMNK{});
    static_assert(CTA_M == 256 && CTA_N == 128, "Requires 256x128 CTA tile");

    using ElementC = void;
    using StrideC  = cute::Stride<int64_t, cute::_1, int64_t>;
    using ElementD = uint8_t;
    using StrideD  = cute::Stride<int64_t, cute::_1, int64_t>;
    using ThreadEpilogueOp = cutlass::epilogue::fusion::LinearCombination<uint8_t, float, void, float>;

    using LoadPipeline       = cutlass::PipelineAsync<1>;
    using LoadPipelineState  = cutlass::PipelineState<1>;
    using StorePipeline      = cutlass::PipelineTmaStore<1>;
    using StorePipelineState = cutlass::PipelineState<1>;

    static constexpr bool RequiresTransactionBytes = false;
    using PipelineStorage = typename LoadPipeline::SharedStorage;

    using TmaStoreX32 = decltype(cute::make_tma_copy(
        cute::SM90_TMA_STORE{},
        cute::make_tensor(static_cast<uint16_t*>(nullptr),
                          cute::make_layout(cute::make_shape(int(0), int(0)), cute::make_stride(int64_t(0), cute::_1{}))),
        cute::make_layout(cute::make_shape(cute::_32{}, cute::_128{}), cute::make_stride(cute::_128{}, cute::_1{}))));

    struct TensorStorage {
        alignas(128) __nv_bfloat16 sm_x[32][128]; // 8,192 B
        alignas(128) float         sm_ss[256];    // 1,024 B
        alignas(128) float         sm_w[128];     //   512 B
    };

    struct SharedStorage {
        TensorStorage tensors;
    };

    struct Arguments {
        __nv_bfloat16* ptr_res          = nullptr;
        const __nv_bfloat16* ptr_w_post = nullptr;
        float*   ptr_row_ss1            = nullptr;
        float*   ptr_row_ss2            = nullptr;
        int32_t* ptr_group_done         = nullptr;
        float alpha                     = 1.0f;
        float eps                       = 1e-6f;
        int valid_M                     = 0;
    };

    struct Params {
        TmaStoreX32 tma_x;
        __nv_bfloat16* ptr_res;
        const __nv_bfloat16* ptr_w_post;
        float*   ptr_row_ss1;
        float*   ptr_row_ss2;
        int32_t* ptr_group_done;
        float alpha;
        float eps;
        int valid_M;
    };

    template <class ProblemShape>
    static Params to_underlying_arguments(ProblemShape const& ps, Arguments const& args, void*) {
        auto [M, N, K, L] = cute::append<4>(ps, 1);
        int rows_x = (args.valid_M > 0 && args.valid_M < M) ? args.valid_M : M;
        auto mX = cute::make_tensor(
            reinterpret_cast<uint16_t*>(args.ptr_res),
            cute::make_layout(cute::make_shape(rows_x, N), cute::make_stride(static_cast<int64_t>(N), cute::_1{})));
        auto tma_x = cute::make_tma_copy(
            cute::SM90_TMA_STORE{}, mX,
            cute::make_layout(cute::make_shape(cute::_32{}, cute::_128{}), cute::make_stride(cute::_128{}, cute::_1{})));
        return {tma_x, args.ptr_res, args.ptr_w_post, args.ptr_row_ss1, args.ptr_row_ss2, args.ptr_group_done,
                args.alpha, args.eps, args.valid_M};
    }

    template <class ProblemShape>
    static bool can_implement(ProblemShape const& ps, Arguments const&) {
        auto [M, N, K, L] = cute::append<4>(ps, 1);
        return (M % 256 == 0) && (N % 128 == 0);
    }

    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }

    template <class ProblemShape>
    static cutlass::Status initialize_workspace(
        ProblemShape const&, Arguments const&, void*, cudaStream_t, cutlass::CudaHostAdapter* = nullptr) {
        return cutlass::Status::kSuccess;
    }

    CUTLASS_HOST_DEVICE static constexpr uint32_t get_load_pipe_increment(CtaTileMNK)  { return 1; }
    CUTLASS_HOST_DEVICE static constexpr uint32_t get_store_pipe_increment(CtaTileMNK) { return 1; }
    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& p) {
        cute::prefetch_tma_descriptor(p.tma_x.get_tma_descriptor());
    }

    Params const& params;

    CUTLASS_DEVICE CollectiveEpilogueOProj1Bar256(Params const& p, TensorStorage&) : params(p) {}
    CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }

    template <class... Args>
    CUTLASS_DEVICE LoadPipelineState load(LoadPipeline&, LoadPipelineState s, Args&&...) { return s; }

    CUTLASS_DEVICE void load_tail(LoadPipeline&, LoadPipelineState) {}
    CUTLASS_DEVICE void store_tail(LoadPipeline&, LoadPipelineState, StorePipeline&, StorePipelineState) {
        cute::tma_store_wait<0>();
    }

    template <class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL, class AccEngine, class AccLayout, class TiledMma>
    CUTLASS_DEVICE cute::tuple<LoadPipelineState, StorePipelineState> store(
        LoadPipeline&, LoadPipelineState epi_load_state,
        StorePipeline&, StorePipelineState epi_store_state,
        ProblemShapeMNKL const& problem_shape_MNKL,
        TileShapeMNK const& blk_shape,
        TileCoordMNKL const& blk_coord,
        cute::Tensor<AccEngine, AccLayout> const& accumulators,
        TiledMma const& tiled_mma,
        int thread_idx,
        TensorStorage& smem_epi,
        int = 0)
    {
        const int N_tot  = cute::size<1>(problem_shape_MNKL);
        const int num_nt = N_tot >> 7;
        const int m_tile = static_cast<int>(cute::get<0>(blk_coord));
        const int n_tile = static_cast<int>(cute::get<1>(blk_coord));
        const int m_base = m_tile * 256;
        const int n_base = n_tile * 128;

        auto thr_mma = tiled_mma.get_slice(thread_idx);
        auto cC   = cute::make_identity_tensor(cute::take<0, 2>(blk_shape));
        auto tCcC = thr_mma.partition_C(cC);

        const float alpha     = params.alpha;
        const int valid_M     = params.valid_M;
        const int tid_in_quad = thread_idx & 3;

        if (thread_idx == 0) cute::tma_store_wait<0>();
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        if (thread_idx < 128) {
            smem_epi.sm_w[thread_idx] = __bfloat162float(params.ptr_w_post[n_base + thread_idx]);
        }

        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
            int idx = k * 256 + thread_idx;
            int sr = idx >> 4, sc8 = (idx & 15) * 8;
            int gr = m_base + sr;
            if (gr < valid_M) {
                g4c_cp_async_cg_16(&smem_epi.sm_x[sr][sc8],
                                   params.ptr_res + static_cast<size_t>(gr) * N_tot + n_base + sc8);
            }
        }
        g4c_cp_async_commit();

        CUTLASS_PRAGMA_UNROLL
        for (int m_i = 0; m_i < 4; ++m_i) {
            CUTLASS_PRAGMA_UNROLL
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                float ss = 0.0f;
                CUTLASS_PRAGMA_UNROLL
                for (int n_i = 0; n_i < 8; ++n_i) {
                    float v0 = accumulators(r_sub * 2 + 0, m_i, n_i) * alpha;
                    float v1 = accumulators(r_sub * 2 + 1, m_i, n_i) * alpha;
                    ss += v0 * v0 + v1 * v1;
                }
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                if (tid_in_quad == 0) {
                    int r_loc = static_cast<int>(cute::get<0>(tCcC(r_sub * 2, m_i, 0)));
                    if (m_base + r_loc < valid_M) {
                        atomicAdd(params.ptr_row_ss1 + m_base + r_loc, ss);
                    }
                }
            }
        }
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        if (thread_idx == 0) {
            __threadfence();
            g4c_atom_rel_add_s32(params.ptr_group_done + m_tile, 1);
            while (g4c_ld_acq_s32(params.ptr_group_done + m_tile) < num_nt) {}
        }
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        {
            float tot_ss = (m_base + thread_idx < valid_M)
                ? g4c_ldcg_f32(params.ptr_row_ss1 + m_base + thread_idx)
                : 0.0f;
            smem_epi.sm_ss[thread_idx] = g4c_rsqrt_approx_ftz(tot_ss * (1.0f / static_cast<float>(N_tot)) + params.eps);
        }
        g4c_cp_async_wait0();
        cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        // Stage 6G Round-2 SASS fix: `#pragma unroll 1` on sub32 + hoist `if (r_val)` outside `n_i` loop!
        // Cuts OProj_256 from 5,032 -> ~2,600 insns (-48%!) and eliminates 112 redundant BRAs!
        CUTLASS_PRAGMA_UNROLL
        for (int m_i = 0; m_i < 4; ++m_i) {
            #pragma unroll 1
            for (int sub32 = 0; sub32 < 2; ++sub32) {
                const int row_off = m_i * 64 + sub32 * 32;
                if (!(m_i == 0 && sub32 == 0)) {
                    if (thread_idx == 0) cute::tma_store_wait<0>();
                    cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                    CUTLASS_PRAGMA_UNROLL
                    for (int k = 0; k < 2; ++k) {
                        int idx = k * 256 + thread_idx;
                        int sr = idx >> 4, sc8 = (idx & 15) * 8;
                        int gr = m_base + row_off + sr;
                        if (gr < valid_M) {
                            g4c_cp_async_cg_16(&smem_epi.sm_x[sr][sc8],
                                               params.ptr_res + static_cast<size_t>(gr) * N_tot + n_base + sc8);
                        }
                    }
                    g4c_cp_async_commit();
                    g4c_cp_async_wait0();
                    cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                }

                const int r_loc0 = static_cast<int>(cute::get<0>(tCcC(0, m_i, 0)));
                if (r_loc0 >= row_off && r_loc0 < row_off + 32) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int r_loc  = static_cast<int>(cute::get<0>(tCcC(r_sub * 2, m_i, 0)));
                        const int sr     = r_loc - row_off;
                        const bool r_val = (m_base + r_loc < valid_M);
                        const float sc_a = alpha * smem_epi.sm_ss[r_loc];
                        float ss2 = 0.0f;

                        if (r_val) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int n_i = 0; n_i < 8; ++n_i) {
                                const int c = static_cast<int>(cute::get<1>(tCcC(r_sub * 2, m_i, n_i)));
                                __nv_bfloat162 rx = *reinterpret_cast<const __nv_bfloat162*>(&smem_epi.sm_x[sr][c]);
                                rx = __hadd2(rx, __floats2bfloat162_rn(
                                    accumulators(r_sub * 2 + 0, m_i, n_i) * sc_a * smem_epi.sm_w[c + 0],
                                    accumulators(r_sub * 2 + 1, m_i, n_i) * sc_a * smem_epi.sm_w[c + 1]));
                                *reinterpret_cast<__nv_bfloat162*>(&smem_epi.sm_x[sr][c]) = rx;
                                float2 f = __bfloat1622float2(rx);
                                ss2 += f.x * f.x + f.y * f.y;
                            }
                        }
                        ss2 += __shfl_xor_sync(0xffffffffu, ss2, 1);
                        ss2 += __shfl_xor_sync(0xffffffffu, ss2, 2);
                        if (tid_in_quad == 0 && r_val) {
                            atomicAdd(params.ptr_row_ss2 + m_base + r_loc, ss2);
                        }
                    }
                }
                cute::tma_store_fence();
                cutlass::arch::NamedBarrier::sync(256, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                if (thread_idx == 0) {
                    cute::SM90_TMA_STORE_2D::copy(params.tma_x.get_tma_descriptor(), &smem_epi.sm_x[0][0], n_base, m_base + row_off);
                    cute::tma_store_arrive();
                }
            }
        }
        return {epi_load_state, epi_store_state};
    }
};

using ElemA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElemB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Clu1  = cute::Shape<cute::_1, cute::_1, cute::_1>;

// Stage 6F-2 Primary Champion (ALL M >= 256 && M % 256 == 0): Coop_256x128x128_Stat (3 stages, 0 ws!)
using CTA_256x128 = cute::Shape<cute::_256, cute::_128, cute::_128>;
using Epi_Geglu_256 = CollectiveEpilogueGegluNvfp4<CTA_256x128>;
using ML_Geglu_256  = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
    ElemA, cutlass::layout::RowMajor, 32,
    ElemB, cutlass::layout::ColumnMajor, 32,
    float, CTA_256x128, Clu1,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi_Geglu_256::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative
>::CollectiveOp;
using Gemm_Geglu_256_Stat = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, ML_Geglu_256, Epi_Geglu_256, cutlass::gemm::StaticPersistentScheduler>>;

// Fallback for odd M_aligned % 256 != 0 (e.g., M=128, 384, 640, 896): Coop_128x128x256_Stat (0 ws!)
using CTA_128x128x256 = cute::Shape<cute::_128, cute::_128, cute::_256>;
using Epi_Geglu_128   = CollectiveEpilogueGegluNvfp4<CTA_128x128x256>;
using ML_Geglu_128    = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
    ElemA, cutlass::layout::RowMajor, 32,
    ElemB, cutlass::layout::ColumnMajor, 32,
    float, CTA_128x128x256, Clu1,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi_Geglu_128::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative
>::CollectiveOp;
using Gemm_Geglu_128_Stat = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, ML_Geglu_128, Epi_Geglu_128, cutlass::gemm::StaticPersistentScheduler>>;

// Stage 6F-1 Champion: Coop_256x128x128_Stat Fused down_proj + PostFFRMSNorm + Res -> NVFP4 (3 stages, 0 ws!)
using Epi_Down_256 = CollectiveEpilogueDownPostNormRes256<CTA_256x128>;
using ML_Down_256  = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
    ElemA, cutlass::layout::RowMajor, 32,
    ElemB, cutlass::layout::ColumnMajor, 32,
    float, CTA_256x128, Clu1,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi_Down_256::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative
>::CollectiveOp;
using Gemm_Down_256_Stat = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, ML_Down_256, Epi_Down_256, cutlass::gemm::StaticPersistentScheduler>>;

// Stage 6G-1 Champion: Coop_256x128x128_Stat 1-Barrier Fused o_proj + PostAttnRMSNorm + Res + row_ss2 (3 stages, 0 ws!)
using Epi_OProj_256 = CollectiveEpilogueOProj1Bar256<CTA_256x128>;
using ML_OProj_256  = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
    ElemA, cutlass::layout::RowMajor, 32,
    ElemB, cutlass::layout::ColumnMajor, 32,
    float, CTA_256x128, Clu1,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi_OProj_256::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative
>::CollectiveOp;
using Gemm_OProj_256_Stat = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, ML_OProj_256, Epi_OProj_256, cutlass::gemm::StaticPersistentScheduler>>;

// Cache SM count per device (CUDA Graph capture safe — never calls cudaGetDeviceProperties on hot path!)
int cached_sm_count(int device_id) {
    static int sm_counts[16] = {0};
    int idx = (device_id >= 0 && device_id < 16) ? device_id : 0;
    if (sm_counts[idx] <= 0) {
        sm_counts[idx] = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(idx);
    }
    return sm_counts[idx];
}

template <typename GemmT>
void run_geglu_gemm(
    int device_id, int M, int valid_M, int N_gemm, int K,
    int sm_cnt, int swizzle, bool along_n,
    const uint8_t* dA_q, const uint8_t* dA_sf,
    const uint8_t* dB_q, const uint8_t* dB_sf,
    uint8_t* dOut_q, uint8_t* dOut_sf,
    float alpha, float out_act_gs,
    void* d_ws, size_t ws_bytes, cudaStream_t stream)
{
    using BlkCfg = typename GemmT::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    typename GemmT::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(M, N_gemm, K, 1);
    args.mainloop.ptr_A   = reinterpret_cast<cutlass::float_e2m1_t const*>(dA_q);
    args.mainloop.ptr_B   = reinterpret_cast<cutlass::float_e2m1_t const*>(dB_q);
    args.mainloop.ptr_SFA = reinterpret_cast<cutlass::float_ue4m3_t const*>(dA_sf);
    args.mainloop.ptr_SFB = reinterpret_cast<cutlass::float_ue4m3_t const*>(dB_sf);
    args.mainloop.dA = cutlass::make_cute_packed_stride(typename GemmT::GemmKernel::StrideA{}, {M, K, 1});
    args.mainloop.dB = cutlass::make_cute_packed_stride(typename GemmT::GemmKernel::StrideB{}, {N_gemm, K, 1});
    args.mainloop.layout_SFA = BlkCfg::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = BlkCfg::tile_atom_to_shape_SFB(args.problem_shape);
    args.epilogue.ptr_D_q    = dOut_q;
    args.epilogue.ptr_D_sf   = dOut_sf;
    args.epilogue.alpha      = alpha;
    args.epilogue.out_act_gs = out_act_gs;
    args.epilogue.valid_M    = valid_M;
    if constexpr (!std::is_const_v<decltype(args.scheduler.max_swizzle_size)>) {
        args.scheduler.max_swizzle_size = swizzle;
        args.scheduler.raster_order = along_n
            ? cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN
            : cutlass::gemm::kernel::detail::RasterOrderOptions::AlongM;
    }
    args.hw_info.device_id = device_id;
    args.hw_info.sm_count  = sm_cnt;
    args.hw_info.cluster_shape = dim3(1, 1, 1);
    args.hw_info.cluster_shape_fallback = dim3(1, 1, 1);

    GemmT gemm;
    size_t req_ws = gemm.get_workspace_size(args);
    if (req_ws > ws_bytes) {
        throw std::runtime_error("[g4_cutlass_geglu] workspace too small: need " + std::to_string(req_ws));
    }
    auto st = gemm.run(args, d_ws, stream);
    if (st != cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string("[g4_cutlass_geglu] run failed: ") + cutlass::cutlassGetStatusString(st));
    }
}

} // namespace

void g4_cutlass_fused_gate_up_geglu_nvfp4(
    int device_id,
    int M_aligned,
    int valid_M,
    int N_out,
    int K,
    const uint8_t* dA_q,
    const uint8_t* dA_sf,
    const uint8_t* dB_q,
    const uint8_t* dB_sf,
    uint8_t* dOut_q,
    uint8_t* dOut_sf,
    float alpha,
    float out_act_gs,
    void* d_workspace,
    size_t ws_bytes,
    cudaStream_t stream)
{
    const int N_gemm  = 2 * N_out;
    const int real_sm = cached_sm_count(device_id);
    // Stage 6F-2: Coop_256x128x128_Stat (AlongN, 0 ws!) dominates every M >= 256 (M % 256 == 0).
    // Pinning sm_count = N_tiles (160 on RTX 5090 for N_gemm=20480) gives exact 1 M-tile/wave L2 A-pinning!
    if (M_aligned >= 256 && (M_aligned % 256 == 0)) {
        const int n_tiles = N_gemm >> 7;
        int sm_use = real_sm;
        if (M_aligned >= 1024 && real_sm >= n_tiles && (real_sm - n_tiles) <= 32) {
            sm_use = n_tiles;
        } else if (M_aligned >= 1024 && (n_tiles % 80 == 0) && real_sm >= 80 && real_sm < 100) {
            sm_use = 80;
        }
        run_geglu_gemm<Gemm_Geglu_256_Stat>(
            device_id, M_aligned, valid_M, N_gemm, K, sm_use, 1, /*along_n=*/true,
            dA_q, dA_sf, dB_q, dB_sf, dOut_q, dOut_sf, alpha, out_act_gs,
            d_workspace, ws_bytes, stream);
    } else {
        run_geglu_gemm<Gemm_Geglu_128_Stat>(
            device_id, M_aligned, valid_M, N_gemm, K, real_sm, 4, /*along_n=*/false,
            dA_q, dA_sf, dB_q, dB_sf, dOut_q, dOut_sf, alpha, out_act_gs,
            d_workspace, ws_bytes, stream);
    }
}

bool g4_cutlass_can_fused_down_postnorm(int device_id, int N) {
    if ((N % 128) != 0 || N <= 0) return false;
    const int num_nt = N >> 7;
    return cached_sm_count(device_id) >= num_nt;
}

void g4_cutlass_fused_down_postnorm_res_nvfp4(
    int device_id,
    int M_aligned,
    int valid_M,
    int N,
    int K,
    const uint8_t* dA_q,
    const uint8_t* dA_sf,
    const uint8_t* dB_q,
    const uint8_t* dB_sf,
    __nv_bfloat16* d_res,
    const __nv_bfloat16* d_w_post,
    uint8_t* dOut_q,
    uint8_t* dOut_sf,
    float* d_row_ss,
    int32_t* d_group_done,
    float alpha,
    float eps,
    float out_act_gs,
    cudaStream_t stream)
{
    const int num_nt  = N >> 7;
    const int real_sm = cached_sm_count(device_id);
    const int sm_use  = (real_sm / num_nt) * num_nt; // Guaranteed exact multiple of num_nt -> deadlock-free!

    using BlkCfg = typename Gemm_Down_256_Stat::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    typename Gemm_Down_256_Stat::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(M_aligned, N, K, 1);
    args.mainloop.ptr_A   = reinterpret_cast<cutlass::float_e2m1_t const*>(dA_q);
    args.mainloop.ptr_B   = reinterpret_cast<cutlass::float_e2m1_t const*>(dB_q);
    args.mainloop.ptr_SFA = reinterpret_cast<cutlass::float_ue4m3_t const*>(dA_sf);
    args.mainloop.ptr_SFB = reinterpret_cast<cutlass::float_ue4m3_t const*>(dB_sf);
    args.mainloop.dA = cutlass::make_cute_packed_stride(typename Gemm_Down_256_Stat::GemmKernel::StrideA{}, {M_aligned, K, 1});
    args.mainloop.dB = cutlass::make_cute_packed_stride(typename Gemm_Down_256_Stat::GemmKernel::StrideB{}, {N, K, 1});
    args.mainloop.layout_SFA = BlkCfg::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = BlkCfg::tile_atom_to_shape_SFB(args.problem_shape);
    args.epilogue.ptr_res        = d_res;
    args.epilogue.ptr_w_post     = d_w_post;
    args.epilogue.ptr_D_q        = dOut_q;
    args.epilogue.ptr_D_sf       = dOut_sf;
    args.epilogue.ptr_row_ss     = d_row_ss;
    args.epilogue.ptr_group_done = d_group_done;
    args.epilogue.alpha          = alpha;
    args.epilogue.eps            = eps;
    args.epilogue.out_act_gs     = out_act_gs;
    args.epilogue.valid_M        = valid_M;
    args.scheduler.max_swizzle_size = 1;
    args.scheduler.raster_order     = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
    args.hw_info.device_id = device_id;
    args.hw_info.sm_count  = sm_use;
    args.hw_info.cluster_shape = dim3(1, 1, 1);
    args.hw_info.cluster_shape_fallback = dim3(1, 1, 1);

    Gemm_Down_256_Stat gemm;
    auto st = gemm.run(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string("[g4_cutlass_down] run failed: ") + cutlass::cutlassGetStatusString(st));
    }
}

void g4_cutlass_fused_oproj_postnorm_res_ss2(
    int device_id,
    int M_aligned,
    int valid_M,
    int N,
    int K,
    const uint8_t* dA_q,
    const uint8_t* dA_sf,
    const uint8_t* dB_q,
    const uint8_t* dB_sf,
    __nv_bfloat16* d_res,
    const __nv_bfloat16* d_w_post,
    float* d_row_ss1,
    float* d_row_ss2,
    int32_t* d_group_done,
    float alpha,
    float eps,
    cudaStream_t stream)
{
    const int num_nt  = N >> 7;
    const int real_sm = cached_sm_count(device_id);
    const int sm_use  = (real_sm / num_nt) * num_nt;

    using BlkCfg = typename Gemm_OProj_256_Stat::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    typename Gemm_OProj_256_Stat::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = cute::make_shape(M_aligned, N, K, 1);
    args.mainloop.ptr_A   = reinterpret_cast<cutlass::float_e2m1_t const*>(dA_q);
    args.mainloop.ptr_B   = reinterpret_cast<cutlass::float_e2m1_t const*>(dB_q);
    args.mainloop.ptr_SFA = reinterpret_cast<cutlass::float_ue4m3_t const*>(dA_sf);
    args.mainloop.ptr_SFB = reinterpret_cast<cutlass::float_ue4m3_t const*>(dB_sf);
    args.mainloop.dA = cutlass::make_cute_packed_stride(typename Gemm_OProj_256_Stat::GemmKernel::StrideA{}, {M_aligned, K, 1});
    args.mainloop.dB = cutlass::make_cute_packed_stride(typename Gemm_OProj_256_Stat::GemmKernel::StrideB{}, {N, K, 1});
    args.mainloop.layout_SFA = BlkCfg::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = BlkCfg::tile_atom_to_shape_SFB(args.problem_shape);
    args.epilogue.ptr_res        = d_res;
    args.epilogue.ptr_w_post     = d_w_post;
    args.epilogue.ptr_row_ss1    = d_row_ss1;
    args.epilogue.ptr_row_ss2    = d_row_ss2;
    args.epilogue.ptr_group_done = d_group_done;
    args.epilogue.alpha          = alpha;
    args.epilogue.eps            = eps;
    args.epilogue.valid_M        = valid_M;
    args.scheduler.max_swizzle_size = 1;
    args.scheduler.raster_order     = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
    args.hw_info.device_id = device_id;
    args.hw_info.sm_count  = sm_use;
    args.hw_info.cluster_shape = dim3(1, 1, 1);
    args.hw_info.cluster_shape_fallback = dim3(1, 1, 1);

    Gemm_OProj_256_Stat gemm;
    auto st = gemm.run(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string("[g4_cutlass_oproj] run failed: ") + cutlass::cutlassGetStatusString(st));
    }
}

} // namespace gemma4

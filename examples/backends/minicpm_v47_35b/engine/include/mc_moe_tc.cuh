#pragma once

#include "mc_common.hpp"
#include "mc_kernels.cuh"

namespace mc {

// ============================================================================
// SM120 Tensor Core W4A16 NVFP4 MoE Kernels V5 (Native FP16 Activations!)
//   - Zero BF16->FP16 ALU conversion overhead in inner K-loop (~837M fewer
//     ALU ops/step -> lower J/TF & higher throughput!)
//   - 100% CONTIGUOUS K-TILED NVFP4 + UE4M3 weight layout (zero sector overfetch!)
//   - 2-Stage cp.async.cg (16B) software pipelining for BOTH weights & scales
//   - Hardware __nv_cvt_fp4x2_to_halfraw2 & __nv_cvt_fp8x2_to_halfraw2
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void unpack_ue4m3x2_to_half2_pair(
    uint8_t s0, uint8_t s1, half2& sf0, half2& sf1
) {
    __nv_fp8x2_storage_t s01 = static_cast<__nv_fp8x2_storage_t>(
        static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8));
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(s01, __NV_E4M3);
    half2 h2 = *reinterpret_cast<const half2*>(&hr);
    sf0 = __low2half2(h2);
    sf1 = __high2half2(h2);
}

__device__ __forceinline__ uint32_t unpack_fp4x2_scaled_f16(uint8_t packed, half2 sf_h2) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    half2 hv = __hmul2(*reinterpret_cast<const half2*>(&hr), sf_h2);
    return *reinterpret_cast<const uint32_t*>(&hv);
}

// ============================================================================
// 1. SM120 Contiguous K-Tiled NVFP4 Fused Gate + Up + SwiGLU (Native FP16 I/O!)
//    Grid: (8, max_tiles), Block: 128 threads (4 warps, 16 N-rows/warp)
// ============================================================================
template <int TILE_M>
__global__ void k_moe_nvfp4_tc_gate_up_swiglu(
    const __half* __restrict__ x,                 // [T, 2048] native FP16!
    const uint8_t* __restrict__ w_fp4,            // [256, 8, 32, 2, 64, 32]
    const uint8_t* __restrict__ w_sf,             // [256, 8, 32, 2, 64,  4]
    const float* __restrict__ w_gs,               // [256]
    const MoeWorkTile* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_dev,
    const int32_t* __restrict__ sorted_tok,       // [T*8]
    __half* __restrict__ act_out                  // [T*8, 512] native FP16!
) {
    static_assert(TILE_M % 8 == 0 && TILE_M <= 64, "TILE_M must be 8, 16, 32, or 64");
    constexpr int M_CHUNKS = TILE_M / 8;
    constexpr int K = 2048;
    constexpr int INTER = 512;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 64;
    constexpr int NUM_K = K / TILE_K; // 32

    int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_dev) return;
    MoeWorkTile tile = tiles[tile_idx];
    int e = tile.expert_id;
    int m_len = tile.m_len;
    int active_m = (m_len + 7) & ~7;
    int nb = blockIdx.x;
    int n_block = nb * TILE_N;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    __shared__ int32_t sm_tok[TILE_M];
    if (threadIdx.x < m_len) {
        sm_tok[threadIdx.x] = sorted_tok[tile.m_start + threadIdx.x];
    }

    __shared__ __half sm_x[2][TILE_M][TILE_K + 8];
    __shared__ uint8_t sm_w[2][2][TILE_N][TILE_K / 2];   // 4096B contiguous/stage
    __shared__ uint8_t sm_sf[2][2][TILE_N][TILE_K / 16]; //  512B contiguous/stage

    int pad_vecs = (active_m - m_len) * (TILE_K / 8);
    for (int idx = threadIdx.x; idx < pad_vecs; idx += 128) {
        int m = m_len + (idx >> 3);
        int c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&sm_x[0][m][c8]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_x[1][m][c8]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float cg0[M_CHUNKS], cg1[M_CHUNKS], cg2[M_CHUNKS], cg3[M_CHUNKS];
    float cu0[M_CHUNKS], cu1[M_CHUNKS], cu2[M_CHUNKS], cu3[M_CHUNKS];
    #pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
        cg0[mc] = cg1[mc] = cg2[mc] = cg3[mc] = 0.0f;
        cu0[mc] = cu1[mc] = cu2[mc] = cu3[mc] = 0.0f;
    }

    const size_t blk_base_fp4 = ((size_t)e * 8 + nb) * (NUM_K * 4096ull);
    const size_t blk_base_sf  = ((size_t)e * 8 + nb) * (NUM_K * 512ull);
    const int x_vecs = m_len * (TILE_K / 8);

    auto issue_stage = [&](int s, int ki) {
        int k0 = ki * TILE_K;
        for (int idx = threadIdx.x; idx < x_vecs; idx += 128) {
            int m  = idx >> 3;
            int c8 = (idx & 7) << 3;
            cp_async_cg_16(&sm_x[s][m][c8], x + (size_t)sm_tok[m] * K + k0 + c8);
        }
        uint8_t* dst_w = &sm_w[s][0][0][0];
        const uint8_t* src_w = w_fp4 + blk_base_fp4 + (size_t)ki * 4096;
        cp_async_cg_16(dst_w + threadIdx.x * 16,         src_w + threadIdx.x * 16);
        cp_async_cg_16(dst_w + (threadIdx.x + 128) * 16, src_w + (threadIdx.x + 128) * 16);
        if (threadIdx.x < 32) {
            cp_async_cg_16(&sm_sf[s][0][0][0] + threadIdx.x * 16,
                           w_sf + blk_base_sf + (size_t)ki * 512 + threadIdx.x * 16);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;

    for (int ki = 0; ki < NUM_K; ++ki) {
        int cur = ki & 1;
        if (ki + 1 < NUM_K) {
            issue_stage(cur ^ 1, ki + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Single 32-bit LDS.32 scale load for all 4 kb blocks (4x fewer SMEM scale loads!)
        uint32_t sf_g_r0 = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][0][r0][0]);
        uint32_t sf_g_r1 = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][0][r1][0]);
        uint32_t sf_u_r0 = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][1][r0][0]);
        uint32_t sf_u_r1 = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][1][r1][0]);

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int kb_byte = kb * 8;
            int kb_elem = kb * 16;

            // Direct native FP16 fragment load (ZERO conversion ALU!)
            uint32_t b0[M_CHUNKS], b1[M_CHUNKS];
            #pragma unroll
            for (int mc = 0; mc < M_CHUNKS; ++mc) {
                if (mc * 8 < m_len) {
                    int m_row = mc * 8 + gid;
                    b0[mc] = *reinterpret_cast<const uint32_t*>(&sm_x[cur][m_row][kb_elem + tid * 2]);
                    b1[mc] = *reinterpret_cast<const uint32_t*>(&sm_x[cur][m_row][kb_elem + tid * 2 + 8]);
                }
            }

            {
                half2 sf0, sf1;
                unpack_ue4m3x2_to_half2_pair(
                    static_cast<uint8_t>((sf_g_r0 >> (kb * 8)) & 0xFFu),
                    static_cast<uint8_t>((sf_g_r1 >> (kb * 8)) & 0xFFu), sf0, sf1);
                uint32_t a0 = unpack_fp4x2_scaled_f16(sm_w[cur][0][r0][kb_byte + tid],     sf0);
                uint32_t a1 = unpack_fp4x2_scaled_f16(sm_w[cur][0][r1][kb_byte + tid],     sf1);
                uint32_t a2 = unpack_fp4x2_scaled_f16(sm_w[cur][0][r0][kb_byte + tid + 4], sf0);
                uint32_t a3 = unpack_fp4x2_scaled_f16(sm_w[cur][0][r1][kb_byte + tid + 4], sf1);
                #pragma unroll
                for (int mc = 0; mc < M_CHUNKS; ++mc) {
                    if (mc * 8 < m_len) {
                        mma_m16n8k16_f32_f16(cg0[mc], cg1[mc], cg2[mc], cg3[mc], a0, a1, a2, a3, b0[mc], b1[mc]);
                    }
                }
            }

            {
                half2 sf0, sf1;
                unpack_ue4m3x2_to_half2_pair(
                    static_cast<uint8_t>((sf_u_r0 >> (kb * 8)) & 0xFFu),
                    static_cast<uint8_t>((sf_u_r1 >> (kb * 8)) & 0xFFu), sf0, sf1);
                uint32_t a0 = unpack_fp4x2_scaled_f16(sm_w[cur][1][r0][kb_byte + tid],     sf0);
                uint32_t a1 = unpack_fp4x2_scaled_f16(sm_w[cur][1][r1][kb_byte + tid],     sf1);
                uint32_t a2 = unpack_fp4x2_scaled_f16(sm_w[cur][1][r0][kb_byte + tid + 4], sf0);
                uint32_t a3 = unpack_fp4x2_scaled_f16(sm_w[cur][1][r1][kb_byte + tid + 4], sf1);
                #pragma unroll
                for (int mc = 0; mc < M_CHUNKS; ++mc) {
                    if (mc * 8 < m_len) {
                        mma_m16n8k16_f32_f16(cu0[mc], cu1[mc], cu2[mc], cu3[mc], a0, a1, a2, a3, b0[mc], b1[mc]);
                    }
                }
            }
        }
        if (ki + 1 < NUM_K) __syncthreads();
    }

    float gs = w_gs[e];
    int n0 = n_block + warp * 16 + gid;
    int n1 = n0 + 8;

    auto clamp_h = [](float v) { return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f)); };
    #pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
        int m0 = mc * 8 + tid * 2;
        int m1 = m0 + 1;
        if (m0 < m_len) {
            act_out[(size_t)(tile.m_start + m0) * INTER + n0] = clamp_h(silu_f(cg0[mc] * gs) * (cu0[mc] * gs));
            act_out[(size_t)(tile.m_start + m0) * INTER + n1] = clamp_h(silu_f(cg2[mc] * gs) * (cu2[mc] * gs));
        }
        if (m1 < m_len) {
            act_out[(size_t)(tile.m_start + m1) * INTER + n0] = clamp_h(silu_f(cg1[mc] * gs) * (cu1[mc] * gs));
            act_out[(size_t)(tile.m_start + m1) * INTER + n1] = clamp_h(silu_f(cg3[mc] * gs) * (cu3[mc] * gs));
        }
    }
}

// ============================================================================
// 2. SM120 Contiguous K-Tiled NVFP4 Fused Down + Weighted Scatter-Add (Native FP16 In!)
//    Grid: (16, max_tiles), Block: 128 threads (4 warps, 32 N-rows/warp)
// ============================================================================
template <int TILE_M>
__global__ void k_moe_nvfp4_tc_down_scatter(
    const __half* __restrict__ act_in,            // [T*8, 512] native FP16!
    const uint8_t* __restrict__ w_fp4,            // [256, 16, 8, 128, 32]
    const uint8_t* __restrict__ w_sf,             // [256, 16, 8, 128,  4]
    const float* __restrict__ w_gs,               // [256]
    const MoeWorkTile* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_dev,
    const int32_t* __restrict__ sorted_tok,       // [T*8]
    const float* __restrict__ sorted_w,           // [T*8]
    float* __restrict__ moe_accum                 // [T, 2048]
) {
    static_assert(TILE_M % 8 == 0 && TILE_M <= 64, "TILE_M must be 8, 16, 32, or 64");
    constexpr int M_CHUNKS = TILE_M / 8;
    constexpr int K = 512;
    constexpr int N = 2048;
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 64;
    constexpr int NUM_K = K / TILE_K; // 8

    int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_dev) return;
    MoeWorkTile tile = tiles[tile_idx];
    int e = tile.expert_id;
    int m_len = tile.m_len;
    int active_m = (m_len + 7) & ~7;
    int nb = blockIdx.x;
    int n_block = nb * TILE_N;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    __shared__ int32_t sm_tok[TILE_M];
    __shared__ float   sm_rw[TILE_M];
    if (threadIdx.x < m_len) {
        sm_tok[threadIdx.x] = sorted_tok[tile.m_start + threadIdx.x];
        sm_rw[threadIdx.x]  = sorted_w[tile.m_start + threadIdx.x];
    }

    __shared__ __half sm_a[2][TILE_M][TILE_K + 8];
    __shared__ uint8_t sm_w[2][TILE_N][TILE_K / 2];   // 4096B contiguous/stage
    __shared__ uint8_t sm_sf[2][TILE_N][TILE_K / 16]; //  512B contiguous/stage

    int pad_vecs = (active_m - m_len) * (TILE_K / 8);
    for (int idx = threadIdx.x; idx < pad_vecs; idx += 128) {
        int m = m_len + (idx >> 3);
        int c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&sm_a[0][m][c8]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_a[1][m][c8]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float c0[2][M_CHUNKS], c1[2][M_CHUNKS], c2[2][M_CHUNKS], c3[2][M_CHUNKS];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int mc = 0; mc < M_CHUNKS; ++mc) {
            c0[nt][mc] = c1[nt][mc] = c2[nt][mc] = c3[nt][mc] = 0.0f;
        }
    }

    const size_t blk_base_fp4 = ((size_t)e * 16 + nb) * (NUM_K * 4096ull);
    const size_t blk_base_sf  = ((size_t)e * 16 + nb) * (NUM_K * 512ull);
    const int a_vecs = m_len * (TILE_K / 8);

    auto issue_stage = [&](int s, int ki) {
        int k0 = ki * TILE_K;
        for (int idx = threadIdx.x; idx < a_vecs; idx += 128) {
            int m  = idx >> 3;
            int c8 = (idx & 7) << 3;
            cp_async_cg_16(&sm_a[s][m][c8], act_in + (size_t)(tile.m_start + m) * K + k0 + c8);
        }
        uint8_t* dst_w = &sm_w[s][0][0];
        const uint8_t* src_w = w_fp4 + blk_base_fp4 + (size_t)ki * 4096;
        cp_async_cg_16(dst_w + threadIdx.x * 16,         src_w + threadIdx.x * 16);
        cp_async_cg_16(dst_w + (threadIdx.x + 128) * 16, src_w + (threadIdx.x + 128) * 16);
        if (threadIdx.x < 32) {
            cp_async_cg_16(&sm_sf[s][0][0] + threadIdx.x * 16,
                           w_sf + blk_base_sf + (size_t)ki * 512 + threadIdx.x * 16);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    for (int ki = 0; ki < NUM_K; ++ki) {
        int cur = ki & 1;
        if (ki + 1 < NUM_K) {
            issue_stage(cur ^ 1, ki + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Preload 4-byte scale factors via single LDS.32 per row (4x fewer SMEM loads!)
        uint32_t sf_d_r0[2], sf_d_r1[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int r0 = warp * 32 + nt * 16 + gid;
            sf_d_r0[nt] = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][r0][0]);
            sf_d_r1[nt] = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][r0 + 8][0]);
        }

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int kb_byte = kb * 8;
            int kb_elem = kb * 16;

            // Direct native FP16 fragment load (ZERO conversion ALU!)
            uint32_t b0[M_CHUNKS], b1[M_CHUNKS];
            #pragma unroll
            for (int mc = 0; mc < M_CHUNKS; ++mc) {
                if (mc * 8 < m_len) {
                    int m_row = mc * 8 + gid;
                    b0[mc] = *reinterpret_cast<const uint32_t*>(&sm_a[cur][m_row][kb_elem + tid * 2]);
                    b1[mc] = *reinterpret_cast<const uint32_t*>(&sm_a[cur][m_row][kb_elem + tid * 2 + 8]);
                }
            }

            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int r0 = warp * 32 + nt * 16 + gid;
                int r1 = r0 + 8;
                half2 sf0, sf1;
                unpack_ue4m3x2_to_half2_pair(
                    static_cast<uint8_t>((sf_d_r0[nt] >> (kb * 8)) & 0xFFu),
                    static_cast<uint8_t>((sf_d_r1[nt] >> (kb * 8)) & 0xFFu), sf0, sf1);
                uint32_t a0 = unpack_fp4x2_scaled_f16(sm_w[cur][r0][kb_byte + tid],     sf0);
                uint32_t a1 = unpack_fp4x2_scaled_f16(sm_w[cur][r1][kb_byte + tid],     sf1);
                uint32_t a2 = unpack_fp4x2_scaled_f16(sm_w[cur][r0][kb_byte + tid + 4], sf0);
                uint32_t a3 = unpack_fp4x2_scaled_f16(sm_w[cur][r1][kb_byte + tid + 4], sf1);

                #pragma unroll
                for (int mc = 0; mc < M_CHUNKS; ++mc) {
                    if (mc * 8 < m_len) {
                        mma_m16n8k16_f32_f16(
                            c0[nt][mc], c1[nt][mc], c2[nt][mc], c3[nt][mc],
                            a0, a1, a2, a3, b0[mc], b1[mc]);
                    }
                }
            }
        }
        if (ki + 1 < NUM_K) __syncthreads();
    }

    float gs = w_gs[e];

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int n0 = n_block + warp * 32 + nt * 16 + gid;
        int n1 = n0 + 8;
        #pragma unroll
        for (int mc = 0; mc < M_CHUNKS; ++mc) {
            int m0 = mc * 8 + tid * 2;
            int m1 = m0 + 1;
            if (m0 < m_len) {
                float sc = gs * sm_rw[m0];
                size_t base = (size_t)sm_tok[m0] * N;
                atomicAdd(&moe_accum[base + n0], c0[nt][mc] * sc);
                atomicAdd(&moe_accum[base + n1], c2[nt][mc] * sc);
            }
            if (m1 < m_len) {
                float sc = gs * sm_rw[m1];
                size_t base = (size_t)sm_tok[m1] * N;
                atomicAdd(&moe_accum[base + n0], c1[nt][mc] * sc);
                atomicAdd(&moe_accum[base + n1], c3[nt][mc] * sc);
            }
        }
    }
}

// ============================================================================
// V9 SM120 NATIVE HARDWARE W4A4 NVFP4 MoE KERNELS (1,676 TFLOPS m16n8k64!!)
//   - Uses mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//   - 4x higher peak TFLOPS vs W4A16 m16n8k16 (1,676T vs 419T!)
//   - ZERO software FP4/UE4M3 unpack ALU in inner K-loop!
//   - 3.6x smaller SMEM activation tiles (14.1 KiB @ TILE_M=64 -> 6 CTAs/SM!)
//   - Direct register-only NVFP4 SwiGLU output (eliminates 72% d_moe_act_ HBM!)
// ============================================================================
__device__ __forceinline__ void mma_nvfp4_m16n8k64_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t scale_a, uint32_t scale_b
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"
        ".row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)),
          "r"(scale_b), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)));
}

// 3. SM120 Native W4A4 NVFP4 Fused Gate + Up + SwiGLU -> Linear NVFP4 Output!
//    Grid: (8, max_tiles), Block: 128 threads (4 warps, 16 N-rows/warp = 1 exact NVFP4 block-16!)
template <int TILE_M>
__global__ void k_moe_nvfp4_w4a4_gate_up_swiglu(
    const uint8_t* __restrict__ x_fp4,            // [T, 1024] row-major E2M1
    const uint8_t* __restrict__ x_sf,             // [T,  128] row-major UE4M3 (gs = kNvfp4ActGs)
    const uint8_t* __restrict__ w_fp4,            // [256, 8, 32, 2, 64, 32]
    const uint8_t* __restrict__ w_sf,             // [256, 8, 32, 2, 64,  4]
    const float* __restrict__ w_gs,               // [256]
    const MoeWorkTile* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_dev,
    const int32_t* __restrict__ sorted_tok,       // [T*8]
    uint8_t* __restrict__ act_out_fp4,            // [T*8, 256] row-major E2M1
    uint8_t* __restrict__ act_out_sf              // [T*8,  32] row-major UE4M3 (gs = kNvfp4ActGs)
) {
    static_assert(TILE_M % 8 == 0 && TILE_M <= 64, "TILE_M must be 8, 16, 32, or 64");
    constexpr int M_CHUNKS = TILE_M / 8;
    constexpr int K_BYTES  = 1024;
    constexpr int K_SF     = 128;
    constexpr int TILE_N   = 64;
    constexpr int NUM_K    = 32; // 2048 / 64

    int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_dev) return;
    MoeWorkTile tile = tiles[tile_idx];
    int e     = tile.expert_id;
    int m_len = tile.m_len;
    int active_m = (m_len + 7) & ~7;
    int nb    = blockIdx.x;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    __shared__ int32_t sm_tok[TILE_M];
    if (threadIdx.x < m_len) {
        sm_tok[threadIdx.x] = sorted_tok[tile.m_start + threadIdx.x];
    }

    // Ultra-compact SMEM: only 14.1 KiB at TILE_M=64 (3.6x smaller x tile -> 6 CTAs/SM!)
    __shared__ alignas(16) uint8_t sm_x[2][TILE_M][32];       // 2*TILE_M*32 B
    __shared__ alignas(16) uint8_t sm_xsf[2][TILE_M][4];      // 2*TILE_M*4 B
    __shared__ alignas(16) uint8_t sm_w[2][2][TILE_N][32];    // 8,192 B
    __shared__ alignas(16) uint8_t sm_sf[2][2][TILE_N][4];    // 1,024 B

    for (int m = m_len + threadIdx.x; m < active_m; m += 128) {
        *reinterpret_cast<uint4*>(&sm_x[0][m][0])  = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_x[0][m][16]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_x[1][m][0])  = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_x[1][m][16]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint32_t*>(&sm_xsf[0][m][0]) = 0u;
        *reinterpret_cast<uint32_t*>(&sm_xsf[1][m][0]) = 0u;
    }
    __syncthreads();

    float cg0[M_CHUNKS], cg1[M_CHUNKS], cg2[M_CHUNKS], cg3[M_CHUNKS];
    float cu0[M_CHUNKS], cu1[M_CHUNKS], cu2[M_CHUNKS], cu3[M_CHUNKS];
    #pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
        cg0[mc] = cg1[mc] = cg2[mc] = cg3[mc] = 0.0f;
        cu0[mc] = cu1[mc] = cu2[mc] = cu3[mc] = 0.0f;
    }

    const size_t blk_base_fp4 = ((size_t)e * 8 + nb) * (NUM_K * 4096ull);
    const size_t blk_base_sf  = ((size_t)e * 8 + nb) * (NUM_K * 512ull);
    const int x_vecs = m_len * 2; // 32B / 16B = 2 uint4s per token!

    auto issue_stage = [&](int s, int ki) {
        int kb_off = ki * 32;
        int sf_off = ki * 4;
        for (int idx = threadIdx.x; idx < x_vecs; idx += 128) {
            int m   = idx >> 1;
            int c16 = (idx & 1) << 4;
            cp_async_cg_16(&sm_x[s][m][c16], x_fp4 + (size_t)sm_tok[m] * K_BYTES + kb_off + c16);
        }
        if (threadIdx.x < m_len) {
            *reinterpret_cast<uint32_t*>(&sm_xsf[s][threadIdx.x][0]) =
                *reinterpret_cast<const uint32_t*>(x_sf + (size_t)sm_tok[threadIdx.x] * K_SF + sf_off);
        }
        uint8_t* dst_w = &sm_w[s][0][0][0];
        const uint8_t* src_w = w_fp4 + blk_base_fp4 + (size_t)ki * 4096;
        cp_async_cg_16(dst_w + threadIdx.x * 16,         src_w + threadIdx.x * 16);
        cp_async_cg_16(dst_w + (threadIdx.x + 128) * 16, src_w + (threadIdx.x + 128) * 16);
        if (threadIdx.x < 32) {
            cp_async_cg_16(&sm_sf[s][0][0][0] + threadIdx.x * 16,
                           w_sf + blk_base_sf + (size_t)ki * 512 + threadIdx.x * 16);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    const int sf_row_a = warp * 16 + gid + (lane & 1) * 8;

    for (int ki = 0; ki < NUM_K; ++ki) {
        int cur = ki & 1;
        if (ki + 1 < NUM_K) {
            issue_stage(cur ^ 1, ki + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // V11 Register-Slimmed K=64 native NVFP4 hardware MMA (1,676 TFLOPS, eliminates b0/b1/sb[8] -> higher occupancy!)
        uint32_t ag0 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][0][r0][tid * 4]);
        uint32_t ag1 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][0][r1][tid * 4]);
        uint32_t ag2 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][0][r0][16 + tid * 4]);
        uint32_t ag3 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][0][r1][16 + tid * 4]);
        uint32_t sag = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][0][sf_row_a][0]);

        uint32_t au0 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][1][r0][tid * 4]);
        uint32_t au1 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][1][r1][tid * 4]);
        uint32_t au2 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][1][r0][16 + tid * 4]);
        uint32_t au3 = *reinterpret_cast<const uint32_t*>(&sm_w[cur][1][r1][16 + tid * 4]);
        uint32_t sau = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][1][sf_row_a][0]);

        #pragma unroll
        for (int mc = 0; mc < M_CHUNKS; ++mc) {
            if (mc * 8 < m_len) {
                int m_row = mc * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[cur][m_row][tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[cur][m_row][16 + tid * 4]);
                uint32_t sb = *reinterpret_cast<const uint32_t*>(&sm_xsf[cur][m_row][0]);
                mma_nvfp4_m16n8k64_f32(cg0[mc], cg1[mc], cg2[mc], cg3[mc], ag0, ag1, ag2, ag3, b0, b1, sag, sb);
                mma_nvfp4_m16n8k64_f32(cu0[mc], cu1[mc], cu2[mc], cu3[mc], au0, au1, au2, au3, b0, b1, sau, sb);
            }
        }
        if (ki + 1 < NUM_K) __syncthreads();
    }

    // Register-only SwiGLU + block-16 NVFP4 quantization (8 gid lanes = 16 channels = 1 exact block!)
    const float gs = w_gs[e] * kNvfp4ActGs;
    const int blk_idx = nb * 4 + warp;      // 0..31 along INTER=512
    const int byte_base = blk_idx * 8;      // 0..248 along 256 bytes/row

    auto quant_store_m = [&](int m_loc, float g_lo, float u_lo, float g_hi, float u_hi) {
        float y_lo = silu_f(g_lo * gs) * (u_lo * gs);
        float y_hi = silu_f(g_hi * gs) * (u_hi * gs);
        float am = fmaxf(fabsf(y_lo), fabsf(y_hi));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        uint8_t sf_raw = 0;
        float inv_eff = 0.0f;
        if (am > 1e-30f) {
            __nv_fp8_e4m3 sf8(fminf(am * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f));
            sf_raw = sf8.__x ? sf8.__x : 1;
            sf8.__x = sf_raw;
            inv_eff = 1.0f / (static_cast<float>(sf8) * kNvfp4ActGs);
        }
        float s_lo = y_lo * inv_eff;
        float s_hi = y_hi * inv_eff;
        float s_lo_n = __shfl_down_sync(0xffffffffu, s_lo, 4);
        float s_hi_n = __shfl_down_sync(0xffffffffu, s_hi, 4);
        if (m_loc < m_len) {
            const size_t row = static_cast<size_t>(tile.m_start + m_loc);
            if ((gid & 1) == 0) {
                act_out_fp4[row * 256 + byte_base + (gid >> 1)] =
                    __nv_cvt_float2_to_fp4x2(make_float2(s_lo, s_lo_n), __NV_E2M1, cudaRoundNearest);
                act_out_fp4[row * 256 + byte_base + 4 + (gid >> 1)] =
                    __nv_cvt_float2_to_fp4x2(make_float2(s_hi, s_hi_n), __NV_E2M1, cudaRoundNearest);
            }
            if (gid == 0) {
                act_out_sf[row * 32 + blk_idx] = sf_raw;
            }
        }
    };

    #pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
        if (mc * 8 < m_len) {
            quant_store_m(mc * 8 + tid * 2 + 0, cg0[mc], cu0[mc], cg2[mc], cu2[mc]);
            quant_store_m(mc * 8 + tid * 2 + 1, cg1[mc], cu1[mc], cg3[mc], cu3[mc]);
        }
    }
}

// 4. SM120 Native W4A4 NVFP4 Fused Down + Warp-Coalesced Weighted Scatter-Add (1,676 TFLOPS!)
//    - Stages each warp's 8x32 outputs into dead sm_w[8][33] (__syncwarp, 0 bank conflicts!)
//      so all 32 lanes hit 1 single 128B L2 cache line per token (4x fewer L2 atomic conflicts!)
//    - Optional AccumFp16=true uses SM120 hardware half2 atomicAdd (-50% atomics, -50% L2/HBM!)
//    Grid: (16, max_tiles), Block: 128 threads (4 warps, 32 N-rows/warp)
template <int TILE_M, bool AccumFp16 = false>
__global__ void k_moe_nvfp4_w4a4_down_scatter(
    const uint8_t* __restrict__ act_in_fp4,       // [T*8, 256] row-major E2M1
    const uint8_t* __restrict__ act_in_sf,        // [T*8,  32] row-major UE4M3 (gs = kNvfp4ActGs)
    const uint8_t* __restrict__ w_fp4,            // [256, 16, 8, 128, 32]
    const uint8_t* __restrict__ w_sf,             // [256, 16, 8, 128,  4]
    const float* __restrict__ w_gs,               // [256]
    const MoeWorkTile* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_dev,
    const int32_t* __restrict__ sorted_tok,       // [T*8]
    const float* __restrict__ sorted_w,           // [T*8]
    void* __restrict__ moe_accum_raw              // [T, 2048] FP32 or FP16 (__half)!
) {
    static_assert(TILE_M % 8 == 0 && TILE_M <= 64, "TILE_M must be 8, 16, 32, or 64");
    constexpr int M_CHUNKS = TILE_M / 8;
    constexpr int K_BYTES  = 256;
    constexpr int K_SF     = 32;
    constexpr int N        = 2048;
    constexpr int TILE_N   = 128;
    constexpr int NUM_K    = 8; // 512 / 64

    int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_dev) return;
    MoeWorkTile tile = tiles[tile_idx];
    int e     = tile.expert_id;
    int m_len = tile.m_len;
    int active_m = (m_len + 7) & ~7;
    int nb    = blockIdx.x;
    int n_block = nb * TILE_N;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    __shared__ int32_t sm_tok[TILE_M];
    __shared__ float   sm_rw[TILE_M];
    if (threadIdx.x < m_len) {
        sm_tok[threadIdx.x] = sorted_tok[tile.m_start + threadIdx.x];
        sm_rw[threadIdx.x]  = sorted_w[tile.m_start + threadIdx.x];
    }

    __shared__ alignas(16) uint8_t sm_a[2][TILE_M][32];     // 2*TILE_M*32 B
    __shared__ alignas(16) uint8_t sm_asf[2][TILE_M][4];    // 2*TILE_M*4 B
    __shared__ alignas(16) uint8_t sm_w[2][TILE_N][32];     // 8,192 B
    __shared__ alignas(16) uint8_t sm_sf[2][TILE_N][4];     // 1,024 B

    for (int m = m_len + threadIdx.x; m < active_m; m += 128) {
        *reinterpret_cast<uint4*>(&sm_a[0][m][0])  = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_a[0][m][16]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_a[1][m][0])  = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_a[1][m][16]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint32_t*>(&sm_asf[0][m][0]) = 0u;
        *reinterpret_cast<uint32_t*>(&sm_asf[1][m][0]) = 0u;
    }
    __syncthreads();

    float c0[2][M_CHUNKS], c1[2][M_CHUNKS], c2[2][M_CHUNKS], c3[2][M_CHUNKS];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int mc = 0; mc < M_CHUNKS; ++mc) {
            c0[nt][mc] = c1[nt][mc] = c2[nt][mc] = c3[nt][mc] = 0.0f;
        }
    }

    const size_t blk_base_fp4 = ((size_t)e * 16 + nb) * (NUM_K * 4096ull);
    const size_t blk_base_sf  = ((size_t)e * 16 + nb) * (NUM_K * 512ull);
    const int a_vecs = m_len * 2;

    auto issue_stage = [&](int s, int ki) {
        int kb_off = ki * 32;
        int sf_off = ki * 4;
        for (int idx = threadIdx.x; idx < a_vecs; idx += 128) {
            int m   = idx >> 1;
            int c16 = (idx & 1) << 4;
            cp_async_cg_16(&sm_a[s][m][c16], act_in_fp4 + (size_t)(tile.m_start + m) * K_BYTES + kb_off + c16);
        }
        if (threadIdx.x < m_len) {
            *reinterpret_cast<uint32_t*>(&sm_asf[s][threadIdx.x][0]) =
                *reinterpret_cast<const uint32_t*>(act_in_sf + (size_t)(tile.m_start + threadIdx.x) * K_SF + sf_off);
        }
        uint8_t* dst_w = &sm_w[s][0][0];
        const uint8_t* src_w = w_fp4 + blk_base_fp4 + (size_t)ki * 4096;
        cp_async_cg_16(dst_w + threadIdx.x * 16,         src_w + threadIdx.x * 16);
        cp_async_cg_16(dst_w + (threadIdx.x + 128) * 16, src_w + (threadIdx.x + 128) * 16);
        if (threadIdx.x < 32) {
            cp_async_cg_16(&sm_sf[s][0][0] + threadIdx.x * 16,
                           w_sf + blk_base_sf + (size_t)ki * 512 + threadIdx.x * 16);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    for (int ki = 0; ki < NUM_K; ++ki) {
        int cur = ki & 1;
        if (ki + 1 < NUM_K) {
            issue_stage(cur ^ 1, ki + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // V11 Register-Slimmed Down MMA: preload nt=0..1 weights (10 regs) & stream scalar b0/b1/sb (3 regs)!
        uint32_t a0[2], a1[2], a2[2], a3[2], sa[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int r0 = warp * 32 + nt * 16 + gid;
            int r1 = r0 + 8;
            int sf_row_a = warp * 32 + nt * 16 + gid + (lane & 1) * 8;
            a0[nt] = *reinterpret_cast<const uint32_t*>(&sm_w[cur][r0][tid * 4]);
            a1[nt] = *reinterpret_cast<const uint32_t*>(&sm_w[cur][r1][tid * 4]);
            a2[nt] = *reinterpret_cast<const uint32_t*>(&sm_w[cur][r0][16 + tid * 4]);
            a3[nt] = *reinterpret_cast<const uint32_t*>(&sm_w[cur][r1][16 + tid * 4]);
            sa[nt] = *reinterpret_cast<const uint32_t*>(&sm_sf[cur][sf_row_a][0]);
        }

        #pragma unroll
        for (int mc = 0; mc < M_CHUNKS; ++mc) {
            if (mc * 8 < m_len) {
                int m_row = mc * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][m_row][tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][m_row][16 + tid * 4]);
                uint32_t sb = *reinterpret_cast<const uint32_t*>(&sm_asf[cur][m_row][0]);
                mma_nvfp4_m16n8k64_f32(c0[0][mc], c1[0][mc], c2[0][mc], c3[0][mc], a0[0], a1[0], a2[0], a3[0], b0, b1, sa[0], sb);
                mma_nvfp4_m16n8k64_f32(c0[1][mc], c1[1][mc], c2[1][mc], c3[1][mc], a0[1], a1[1], a2[1], a3[1], b0, b1, sa[1], sb);
            }
        }
        __syncthreads(); // Ensure all warps finish reading sm_w before reusing as coalesced epilogue!
    }

    const float gs = w_gs[e] * kNvfp4ActGs;
    // Reuse dead sm_w (8,192 B >= 4 * 8 * 33 * 4 B = 4,224 B) as bank-conflict-free warp staging!
    float (*sm_out)[8][33] = reinterpret_cast<float (*)[8][33]>(&sm_w[0][0][0]);

    #pragma unroll
    for (int mc = 0; mc < M_CHUNKS; ++mc) {
        if (mc * 8 >= m_len) break;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = nt * 16 + gid;
            const int col1 = col0 + 8;
            const int m0   = tid * 2;
            const int m1   = m0 + 1;
            sm_out[warp][m0][col0] = c0[nt][mc];
            sm_out[warp][m0][col1] = c2[nt][mc];
            sm_out[warp][m1][col0] = c1[nt][mc];
            sm_out[warp][m1][col1] = c3[nt][mc];
        }
        __syncwarp();

        const int n_col_base = n_block + warp * 32;
        const int lim = min(8, m_len - mc * 8);
        for (int ms = 0; ms < lim; ++ms) {
            const int m = mc * 8 + ms;
            const float sc = gs * sm_rw[m];
            const size_t base = static_cast<size_t>(sm_tok[m]) * N + n_col_base;
            if constexpr (AccumFp16) {
                if (lane < 16) {
                    float v0 = sm_out[warp][ms][lane * 2 + 0] * sc;
                    float v1 = sm_out[warp][ms][lane * 2 + 1] * sc;
                    __half* dst_h = reinterpret_cast<__half*>(moe_accum_raw) + base + lane * 2;
                    atomicAdd(reinterpret_cast<__half2*>(dst_h), __floats2half2_rn(v0, v1));
                }
            } else {
                float* dst_f = reinterpret_cast<float*>(moe_accum_raw) + base + lane;
                atomicAdd(dst_f, sm_out[warp][ms][lane] * sc);
            }
        }
        __syncwarp();
    }
}

} // namespace mc

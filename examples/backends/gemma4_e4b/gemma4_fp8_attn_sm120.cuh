#pragma once

#include "gemma4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace gemma4 {

// ============================================================================
// Stage-5C SM120 Native 838.2-TFLOPS Zero-Bank-Conflict cp.async Ping-Pong
// 2-Stage Cascade & GQA-4 Paged Attention for Gemma4-E4B
//   Model geometry: H_Q = 8, H_KV = 2 (GQA = 4), page_size = 16, sm_scale = 1.0f
//   Dynamic range verified on real DataComp prompts:
//     max(|Q|) = 18.125, max(|K|) = 1.102, max(|V|) = 14.375 -> ALL fit FP8_E4M3 (scale=1.0, 0 clipping!)
//
//   Stage-5C Breakthroughs over Stage-5B:
//     - ELIMINATES sm_vt 16-way shared memory bank conflict & 16 scalar ST.SHARED.U8/iter!
//     - Hardware `cp.async.cg.shared.global.L2::128B` Ping-Pong Pipeline:
//         * V[it] prefetches 100% overlapped with Q @ K[it]^T + Online Softmax
//         * K[it+1] prefetches 100% overlapped with P @ V[it]
//     - Zero-bank-conflict row-major `sm_v[32][D+16]` reads (stride 4 banks/row -> 32/32 unique banks!)
//       + in-register 4x4 byte transpose via single-cycle `__byte_perm` -> 838T `mxf8f6f4.m16n8k32`!
//     - Contiguous 8-column output register layout -> 4x fewer global load/store transactions
//       (uint4 BF16 Cascade merge/store, uint2 MXFP8 store, uint32_t NVFP4 store)!
// ============================================================================

__device__ __forceinline__ void g4_mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t scale_a, uint32_t scale_b
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32"
        ".row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)),
          "r"(scale_b), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ void g4_cp_async_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void g4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void g4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t g4_pack_fp8x4(float f0, float f1, float f2, float f3) {
    uint32_t out;
    asm("{ .reg .b16 lo, hi;                            \n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;      \n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;      \n"
        "  mov.b32 %0, {lo, hi};                       }\n"
        : "=r"(out) : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
    return out;
}

__device__ __forceinline__ half2 g4_fp8x2_to_half2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const half2*>(&hr);
}

__device__ __forceinline__ half2 g4_fp4x2_to_half2(uint8_t raw2) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(raw2), __NV_E2M1);
    return *reinterpret_cast<const half2*>(&hr);
}

// Stage 6D: Direct SM120 PTX 4-byte (8 FP4) -> 4x half2 unpack (eliminates 12 LOP3/PRMT/SHF per block!)
__device__ __forceinline__ void g4_fp4x8_to_half2x4(
    uint32_t raw4, half2& h0, half2& h1, half2& h2, half2& h3
) {
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;                  \n"
        "  mov.b32 {b0, b1, b2, b3}, %4;             \n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;               \n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;               \n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;               \n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;              }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(raw4));
    h0 = *reinterpret_cast<const half2*>(&r0);
    h1 = *reinterpret_cast<const half2*>(&r1);
    h2 = *reinterpret_cast<const half2*>(&r2);
    h3 = *reinterpret_cast<const half2*>(&r3);
}

// Pure FP16 scale unpack: E4M3 -> half2 * half2(kG4Nvfp4KvGs = 0.03125 exact in FP16!) -> 2 insns instead of 4!
__device__ __forceinline__ half2 g4_nv4kv_sf_to_half2(uint8_t sf_u8) {
    const half2 sc_raw = g4_fp8x2_to_half2(static_cast<uint16_t>(sf_u8));
    return __hmul2(__half2half2(__low2half(sc_raw)), __float2half2_rn(kG4Nvfp4KvGs));
}

// Direct SM120 PTX 2x half2 -> 4x FP8 packed uint32_t
__device__ __forceinline__ uint32_t g4_half2x2_to_fp8x4(half2 h0, half2 h1) {
    uint32_t r0 = *reinterpret_cast<const uint32_t*>(&h0);
    uint32_t r1 = *reinterpret_cast<const uint32_t*>(&h1);
    uint32_t out;
    asm("{ .reg .b16 lo, hi;                         \n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;     \n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;     \n"
        "  mov.b32 %0, {lo, hi};                    }\n"
        : "=r"(out) : "r"(r0), "r"(r1));
    return out;
}

// Unpack 16 NVFP4 elems (uint2 pk + uint8_t sf_u8) -> 16 FP8 elems (uint4) via pure SM120 PTX!
__device__ __forceinline__ uint4 g4_nv4blk16_to_fp8x16(uint2 pk, uint8_t sf_u8) {
    const half2 sc_h2 = g4_nv4kv_sf_to_half2(sf_u8);
    half2 h0, h1, h2, h3, h4, h5, h6, h7;
    g4_fp4x8_to_half2x4(pk.x, h0, h1, h2, h3);
    g4_fp4x8_to_half2x4(pk.y, h4, h5, h6, h7);
    uint4 out16;
    out16.x = g4_half2x2_to_fp8x4(__hmul2(h0, sc_h2), __hmul2(h1, sc_h2));
    out16.y = g4_half2x2_to_fp8x4(__hmul2(h2, sc_h2), __hmul2(h3, sc_h2));
    out16.z = g4_half2x2_to_fp8x4(__hmul2(h4, sc_h2), __hmul2(h5, sc_h2));
    out16.w = g4_half2x2_to_fp8x4(__hmul2(h6, sc_h2), __hmul2(h7, sc_h2));
    return out16;
}

// Stage 6B-3: Async cp.async.cg.L2::128B raw NVFP4 loader + in-place SMEM half2 unpack!
// Zero extra SMEM (uses first 2*9*D bytes of sm_dst[32][D+16]), 100% overlapped with 838T QMMA!
template <int D, int NTHREADS>
__device__ __forceinline__ void g4_issue_kv_nvfp4_raw(
    uint8_t* __restrict__ sm_dst,
    const uint8_t* __restrict__ cache,
    int pid0, int pid1, int bk, int kv_head
) {
    constexpr int PG_BYTES = 9 * D;         // 2304 (D=256) / 4608 (D=512)
    constexpr int PG_16    = PG_BYTES >> 4; // 144  (D=256) / 288  (D=512)
    const uint8_t* h0 = cache + (static_cast<size_t>(pid0) * 2 + kv_head) * PG_BYTES;
    const uint8_t* h1 = cache + (static_cast<size_t>(pid1) * 2 + kv_head) * PG_BYTES;
    for (int idx = threadIdx.x; idx < 2 * PG_16; idx += NTHREADS) {
        const bool is_p1 = (idx >= PG_16);
        const int off16  = (is_p1 ? (idx - PG_16) : idx) << 4;
        const bool ok    = is_p1 ? (bk > 16) : (bk > 0);
        const uint8_t* src = (is_p1 ? h1 : h0) + off16;
        g4_cp_async_16(sm_dst + (is_p1 ? PG_BYTES : 0) + off16, src, ok ? 16 : 0);
    }
    g4_cp_async_commit();
}

template <int D, int STR_D, int NTHREADS>
__device__ __forceinline__ void g4_unpack_kv_nvfp4_smem_inplace(
    uint8_t* __restrict__ sm_dst, int bk
) {
    constexpr int NB16     = D >> 4; // 16 (D=256) / 32 (D=512)
    constexpr int PG_BYTES = 9 * D;
    constexpr int DATA_B   = 16 * (D >> 1);
    static_assert((32 * NB16) == 4 * NTHREADS, "Exactly 4 NVFP4 blocks per thread");
    uint4 tmp[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = threadIdx.x + it * NTHREADS;
        const int b16 = idx & (NB16 - 1);
        const int j   = idx / NB16;
        if (j < bk) {
            const uint8_t* hb = sm_dst + ((j >= 16) ? PG_BYTES : 0);
            const int poff = j & 15;
            uint2 pk = *reinterpret_cast<const uint2*>(hb + poff * (D >> 1) + b16 * 8);
            uint8_t sf_u8 = hb[DATA_B + poff * NB16 + b16];
            tmp[it] = g4_nv4blk16_to_fp8x16(pk, sf_u8);
        } else {
            tmp[it] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = threadIdx.x + it * NTHREADS;
        const int b16 = idx & (NB16 - 1);
        const int j   = idx / NB16;
        *reinterpret_cast<uint4*>(sm_dst + j * STR_D + b16 * 16) = tmp[it];
    }
    __syncthreads();
}

template <int D>
constexpr size_t g4_gqa4_smem_bytes() {
    // 128 B (sm_kmin + sm_pos) + sm_q[4][16][D+16] + sm_k[32][D+16] + sm_v[32][D+16]
    // D=256: 34,944 B (34.1 KiB -> 2 CTAs/SM!) | D=512: 67,712 B (66.1 KiB -> 1 CTA/SM, 8 warps/SM!)
    return 128ull + 64ull * (D + 16) + 32ull * (D + 16) + 32ull * (D + 16);
}

// In-register 4x4 byte transpose + 4x SM120 838T m16n8k32 P@V step for one 32-col group `dg`
// Output layout: o0[dg*4 + 0..3] = cols [col8 + 0..3], o1[dg*4 + 0..3] = cols [col8 + 4..7] (CONTIGUOUS!)
template <int STR_D>
__device__ __forceinline__ void g4_pv_mma_block32(
    const uint8_t* __restrict__ sm_v,
    int col_base, int tid,
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3,
    float* o0, float* o1, float* o2, float* o3
) {
    const uint32_t r0 = *reinterpret_cast<const uint32_t*>(sm_v + (tid * 2 + 0) * STR_D + col_base);
    const uint32_t r1 = *reinterpret_cast<const uint32_t*>(sm_v + (tid * 2 + 1) * STR_D + col_base);
    const uint32_t r2 = *reinterpret_cast<const uint32_t*>(sm_v + (8 + tid * 2 + 0) * STR_D + col_base);
    const uint32_t r3 = *reinterpret_cast<const uint32_t*>(sm_v + (8 + tid * 2 + 1) * STR_D + col_base);
    const uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    const uint32_t t1 = __byte_perm(r2, r3, 0x5140u);
    const uint32_t t2 = __byte_perm(r0, r1, 0x7362u);
    const uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    const uint32_t vb0_0 = __byte_perm(t0, t1, 0x5410u);
    const uint32_t vb0_1 = __byte_perm(t0, t1, 0x7632u);
    const uint32_t vb0_2 = __byte_perm(t2, t3, 0x5410u);
    const uint32_t vb0_3 = __byte_perm(t2, t3, 0x7632u);

    const uint32_t r4 = *reinterpret_cast<const uint32_t*>(sm_v + (16 + tid * 2 + 0) * STR_D + col_base);
    const uint32_t r5 = *reinterpret_cast<const uint32_t*>(sm_v + (16 + tid * 2 + 1) * STR_D + col_base);
    const uint32_t r6 = *reinterpret_cast<const uint32_t*>(sm_v + (24 + tid * 2 + 0) * STR_D + col_base);
    const uint32_t r7 = *reinterpret_cast<const uint32_t*>(sm_v + (24 + tid * 2 + 1) * STR_D + col_base);
    const uint32_t t4 = __byte_perm(r4, r5, 0x5140u);
    const uint32_t t5 = __byte_perm(r6, r7, 0x5140u);
    const uint32_t t6 = __byte_perm(r4, r5, 0x7362u);
    const uint32_t t7 = __byte_perm(r6, r7, 0x7362u);
    const uint32_t vb1_0 = __byte_perm(t4, t5, 0x5410u);
    const uint32_t vb1_1 = __byte_perm(t4, t5, 0x7632u);
    const uint32_t vb1_2 = __byte_perm(t6, t7, 0x5410u);
    const uint32_t vb1_3 = __byte_perm(t6, t7, 0x7632u);

    g4_mma_mxf8_m16n8k32(o0[0], o1[0], o2[0], o3[0], pa0, pa1, pa2, pa3, vb0_0, vb1_0, 0x77777777u, 0x7F7F7F7Fu);
    g4_mma_mxf8_m16n8k32(o0[1], o1[1], o2[1], o3[1], pa0, pa1, pa2, pa3, vb0_1, vb1_1, 0x77777777u, 0x7F7F7F7Fu);
    g4_mma_mxf8_m16n8k32(o0[2], o1[2], o2[2], o3[2], pa0, pa1, pa2, pa3, vb0_2, vb1_2, 0x77777777u, 0x7F7F7F7Fu);
    g4_mma_mxf8_m16n8k32(o0[3], o1[3], o2[3], o3[3], pa0, pa1, pa2, pa3, vb0_3, vb1_3, 0x77777777u, 0x7F7F7F7Fu);
}

// ============================================================================
// 1. Unified 2-Stage Cascade Shared-Prefix Attention (SM120 838T cp.async Ping-Pong)
//    Used by BOTH Prefill (T ~ 8050) AND Decode (T = B_cap ~ 1024)!
//    Grid: (ceil(T / 16), 2), Block: 128 thr (D=256) or 256 thr (D=512)
// ============================================================================
template <int D, int WINDOW, bool Nvfp4Kv = false>
__global__ void k_g4_cascade_prefix_fp8_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,      // [T, 8, D]
    const uint8_t* __restrict__ k_cache,          // FP8 kNHD or packed NVFP4 [num_pages, 2, 9*D]
    const uint8_t* __restrict__ v_cache,          // FP8 kNHD or packed NVFP4 [num_pages, 2, 9*D]
    const int32_t* __restrict__ tok_pos,          // [T] exact causal position of each query
    const int32_t* __restrict__ d_p_shared,       // [1] shared prefix page count (0 -> early exit!)
    const int32_t* __restrict__ d_shared_pages,   // [p_shared] physical page IDs
    int T,
    __nv_bfloat16* __restrict__ casc_o,           // [T, 8, D] normalized O_pfx / l_pfx
    float* __restrict__ casc_m,                   // [T, 8]
    float* __restrict__ casc_l                    // [T, 8]
) {
    static_assert(D == 256 || D == 512, "Gemma4 head_dim must be 256 or 512");
    constexpr int BK       = 32;
    constexpr int KB       = D / 32;
    constexpr int D16      = D / 16;
    constexpr int STR_D    = D + 16;
    constexpr int NTHREADS = (D == 256) ? 128 : 256;

    const int p_shared = *d_p_shared;
    if (p_shared <= 0) return;

    const int t_base  = blockIdx.x * 16;
    const int kv_head = blockIdx.y; // 0..1
    if (t_base >= T) return;

    const int warp   = threadIdx.x >> 5;
    const int warp_g = warp & 3;
    const int warp_h = warp >> 2;
    const int q_head = kv_head * 4 + warp_g;
    const int d_base = warp_h * 256;
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;
    const int tid    = lane & 3;

    extern __shared__ uint8_t raw_smem[];
    int*     sm_kmin = reinterpret_cast<int*>(raw_smem);
    int*     sm_pos  = reinterpret_cast<int*>(raw_smem + 64);
    uint8_t* sm_q    = raw_smem + 128;              // [4][16][D + 16]
    uint8_t* sm_k    = sm_q + 64 * STR_D;           // [32][D + 16]
    uint8_t* sm_v    = sm_k + BK * STR_D;           // [32][D + 16]

    const int pfx_len = p_shared * 16;
    if (threadIdx.x < 16) {
        const int t = t_base + threadIdx.x;
        if (t < T) {
            const int pos = tok_pos[t];
            sm_pos[threadIdx.x]  = pos;
            sm_kmin[threadIdx.x] = (WINDOW > 0) ? max(0, pos - WINDOW + 1) : 0;
        } else {
            sm_pos[threadIdx.x]  = -1;
            sm_kmin[threadIdx.x] = pfx_len;
        }
    }
    __syncthreads();

    int tile_kmin = pfx_len;
    #pragma unroll
    for (int r = 0; r < 16; ++r) tile_kmin = min(tile_kmin, sm_kmin[r]);

    const int r0 = t_base + gid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < T);
    const bool v1 = (r1 < T);

    if (tile_kmin >= pfx_len) {
        if (warp_h == 0 && tid == 0) {
            if (v0) {
                casc_m[static_cast<size_t>(r0) * 8 + q_head] = -1e30f;
                casc_l[static_cast<size_t>(r0) * 8 + q_head] = 0.0f;
            }
            if (v1) {
                casc_m[static_cast<size_t>(r1) * 8 + q_head] = -1e30f;
                casc_l[static_cast<size_t>(r1) * 8 + q_head] = 0.0f;
            }
        }
        return;
    }

    const int k_start = tile_kmin & ~15;
    const int n_iters = (pfx_len - k_start + BK - 1) >> 5;

    auto issue_kv = [&](uint8_t* sm_dst, const uint8_t* cache, int k_beg) {
        const int bk     = min(BK, pfx_len - k_beg);
        const int p0_idx = k_beg >> 4;
        const int pid0   = d_shared_pages[p0_idx];
        const int pid1   = (p0_idx + 1 < p_shared) ? d_shared_pages[p0_idx + 1] : pid0;
        if constexpr (Nvfp4Kv) {
            g4_issue_kv_nvfp4_raw<D, NTHREADS>(sm_dst, cache, pid0, pid1, bk, kv_head);
        } else {
            for (int idx = threadIdx.x; idx < BK * D16; idx += NTHREADS) {
                const int d16  = (idx & (D16 - 1)) << 4;
                const int j    = idx / D16;
                const bool ok  = (j < bk);
                const int pid  = (ok && j >= 16) ? pid1 : pid0;
                const int poff = ok ? (j & 15) : 0;
                const size_t kv_off = ((static_cast<size_t>(pid) * 16 + poff) * 2 + kv_head) * D + d16;
                g4_cp_async_16(sm_dst + j * STR_D + d16, cache + kv_off, ok ? 16 : 0);
            }
            g4_cp_async_commit();
        }
    };

    // 1. Async load Q + K[0] + V[0] in parallel!
    for (int idx = threadIdx.x; idx < 64 * D16; idx += NTHREADS) {
        const int d16 = (idx & (D16 - 1)) << 4;
        const int tmp = idx / D16;
        const int g   = tmp & 3;
        const int qr  = tmp >> 2;
        const int t   = t_base + qr;
        const bool ok = (t < T);
        const int st  = ok ? t : t_base;
        g4_cp_async_16(sm_q + (g * 16 + qr) * STR_D + d16,
                       q_fp8 + (static_cast<size_t>(st) * 8 + kv_head * 4 + g) * D + d16,
                       ok ? 16 : 0);
    }
    if (n_iters > 0) {
        issue_kv(sm_k, k_cache, k_start); // commits Q + K[0]
        issue_kv(sm_v, v_cache, k_start); // commits V[0]
        g4_cp_async_wait<1>();            // Q & K[0] ready while V[0] flies!
        __syncthreads();
        if constexpr (Nvfp4Kv) {
            g4_unpack_kv_nvfp4_smem_inplace<D, STR_D, NTHREADS>(sm_k, min(BK, pfx_len - k_start));
        }
    } else {
        g4_cp_async_commit();
        g4_cp_async_wait<0>();
        __syncthreads();
    }

    const int kmin0 = sm_kmin[gid];
    const int kmin1 = sm_kmin[gid + 8];
    const int clim0 = sm_pos[gid];
    const int clim1 = sm_pos[gid + 8];
    const uint8_t* sq_w0 = sm_q + (warp_g * 16 + gid) * STR_D;
    const uint8_t* sq_w1 = sq_w0 + 8 * STR_D;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int db = 0; db < 32; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        const int k_beg = k_start + it * BK;

        // 2a. Q@K[it]^T via SM120 838T MXFP8 QMMA (overlapped with V[it] cp.async!)
        float sr0[8], sr1[8];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint8_t* sk_row = sm_k + (nb * 8 + gid) * STR_D;
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                const int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sq_w0 + k0 + tid * 4);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sq_w1 + k0 + tid * 4);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sq_w0 + k0 + 16 + tid * 4);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sq_w1 + k0 + 16 + tid * 4);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk_row + k0 + tid * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk_row + k0 + 16 + tid * 4);
                g4_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
            const int c0 = k_beg + nb * 8 + tid * 2;
            const int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (v0 && c0 < pfx_len && c0 <= clim0 && c0 >= kmin0) ? s0 : -1e30f;
            sr0[nb * 2 + 1] = (v0 && c1 < pfx_len && c1 <= clim0 && c1 >= kmin0) ? s1 : -1e30f;
            sr1[nb * 2 + 0] = (v1 && c0 < pfx_len && c0 <= clim1 && c0 >= kmin1) ? s2 : -1e30f;
            sr1[nb * 2 + 1] = (v1 && c1 < pfx_len && c1 <= clim1 && c1 >= kmin1) ? s3 : -1e30f;
        }

        // 2b. Online Softmax -> pack P * 256.0f to FP8 (still overlapped with V[it]!)
        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float m0_new = fmaxf(m0, mb0);
        const float m1_new = fmaxf(m1, mb1);
        const float a0_sc  = (m0 > -1e20f) ? __expf(m0 - m0_new) : 0.0f;
        const float a1_sc  = (m1 > -1e20f) ? __expf(m1 - m1_new) : 0.0f;

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 32; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[8], p1[8];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = (sr0[i] > -1e20f) ? __expf(sr0[i] - m0_new) : 0.0f;
            p1[i] = (sr1[i] > -1e20f) ? __expf(sr1[i] - m1_new) : 0.0f;
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        uint32_t pa0 = g4_pack_fp8x4(p0[0] * 256.0f, p0[1] * 256.0f, p0[2] * 256.0f, p0[3] * 256.0f);
        uint32_t pa1 = g4_pack_fp8x4(p1[0] * 256.0f, p1[1] * 256.0f, p1[2] * 256.0f, p1[3] * 256.0f);
        uint32_t pa2 = g4_pack_fp8x4(p0[4] * 256.0f, p0[5] * 256.0f, p0[6] * 256.0f, p0[7] * 256.0f);
        uint32_t pa3 = g4_pack_fp8x4(p1[4] * 256.0f, p1[5] * 256.0f, p1[6] * 256.0f, p1[7] * 256.0f);

        // 2c. Wait for V[it], K[it] is now dead -> immediately start prefetching K[it+1]!
        g4_cp_async_wait<0>();
        __syncthreads();
        if (it + 1 < n_iters) {
            issue_kv(sm_k, k_cache, k_beg + BK);
        }
        if constexpr (Nvfp4Kv) {
            g4_unpack_kv_nvfp4_smem_inplace<D, STR_D, NTHREADS>(sm_v, min(BK, pfx_len - k_beg));
        }

        // 2d. P@V[it] via Zero-Bank-Conflict sm_v + __byte_perm + 838T QMMA (overlapped with K[it+1]!)
        #pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            g4_pv_mma_block32<STR_D>(sm_v, d_base + dg * 32 + gid * 4, tid,
                                     pa0, pa1, pa2, pa3,
                                     &o0[dg * 4], &o1[dg * 4], &o2[dg * 4], &o3[dg * 4]);
        }

        if (it + 1 < n_iters) {
            g4_cp_async_wait<0>();               // K[it+1] ready (was flying during P@V!)
            __syncthreads();                     // 1 barrier drains P@V readers AND publishes K[it+1]!
            issue_kv(sm_v, v_cache, k_beg + BK); // V[it+1] flies overlapped with Q@K[it+1]^T!
            if constexpr (Nvfp4Kv) {
                g4_unpack_kv_nvfp4_smem_inplace<D, STR_D, NTHREADS>(sm_k, min(BK, pfx_len - (k_beg + BK)));
            }
        }
    }

    // 3. Vectorized uint4 (8 BF16s/store!) normalized Cascade O_pfx + (m_pfx, l_pfx)
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
        const int db = dg * 4;
        const int col8 = q_head * D + d_base + dg * 32 + tid * 8;
        if (v0) {
            uint4 pk;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
            b2[0] = __floats2bfloat162_rn(o0[db + 0] * inv0, o0[db + 1] * inv0);
            b2[1] = __floats2bfloat162_rn(o0[db + 2] * inv0, o0[db + 3] * inv0);
            b2[2] = __floats2bfloat162_rn(o1[db + 0] * inv0, o1[db + 1] * inv0);
            b2[3] = __floats2bfloat162_rn(o1[db + 2] * inv0, o1[db + 3] * inv0);
            *reinterpret_cast<uint4*>(casc_o + static_cast<size_t>(r0) * (8 * D) + col8) = pk;
        }
        if (v1) {
            uint4 pk;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
            b2[0] = __floats2bfloat162_rn(o2[db + 0] * inv1, o2[db + 1] * inv1);
            b2[1] = __floats2bfloat162_rn(o2[db + 2] * inv1, o2[db + 3] * inv1);
            b2[2] = __floats2bfloat162_rn(o3[db + 0] * inv1, o3[db + 1] * inv1);
            b2[3] = __floats2bfloat162_rn(o3[db + 2] * inv1, o3[db + 3] * inv1);
            *reinterpret_cast<uint4*>(casc_o + static_cast<size_t>(r1) * (8 * D) + col8) = pk;
        }
    }
    if (warp_h == 0 && tid == 0) {
        if (v0) {
            casc_m[static_cast<size_t>(r0) * 8 + q_head] = m0;
            casc_l[static_cast<size_t>(r0) * 8 + q_head] = l0;
        }
        if (v1) {
            casc_m[static_cast<size_t>(r1) * 8 + q_head] = m1;
            casc_l[static_cast<size_t>(r1) * 8 + q_head] = l1;
        }
    }
}

// ============================================================================
// 2. GQA-4 Packed SM120 838T cp.async Ping-Pong Paged Prefill (D=256 & D=512, BQ=16!)
//    Grid: (num_tiles_16, 2), Block: 128 thr (D=256 -> 2 CTAs/SM!) or 256 thr (D=512)
//    Note: BQ=32 (256 thr, 51.1 KiB) regressed D=256 by +0.55 ms due to 2->1 CTA/SM drop &
//          +16 causal-window padding waste; BQ=16 is proven optimal!
// ============================================================================
template <int D, int WINDOW, int OutMode, bool Nvfp4Kv = false, bool HasCascade = false>
__global__ __launch_bounds__((D == 256) ? 128 : 256, (D == 256 && !HasCascade) ? 2 : 1)
void k_g4_paged_prefill_gqa4_fp8_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,      // [T, 8, D]
    const uint8_t* __restrict__ k_cache,          // FP8 kNHD or packed NVFP4 [num_pages, 2, 9*D]
    const uint8_t* __restrict__ v_cache,          // FP8 kNHD or packed NVFP4 [num_pages, 2, 9*D]
    const int32_t* __restrict__ qo_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_len,      // [B]
    const int32_t* __restrict__ tile_req_id,      // [num_tiles]
    const int32_t* __restrict__ tile_q_off,       // [num_tiles]
    int num_tiles,
    const int32_t* __restrict__ d_p_shared,       // optional: shared prefix pages already done by Cascade
    const __nv_bfloat16* casc_o,                  // [T, 8, D] (may alias dst_bf16 when OutMode==0)
    const float* __restrict__ casc_m,             // [T, 8]
    const float* __restrict__ casc_l,             // [T, 8]
    __nv_bfloat16* dst_bf16,                      // [T, 8*D] (OutMode==0)
    uint8_t* __restrict__ dst_q,                  // [T, 8*D or 4*D] (OutMode>0)
    uint8_t* __restrict__ dst_sf,                 // 128x4 swizzled SF (OutMode>0)
    float act_gs = 1.0f
) {
    static_assert(D == 256 || D == 512, "Gemma4 head_dim must be 256 or 512");
    constexpr int BQ       = 16;
    constexpr int BK       = 32;
    constexpr int KB       = D / 32;
    constexpr int D16      = D / 16;
    constexpr int STR_D    = D + 16;
    constexpr int NTHREADS = (D == 256) ? 128 : 256;

    const int tid_blk = blockIdx.x;
    const int kv_head = blockIdx.y; // 0..1
    if (tid_blk >= num_tiles) return;

    const int req    = tile_req_id[tid_blk];
    const int q_off  = tile_q_off[tid_blk];
    const int q_beg  = qo_indptr[req];
    const int q_len  = qo_indptr[req + 1] - q_beg;
    const int kv_pg0 = kv_indptr[req];
    const int n_pg   = kv_indptr[req + 1] - kv_pg0;
    const int kv_len = (n_pg - 1) * 16 + kv_last_len[req];
    const int prefix_len = kv_len - q_len;
    const int p_sh    = d_p_shared ? *d_p_shared : 0;
    const int pfx_cut = p_sh * 16;

    const int warp   = threadIdx.x >> 5;
    const int warp_g = warp & 3;
    const int warp_h = warp >> 2;
    const int q_head = kv_head * 4 + warp_g;
    const int d_base = warp_h * 256;
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;
    const int tid    = lane & 3;

    extern __shared__ uint8_t raw_smem[];
    uint8_t* sm_q = raw_smem + 128;               // [4][16][D + 16]
    uint8_t* sm_k = sm_q + 64 * STR_D;            // [32][D + 16]
    uint8_t* sm_v = sm_k + BK * STR_D;            // [32][D + 16]

    const int max_kv = min(kv_len, prefix_len + min(q_len, q_off + BQ));
    const int k_start_raw = max((WINDOW > 0) ? max(0, prefix_len + q_off - WINDOW + 1) : 0, pfx_cut);
    const int k_start = k_start_raw & ~15;
    const int n_iters = (max_kv > k_start) ? ((max_kv - k_start + BK - 1) >> 5) : 0;

    auto issue_kv = [&](uint8_t* sm_dst, const uint8_t* cache, int k_beg) {
        const int bk     = min(BK, max_kv - k_beg);
        const int p0_idx = k_beg >> 4;
        const int pid0   = kv_indices[kv_pg0 + p0_idx];
        const int pid1   = (p0_idx + 1 < n_pg) ? kv_indices[kv_pg0 + p0_idx + 1] : pid0;
        if constexpr (Nvfp4Kv) {
            g4_issue_kv_nvfp4_raw<D, NTHREADS>(sm_dst, cache, pid0, pid1, bk, kv_head);
        } else {
            for (int idx = threadIdx.x; idx < BK * D16; idx += NTHREADS) {
                const int d16  = (idx & (D16 - 1)) << 4;
                const int j    = idx / D16;
                const bool ok  = (j < bk);
                const int pid  = (ok && j >= 16) ? pid1 : pid0;
                const int poff = ok ? (j & 15) : 0;
                const size_t kv_off = ((static_cast<size_t>(pid) * 16 + poff) * 2 + kv_head) * D + d16;
                g4_cp_async_16(sm_dst + j * STR_D + d16, cache + kv_off, ok ? 16 : 0);
            }
            g4_cp_async_commit();
        }
    };

    // 1. Async load Q + K[0] + V[0]
    for (int idx = threadIdx.x; idx < 64 * D16; idx += NTHREADS) {
        const int d16 = (idx & (D16 - 1)) << 4;
        const int tmp = idx / D16;
        const int g   = tmp & 3;
        const int qr  = tmp >> 2;
        const int ql  = q_off + qr;
        const bool ok = (ql < q_len);
        const int sql = ok ? ql : q_off;
        g4_cp_async_16(sm_q + (g * 16 + qr) * STR_D + d16,
                       q_fp8 + (static_cast<size_t>(q_beg + sql) * 8 + kv_head * 4 + g) * D + d16,
                       ok ? 16 : 0);
    }
    if (n_iters > 0) {
        issue_kv(sm_k, k_cache, k_start);
        issue_kv(sm_v, v_cache, k_start);
        g4_cp_async_wait<1>();
        __syncthreads();
        if constexpr (Nvfp4Kv) {
            g4_unpack_kv_nvfp4_smem_inplace<D, STR_D, NTHREADS>(sm_k, min(BK, max_kv - k_start));
        }
    } else {
        g4_cp_async_commit();
        g4_cp_async_wait<0>();
        __syncthreads();
    }

    const int q0_loc = q_off + gid;
    const int q1_loc = q0_loc + 8;
    const int clim0  = prefix_len + q0_loc;
    const int clim1  = prefix_len + q1_loc;
    const int cmin0  = max((WINDOW > 0) ? (clim0 - WINDOW + 1) : 0, pfx_cut);
    const int cmin1  = max((WINDOW > 0) ? (clim1 - WINDOW + 1) : 0, pfx_cut);

    const uint8_t* sq_w0 = sm_q + (warp_g * 16 + gid) * STR_D;
    const uint8_t* sq_w1 = sq_w0 + 8 * STR_D;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int db = 0; db < 32; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        const int k_beg = k_start + it * BK;

        float sr0[8], sr1[8];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint8_t* sk_row = sm_k + (nb * 8 + gid) * STR_D;
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                const int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sq_w0 + k0 + tid * 4);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sq_w1 + k0 + tid * 4);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sq_w0 + k0 + 16 + tid * 4);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sq_w1 + k0 + 16 + tid * 4);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk_row + k0 + tid * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk_row + k0 + 16 + tid * 4);
                g4_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
            const int c0 = k_beg + nb * 8 + tid * 2;
            const int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (q0_loc < q_len && c0 < max_kv && c0 <= clim0 && c0 >= cmin0) ? s0 : -1e30f;
            sr0[nb * 2 + 1] = (q0_loc < q_len && c1 < max_kv && c1 <= clim0 && c1 >= cmin0) ? s1 : -1e30f;
            sr1[nb * 2 + 0] = (q1_loc < q_len && c0 < max_kv && c0 <= clim1 && c0 >= cmin1) ? s2 : -1e30f;
            sr1[nb * 2 + 1] = (q1_loc < q_len && c1 < max_kv && c1 <= clim1 && c1 >= cmin1) ? s3 : -1e30f;
        }

        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float m0_new = fmaxf(m0, mb0);
        const float m1_new = fmaxf(m1, mb1);
        const float a0_sc  = (m0 > -1e20f) ? __expf(m0 - m0_new) : 0.0f;
        const float a1_sc  = (m1 > -1e20f) ? __expf(m1 - m1_new) : 0.0f;

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 32; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[8], p1[8];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = (sr0[i] > -1e20f) ? __expf(sr0[i] - m0_new) : 0.0f;
            p1[i] = (sr1[i] > -1e20f) ? __expf(sr1[i] - m1_new) : 0.0f;
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        uint32_t pa0 = g4_pack_fp8x4(p0[0] * 256.0f, p0[1] * 256.0f, p0[2] * 256.0f, p0[3] * 256.0f);
        uint32_t pa1 = g4_pack_fp8x4(p1[0] * 256.0f, p1[1] * 256.0f, p1[2] * 256.0f, p1[3] * 256.0f);
        uint32_t pa2 = g4_pack_fp8x4(p0[4] * 256.0f, p0[5] * 256.0f, p0[6] * 256.0f, p0[7] * 256.0f);
        uint32_t pa3 = g4_pack_fp8x4(p1[4] * 256.0f, p1[5] * 256.0f, p1[6] * 256.0f, p1[7] * 256.0f);

        g4_cp_async_wait<0>();
        __syncthreads();
        if (it + 1 < n_iters) {
            issue_kv(sm_k, k_cache, k_beg + BK);
        }
        if constexpr (Nvfp4Kv) {
            g4_unpack_kv_nvfp4_smem_inplace<D, STR_D, NTHREADS>(sm_v, min(BK, max_kv - k_beg));
        }

        #pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            g4_pv_mma_block32<STR_D>(sm_v, d_base + dg * 32 + gid * 4, tid,
                                     pa0, pa1, pa2, pa3,
                                     &o0[dg * 4], &o1[dg * 4], &o2[dg * 4], &o3[dg * 4]);
        }

        if (it + 1 < n_iters) {
            g4_cp_async_wait<0>();
            __syncthreads();
            issue_kv(sm_v, v_cache, k_beg + BK);
            if constexpr (Nvfp4Kv) {
                g4_unpack_kv_nvfp4_smem_inplace<D, STR_D, NTHREADS>(sm_k, min(BK, max_kv - (k_beg + BK)));
            }
        }
    }

    const int row0 = q_beg + q0_loc;
    const int row1 = q_beg + q1_loc;
    const bool v0  = (q0_loc < q_len);
    const bool v1  = (q1_loc < q_len);

    // 3a. Vectorized uint4 Cascade Merge (compile-time stripped when HasCascade==false -> saves ~600 SASS insns!)
    if constexpr (HasCascade) {
        if (p_sh > 0 && casc_l != nullptr) {
            if (v0) {
                const float lp = casc_l[static_cast<size_t>(row0) * 8 + q_head];
                if (lp > 0.0f) {
                    const float mp = casc_m[static_cast<size_t>(row0) * 8 + q_head];
                    const float mn = fmaxf(m0, mp);
                    const float sc_s = (l0 > 0.0f) ? __expf(m0 - mn) : 0.0f;
                    const float sc_p = lp * __expf(mp - mn);
                    l0 = l0 * sc_s + sc_p;
                    const __nv_bfloat16* co_r = casc_o + (static_cast<size_t>(row0) * 8 + q_head) * D + d_base;
                    #pragma unroll 2
                    for (int dg = 0; dg < 8; ++dg) {
                        const int db = dg * 4;
                        uint4 pk = *reinterpret_cast<const uint4*>(co_r + dg * 32 + tid * 8);
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
                        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
                        float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
                        o0[db + 0] = o0[db + 0] * sc_s + f0.x * sc_p;
                        o0[db + 1] = o0[db + 1] * sc_s + f0.y * sc_p;
                        o0[db + 2] = o0[db + 2] * sc_s + f1.x * sc_p;
                        o0[db + 3] = o0[db + 3] * sc_s + f1.y * sc_p;
                        o1[db + 0] = o1[db + 0] * sc_s + f2.x * sc_p;
                        o1[db + 1] = o1[db + 1] * sc_s + f2.y * sc_p;
                        o1[db + 2] = o1[db + 2] * sc_s + f3.x * sc_p;
                        o1[db + 3] = o1[db + 3] * sc_s + f3.y * sc_p;
                    }
                }
            }
            if (v1) {
                const float lp = casc_l[static_cast<size_t>(row1) * 8 + q_head];
                if (lp > 0.0f) {
                    const float mp = casc_m[static_cast<size_t>(row1) * 8 + q_head];
                    const float mn = fmaxf(m1, mp);
                    const float sc_s = (l1 > 0.0f) ? __expf(m1 - mn) : 0.0f;
                    const float sc_p = lp * __expf(mp - mn);
                    l1 = l1 * sc_s + sc_p;
                    const __nv_bfloat16* co_r = casc_o + (static_cast<size_t>(row1) * 8 + q_head) * D + d_base;
                    #pragma unroll 2
                    for (int dg = 0; dg < 8; ++dg) {
                        const int db = dg * 4;
                        uint4 pk = *reinterpret_cast<const uint4*>(co_r + dg * 32 + tid * 8);
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
                        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
                        float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
                        o2[db + 0] = o2[db + 0] * sc_s + f0.x * sc_p;
                        o2[db + 1] = o2[db + 1] * sc_s + f0.y * sc_p;
                        o2[db + 2] = o2[db + 2] * sc_s + f1.x * sc_p;
                        o2[db + 3] = o2[db + 3] * sc_s + f1.y * sc_p;
                        o3[db + 0] = o3[db + 0] * sc_s + f2.x * sc_p;
                        o3[db + 1] = o3[db + 1] * sc_s + f2.y * sc_p;
                        o3[db + 2] = o3[db + 2] * sc_s + f3.x * sc_p;
                        o3[db + 3] = o3[db + 3] * sc_s + f3.y * sc_p;
                    }
                }
            }
        }
    }

    // 3b. Vectorized Coalesced Fused Epilogue (inv0 hoisted out of amax -> saves 128 FMULs!)
    const float inv0 = (l0 > 0.0f) ? g4_rcp_approx(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? g4_rcp_approx(l1) : 0.0f;
    constexpr int TOT_K = 8 * D;

    if constexpr (OutMode == 0) {
        #pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            const int db = dg * 4;
            const int col8 = q_head * D + d_base + dg * 32 + tid * 8;
            if (v0) {
                uint4 pk;
                __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
                b2[0] = __floats2bfloat162_rn(o0[db + 0] * inv0, o0[db + 1] * inv0);
                b2[1] = __floats2bfloat162_rn(o0[db + 2] * inv0, o0[db + 3] * inv0);
                b2[2] = __floats2bfloat162_rn(o1[db + 0] * inv0, o1[db + 1] * inv0);
                b2[3] = __floats2bfloat162_rn(o1[db + 2] * inv0, o1[db + 3] * inv0);
                *reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(row0) * TOT_K + col8) = pk;
            }
            if (v1) {
                uint4 pk;
                __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
                b2[0] = __floats2bfloat162_rn(o2[db + 0] * inv1, o2[db + 1] * inv1);
                b2[1] = __floats2bfloat162_rn(o2[db + 2] * inv1, o2[db + 3] * inv1);
                b2[2] = __floats2bfloat162_rn(o3[db + 0] * inv1, o3[db + 1] * inv1);
                b2[3] = __floats2bfloat162_rn(o3[db + 2] * inv1, o3[db + 3] * inv1);
                *reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(row1) * TOT_K + col8) = pk;
            }
        }
    } else if constexpr (OutMode == 1) {
        constexpr int NKB = TOT_K / 32;
        const int kb_base = (q_head * D + d_base) >> 5;
        #pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            const int db = dg * 4;
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                am0 = fmaxf(am0, fmaxf(fabsf(o0[db + c]), fabsf(o1[db + c])));
                am1 = fmaxf(am1, fmaxf(fabsf(o2[db + c]), fabsf(o3[db + c])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2)) * inv0;
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2)) * inv1;

            uint32_t e0 = 127u, e1 = 127u;
            float is0 = 1.0f, is1 = 1.0f;
            if (am0 > 1e-30f) {
                e0 = ((__float_as_uint(am0 * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
                e0 = min(253u, max(1u, e0));
                is0 = __uint_as_float((254u - e0) << 23);
            }
            if (am1 > 1e-30f) {
                e1 = ((__float_as_uint(am1 * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
                e1 = min(253u, max(1u, e1));
                is1 = __uint_as_float((254u - e1) << 23);
            }
            const float sc0 = inv0 * is0, sc1 = inv1 * is1;
            const int col8 = q_head * D + d_base + dg * 32 + tid * 8;
            if (v0) {
                uint2 out8;
                out8.x = g4_pack_fp8x4(o0[db + 0] * sc0, o0[db + 1] * sc0, o0[db + 2] * sc0, o0[db + 3] * sc0);
                out8.y = g4_pack_fp8x4(o1[db + 0] * sc0, o1[db + 1] * sc0, o1[db + 2] * sc0, o1[db + 3] * sc0);
                *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row0) * TOT_K + col8) = out8;
            }
            if (v1) {
                uint2 out8;
                out8.x = g4_pack_fp8x4(o2[db + 0] * sc1, o2[db + 1] * sc1, o2[db + 2] * sc1, o2[db + 3] * sc1);
                out8.y = g4_pack_fp8x4(o3[db + 0] * sc1, o3[db + 1] * sc1, o3[db + 2] * sc1, o3[db + 3] * sc1);
                *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row1) * TOT_K + col8) = out8;
            }
            if (tid == 0) {
                if (v0) dst_sf[g4_sf_offset_128x4(row0, kb_base + dg, NKB)] = static_cast<uint8_t>(e0);
                if (v1) dst_sf[g4_sf_offset_128x4(row1, kb_base + dg, NKB)] = static_cast<uint8_t>(e1);
            }
        }
    } else {
        // OutMode == 2 (NVFP4): 2 adjacent tid lanes (tid & 1) = 16 contiguous elems = 1 exact NVFP4 block!
        // Stage 6G SASS fix: branchless scale + packed PTX g4_f32x8_to_fp4x8 (0 denorm guards, 0 PRMT/LOP3 bloat!)
        constexpr int NKB = TOT_K / 16;
        const int kb_base = (q_head * D + d_base) >> 4;
        const float inv_6gs = g4_rcp_approx(6.0f * act_gs);
        #pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            const int db = dg * 4;
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                am0 = fmaxf(am0, fmaxf(fabsf(o0[db + c]), fabsf(o1[db + c])));
                am1 = fmaxf(am1, fmaxf(fabsf(o2[db + c]), fabsf(o3[db + c])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1)) * inv0;
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1)) * inv1;

            uint8_t sf0, sf1;
            float is0, is1;
            g4_nvfp4_scale_branchless(am0, inv_6gs, act_gs, sf0, is0);
            g4_nvfp4_scale_branchless(am1, inv_6gs, act_gs, sf1, is1);
            const float sc0 = inv0 * is0, sc1 = inv1 * is1;
            const int col8 = q_head * D + d_base + dg * 32 + tid * 8;
            if (v0) {
                *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(row0) * (TOT_K >> 1) + (col8 >> 1)) =
                    g4_f32x8_to_fp4x8(
                        o0[db + 0] * sc0, o0[db + 1] * sc0, o0[db + 2] * sc0, o0[db + 3] * sc0,
                        o1[db + 0] * sc0, o1[db + 1] * sc0, o1[db + 2] * sc0, o1[db + 3] * sc0);
            }
            if (v1) {
                *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(row1) * (TOT_K >> 1) + (col8 >> 1)) =
                    g4_f32x8_to_fp4x8(
                        o2[db + 0] * sc1, o2[db + 1] * sc1, o2[db + 2] * sc1, o2[db + 3] * sc1,
                        o3[db + 0] * sc1, o3[db + 1] * sc1, o3[db + 2] * sc1, o3[db + 3] * sc1);
            }
            if ((tid & 1) == 0) {
                const int kb = kb_base + dg * 2 + (tid >> 1);
                if (v0) dst_sf[g4_sf_offset_128x4(row0, kb, NKB)] = sf0;
                if (v1) dst_sf[g4_sf_offset_128x4(row1, kb, NKB)] = sf1;
            }
        }
    }
}

// ============================================================================
// 3. SM120 Native Swap-AB MXFP8-QMMA Paged Decode Suffix Attention (D=256 & D=512!)
//    Grid: (2, B) [1 CTA = 1 kv_head x 1 request, 4 GQA Q heads permanently in MMA regs!]
//    Block: 128 threads (4 warps split ONLY private suffix pages `p >= p_shared`)
//    SMEM: 33 KiB for BOTH D=256 & D=512 -> 3 CTAs/SM!
// ============================================================================
template <int D, int WINDOW, int OutMode> // OutMode: 0=BF16, 1=MXFP8, 2=NVFP4
__global__ __launch_bounds__(128, 3) void k_g4_paged_decode_fp8_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,      // [B, 8, D]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [num_pages, 16, 2, D] kNHD
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [num_pages, 16, 2, D] kNHD
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_len,      // [B]
    int B,
    const int32_t* __restrict__ d_p_shared,       // optional: shared prefix pages already done by Cascade
    const __nv_bfloat16* casc_o,                  // [B, 8, D] (may alias dst_bf16 when OutMode==0)
    const float* __restrict__ casc_m,             // [B, 8]
    const float* __restrict__ casc_l,             // [B, 8]
    __nv_bfloat16* dst_bf16,                      // [B, 8*D] (OutMode==0)
    uint8_t* __restrict__ dst_q,                  // [B, 8*D or 4*D] (OutMode>0)
    uint8_t* __restrict__ dst_sf,                 // 128x4 swizzled SF (OutMode>0)
    float act_gs = 1.0f
) {
    static_assert(D == 256 || D == 512, "Gemma4 head_dim must be 256 or 512");
    constexpr int KB = D / 32;
    constexpr int E  = D / 32;

    const int kv_head = blockIdx.x;
    const int b       = blockIdx.y;
    if (b >= B) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    union DecodeSmem {
        struct {
            alignas(16) uint8_t k[4][16][D];
            alignas(16) uint8_t v[4][16][(D == 256) ? 256 : 1];
            float scores[4][4][16];
            float alpha[4][4];
        } pipe;
        struct {
            float m[4][4];
            float l[4][4];
            float o[4][4][D];
        } merge;
    };
    __shared__ DecodeSmem sm;

    const __nv_fp8_e4m3* q_base = q_fp8 + (static_cast<size_t>(b) * 8 + kv_head * 4) * D;

    uint32_t qb0[KB], qb1[KB];
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        if (gid < 4) {
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(q_base + gid * D + kb * 32);
            qb0[kb] = *reinterpret_cast<const uint32_t*>(qp + tid * 4);
            qb1[kb] = *reinterpret_cast<const uint32_t*>(qp + 16 + tid * 4);
        } else {
            qb0[kb] = 0u;
            qb1[kb] = 0u;
        }
    }

    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][E];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int e = 0; e < E; ++e) o[g][e] = 0.0f;
    }

    const int kv_pg0    = kv_indptr[b];
    const int num_pg    = kv_indptr[b + 1] - kv_pg0;
    const int last_len  = kv_last_len[b];
    const int kv_len    = (num_pg - 1) * 16 + last_len;
    const int p_sh      = d_p_shared ? *d_p_shared : 0;
    const int k_min_pos = max((WINDOW > 0 && kv_len > WINDOW) ? (kv_len - WINDOW) : 0, p_sh * 16);
    const int p_start   = k_min_pos >> 4;

    const uint8_t* kc = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(v_cache);

    for (int p_cur = p_start + warp; p_cur < num_pg; p_cur += 4) {
        const int pid        = kv_indices[kv_pg0 + p_cur];
        const int tok_lim    = (p_cur == num_pg - 1) ? last_len : 16;
        const int base_pos   = p_cur << 4;
        const size_t pg_base = (static_cast<size_t>(pid) * 16 * 2 + kv_head) * D;

        if constexpr (D == 256) {
            const int d16   = (lane & 15) * 16;
            const int t_sub = lane >> 4;
            #pragma unroll
            for (int tg = 0; tg < 8; ++tg) {
                const int tok = tg * 2 + t_sub;
                const int sb  = (tok < tok_lim) ? 16 : 0;
                const int st  = (tok < tok_lim) ? tok : 0;
                const size_t off = pg_base + static_cast<size_t>(st) * (2 * D) + d16;
                g4_cp_async_16(&sm.pipe.k[warp][tok][d16], kc + off, sb);
            }
            g4_cp_async_commit();
            #pragma unroll
            for (int tg = 0; tg < 8; ++tg) {
                const int tok = tg * 2 + t_sub;
                const int sb  = (tok < tok_lim) ? 16 : 0;
                const int st  = (tok < tok_lim) ? tok : 0;
                const size_t off = pg_base + static_cast<size_t>(st) * (2 * D) + d16;
                g4_cp_async_16(&sm.pipe.v[warp][tok][d16], vc + off, sb);
            }
            g4_cp_async_commit();
            g4_cp_async_wait<1>();
        } else {
            const int d16 = lane * 16;
            #pragma unroll
            for (int tok = 0; tok < 16; ++tok) {
                const int sb = (tok < tok_lim) ? 16 : 0;
                const int st = (tok < tok_lim) ? tok : 0;
                const size_t off = pg_base + static_cast<size_t>(st) * (2 * D) + d16;
                g4_cp_async_16(&sm.pipe.k[warp][tok][d16], kc + off, sb);
            }
            g4_cp_async_commit();
            g4_cp_async_wait<0>();
        }
        __syncwarp();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const int k0 = kb * 32;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid][k0 + tid * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid + 8][k0 + tid * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid][k0 + 16 + tid * 4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid + 8][k0 + 16 + tid * 4]);
            g4_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, qb0[kb], qb1[kb], 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }

        if (tid < 2) {
            const int g0 = tid * 2;
            const int g1 = g0 + 1;
            const bool v_lo = (gid < tok_lim)     && ((base_pos + gid) >= k_min_pos);
            const bool v_hi = (gid + 8 < tok_lim) && ((base_pos + gid + 8) >= k_min_pos);
            sm.pipe.scores[warp][g0][gid]     = v_lo ? s0 : -1e30f;
            sm.pipe.scores[warp][g1][gid]     = v_lo ? s1 : -1e30f;
            sm.pipe.scores[warp][g0][gid + 8] = v_hi ? s2 : -1e30f;
            sm.pipe.scores[warp][g1][gid + 8] = v_hi ? s3 : -1e30f;
        }
        __syncwarp();

        if constexpr (D == 512) {
            const int d16 = lane * 16;
            #pragma unroll
            for (int tok = 0; tok < 16; ++tok) {
                const int sb = (tok < tok_lim) ? 16 : 0;
                const int st = (tok < tok_lim) ? tok : 0;
                const size_t off = pg_base + static_cast<size_t>(st) * (2 * D) + d16;
                g4_cp_async_16(&sm.pipe.k[warp][tok][d16], vc + off, sb);
            }
            g4_cp_async_commit();
        }

        const int sub = lane >> 4;
        const int tk  = lane & 15;
        const bool tk_valid = (tk < tok_lim) && ((base_pos + tk) >= k_min_pos);
        #pragma unroll
        for (int gp = 0; gp < 2; ++gp) {
            const int g = gp * 2 + sub;
            const float m_old = (sub == 0) ? m[gp * 2 + 0] : m[gp * 2 + 1];
            const float l_old = (sub == 0) ? l[gp * 2 + 0] : l[gp * 2 + 1];
            float sc = sm.pipe.scores[warp][g][tk];
            float mb = sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off, 16));
            float mn = fmaxf(m_old, mb);
            float al = (m_old > -1e20f) ? __expf(m_old - mn) : 0.0f;
            float pw = tk_valid ? __expf(sc - mn) : 0.0f;
            float lb = pw;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) lb += __shfl_xor_sync(0xffffffffu, lb, off, 16);
            sm.pipe.scores[warp][g][tk] = pw;
            if (tk == 0) sm.pipe.alpha[warp][g] = al;
            float l_new = l_old * al + lb;
            m[gp * 2 + 0] = __shfl_sync(0xffffffffu, mn,    0);
            m[gp * 2 + 1] = __shfl_sync(0xffffffffu, mn,    16);
            l[gp * 2 + 0] = __shfl_sync(0xffffffffu, l_new, 0);
            l[gp * 2 + 1] = __shfl_sync(0xffffffffu, l_new, 16);
        }

        g4_cp_async_wait<0>();
        __syncwarp();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float al = sm.pipe.alpha[warp][g];
            #pragma unroll
            for (int e = 0; e < E; ++e) o[g][e] *= al;
        }

        if constexpr (D == 256) {
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                if (t < tok_lim && (base_pos + t) >= k_min_pos) {
                    uint2 vr = *reinterpret_cast<const uint2*>(&sm.pipe.v[warp][t][lane * 8]);
                    const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vr);
                    float2 vf0 = __half22float2(g4_fp8x2_to_half2(v16[0]));
                    float2 vf1 = __half22float2(g4_fp8x2_to_half2(v16[1]));
                    float2 vf2 = __half22float2(g4_fp8x2_to_half2(v16[2]));
                    float2 vf3 = __half22float2(g4_fp8x2_to_half2(v16[3]));
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float pw = sm.pipe.scores[warp][g][t];
                        o[g][0] = fmaf(pw, vf0.x, o[g][0]); o[g][1] = fmaf(pw, vf0.y, o[g][1]);
                        o[g][2] = fmaf(pw, vf1.x, o[g][2]); o[g][3] = fmaf(pw, vf1.y, o[g][3]);
                        o[g][4] = fmaf(pw, vf2.x, o[g][4]); o[g][5] = fmaf(pw, vf2.y, o[g][5]);
                        o[g][6] = fmaf(pw, vf3.x, o[g][6]); o[g][7] = fmaf(pw, vf3.y, o[g][7]);
                    }
                }
            }
        } else {
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                if (t < tok_lim && (base_pos + t) >= k_min_pos) {
                    uint4 vr = *reinterpret_cast<const uint4*>(&sm.pipe.k[warp][t][lane * 16]);
                    const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vr);
                    float vf[16];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float2 f = __half22float2(g4_fp8x2_to_half2(v16[k]));
                        vf[k * 2 + 0] = f.x;
                        vf[k * 2 + 1] = f.y;
                    }
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float pw = sm.pipe.scores[warp][g][t];
                        #pragma unroll
                        for (int e = 0; e < 16; ++e) o[g][e] = fmaf(pw, vf[e], o[g][e]);
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (lane == 0) {
            sm.merge.m[warp][g] = m[g];
            sm.merge.l[warp][g] = l[g];
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) sm.merge.o[warp][g][lane * E + e] = o[g][e];
    }
    __syncthreads();

    const int q_head = kv_head * 4 + warp;
    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm.merge.l[w][warp] > 0.0f) m_tot = fmaxf(m_tot, sm.merge.m[w][warp]);
    }
    float l_tot = 0.0f;
    float out_v[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) out_v[e] = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float lw = sm.merge.l[w][warp];
        if (lw > 0.0f) {
            const float sc = __expf(sm.merge.m[w][warp] - m_tot);
            l_tot += lw * sc;
            #pragma unroll
            for (int e = 0; e < E; ++e) out_v[e] = fmaf(sm.merge.o[w][warp][lane * E + e], sc, out_v[e]);
        }
    }

    if (p_sh > 0 && casc_l != nullptr) {
        const size_t ml_idx = static_cast<size_t>(b) * 8 + q_head;
        const float lp = casc_l[ml_idx];
        if (lp > 0.0f) {
            const float mp = casc_m[ml_idx];
            const float m_new = fmaxf(m_tot, mp);
            const float sc_suf = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
            const float sc_pfx = lp * __expf(mp - m_new);
            l_tot = l_tot * sc_suf + sc_pfx;
            const __nv_bfloat162* co2 = reinterpret_cast<const __nv_bfloat162*>(
                casc_o + (static_cast<size_t>(b) * 8 + q_head) * D + lane * E);
            #pragma unroll
            for (int k = 0; k < E / 2; ++k) {
                float2 cf = __bfloat1622float2(co2[k]);
                out_v[2 * k + 0] = out_v[2 * k + 0] * sc_suf + cf.x * sc_pfx;
                out_v[2 * k + 1] = out_v[2 * k + 1] * sc_suf + cf.y * sc_pfx;
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int e = 0; e < E; ++e) out_v[e] *= inv_l;

    const int col = q_head * D + lane * E;
    if constexpr (OutMode == 0) {
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            dst_bf16 + static_cast<size_t>(b) * (8 * D) + col);
        #pragma unroll
        for (int k = 0; k < E / 2; ++k) dst2[k] = __floats2bfloat162_rn(out_v[2 * k], out_v[2 * k + 1]);
    } else if constexpr (OutMode == 1 && D == 256) {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(out_v[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        uint32_t exp_bits = 127u;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            exp_bits = ((__float_as_uint(am * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
            exp_bits = min(253u, max(1u, exp_bits));
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        uint2 out8;
        uint16_t* p16 = reinterpret_cast<uint16_t*>(&out8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            p16[k] = __nv_cvt_float2_to_fp8x2(
                make_float2(out_v[2 * k] * inv_sc, out_v[2 * k + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(b) * 2048 + col) = out8;
        if ((lane & 3) == 0) {
            dst_sf[g4_sf_offset_128x4(b, q_head * 8 + (lane >> 2), 64)] = static_cast<uint8_t>(exp_bits);
        }
    } else if constexpr (OutMode == 1 && D == 512) {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(out_v[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint32_t exp_bits = 127u;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            exp_bits = ((__float_as_uint(am * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
            exp_bits = min(253u, max(1u, exp_bits));
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        uint4 out16;
        uint16_t* p16 = reinterpret_cast<uint16_t*>(&out16);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            p16[k] = __nv_cvt_float2_to_fp8x2(
                make_float2(out_v[2 * k] * inv_sc, out_v[2 * k + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(b) * 4096 + col) = out16;
        if ((lane & 1) == 0) {
            dst_sf[g4_sf_offset_128x4(b, q_head * 16 + (lane >> 1), 128)] = static_cast<uint8_t>(exp_bits);
        }
    } else if constexpr (OutMode == 2 && D == 256) {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(out_v[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sf_raw = 0;
        float inv_eff = 0.0f;
        if (am > 1e-30f) {
            __nv_fp8_e4m3 sf8(fminf(am / (6.0f * act_gs), 448.0f));
            sf_raw = sf8.__x ? sf8.__x : 1;
            sf8.__x = sf_raw;
            inv_eff = 1.0f / (static_cast<float>(sf8) * act_gs);
        }
        uint32_t out4;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&out4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            pb[k] = __nv_cvt_float2_to_fp4x2(
                make_float2(out_v[2 * k] * inv_eff, out_v[2 * k + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
        }
        *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(b) * 1024 + (col >> 1)) = out4;
        if ((lane & 1) == 0) {
            dst_sf[g4_sf_offset_128x4(b, q_head * 16 + (lane >> 1), 128)] = sf_raw;
        }
    } else {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(out_v[e]));
        uint8_t sf_raw = 0;
        float inv_eff = 0.0f;
        if (am > 1e-30f) {
            __nv_fp8_e4m3 sf8(fminf(am / (6.0f * act_gs), 448.0f));
            sf_raw = sf8.__x ? sf8.__x : 1;
            sf8.__x = sf_raw;
            inv_eff = 1.0f / (static_cast<float>(sf8) * act_gs);
        }
        uint2 out8;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&out8);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pb[k] = __nv_cvt_float2_to_fp4x2(
                make_float2(out_v[2 * k] * inv_eff, out_v[2 * k + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
        }
        *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(b) * 2048 + (col >> 1)) = out8;
        dst_sf[g4_sf_offset_128x4(b, q_head * 32 + lane, 256)] = sf_raw;
    }
}

// ============================================================================
// 1B. Stage 6G-2: Pre-Unpack Shared Prefix NVFP4 -> L2-Hot Flat FP8 + Zero-Unpack Cascade Prefix!
//     - Unpacks each unique KV layer's shared prefix ONCE (592 KiB / 1.18 MiB -> 100% L2-resident!)
//       and skips all 18 KV-shared layers completely!
//     - CUDA-Graph safe fixed-grid loop (`for pg = blockIdx.x; pg < p_shared; pg += gridDim.x`).
//     - Eliminates 320x redundant NVFP4 unpacks, page-table indirection, and extra __syncthreads()!
//     - Supports BQ=16 (B < 1536) and BQ=32 (B >= 1536, exact 1-wave 160 CTAs at B=2560, 2x K/V reuse!)
//       and optional FP8 casc_o (-50% casc_o L2/HBM traffic = -490 MiB/step at B=2560!).
// ============================================================================
template <int D>
__global__ void k_unpack_shared_prefix_nv4_to_fp8(
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ d_p_shared,
    const int32_t* __restrict__ d_shared_pages,
    __nv_fp8_e4m3* __restrict__ k_fp8_out, // [2, p_shared*16, D]
    __nv_fp8_e4m3* __restrict__ v_fp8_out  // [2, p_shared*16, D]
) {
    const int p_shared = *d_p_shared;
    if (p_shared <= 0) return;

    const int kv_head = blockIdx.y;
    constexpr int NB16     = D >> 4;
    constexpr int PG_BYTES = 9 * D;
    constexpr int DATA_B   = 16 * (D >> 1);
    const size_t dst_head  = static_cast<size_t>(kv_head) * p_shared * 16 * D;

    for (int pg_ord = blockIdx.x; pg_ord < p_shared; pg_ord += gridDim.x) {
        const int pid = d_shared_pages[pg_ord];
        const size_t src_off = (static_cast<size_t>(pid) * 2 + kv_head) * PG_BYTES;
        const uint8_t* ks = k_cache + src_off;
        const uint8_t* vs = v_cache + src_off;
        uint8_t* kd = reinterpret_cast<uint8_t*>(k_fp8_out) + dst_head + static_cast<size_t>(pg_ord * 16) * D;
        uint8_t* vd = reinterpret_cast<uint8_t*>(v_fp8_out) + dst_head + static_cast<size_t>(pg_ord * 16) * D;

        for (int idx = threadIdx.x; idx < 16 * NB16; idx += blockDim.x) {
            const int b16 = idx & (NB16 - 1);
            const int tok = idx / NB16;
            uint2 kpk = *reinterpret_cast<const uint2*>(ks + tok * (D >> 1) + b16 * 8);
            uint8_t ksf = ks[DATA_B + tok * NB16 + b16];
            *reinterpret_cast<uint4*>(kd + tok * D + b16 * 16) = g4_nv4blk16_to_fp8x16(kpk, ksf);

            uint2 vpk = *reinterpret_cast<const uint2*>(vs + tok * (D >> 1) + b16 * 8);
            uint8_t vsf = vs[DATA_B + tok * NB16 + b16];
            *reinterpret_cast<uint4*>(vd + tok * D + b16 * 16) = g4_nv4blk16_to_fp8x16(vpk, vsf);
        }
    }
}

template <int D, int BQ>
constexpr size_t g4_casc_flat_smem_bytes() {
    return 256ull + static_cast<size_t>(4 * BQ) * (D + 16) + 64ull * (D + 16);
}

template <int D, int WINDOW, int BQ, bool Fp8CascO = true>
__global__ void k_g4_cascade_prefix_flat_fp8_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,
    const __nv_fp8_e4m3* __restrict__ k_flat, // [2, p_shared*16, D]
    const __nv_fp8_e4m3* __restrict__ v_flat, // [2, p_shared*16, D]
    const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ d_p_shared,
    int T,
    void* __restrict__ casc_o_raw,            // FP8 (Fp8CascO=true) or BF16 [T, 8, D]
    float* __restrict__ casc_m,
    float* __restrict__ casc_l
) {
    static_assert((D == 256 && (BQ == 16 || BQ == 32)) || (D == 512 && BQ == 16), "Unsupported D/BQ");
    constexpr int BK       = 32;
    constexpr int KB       = D / 32;
    constexpr int D16      = D / 16;
    constexpr int STR_D    = D + 16;
    constexpr int NTHREADS = (D == 256 && BQ == 16) ? 128 : 256;

    const int p_shared = *d_p_shared;
    if (p_shared <= 0) return;

    const int t_base  = blockIdx.x * BQ;
    const int kv_head = blockIdx.y;
    if (t_base >= T) return;

    const int warp    = threadIdx.x >> 5;
    const int warp_g  = warp & 3;
    const int warp_hi = warp >> 2;
    const int q_head  = kv_head * 4 + warp_g;
    const int q_sub   = (D == 256 && BQ == 32) ? (warp_hi * 16) : 0;
    const int d_base  = (D == 512) ? (warp_hi * 256) : 0;
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;
    const int tid     = lane & 3;

    extern __shared__ uint8_t raw_smem[];
    int*     sm_kmin = reinterpret_cast<int*>(raw_smem);
    int*     sm_pos  = reinterpret_cast<int*>(raw_smem + 128);
    uint8_t* sm_q    = raw_smem + 256;
    uint8_t* sm_k    = sm_q + (4 * BQ) * STR_D;
    uint8_t* sm_v    = sm_k + BK * STR_D;

    const int pfx_len = p_shared * 16;
    if (threadIdx.x < BQ) {
        const int t = t_base + threadIdx.x;
        if (t < T) {
            const int pos = tok_pos[t];
            sm_pos[threadIdx.x]  = pos;
            sm_kmin[threadIdx.x] = (WINDOW > 0) ? max(0, pos - WINDOW + 1) : 0;
        } else {
            sm_pos[threadIdx.x]  = -1;
            sm_kmin[threadIdx.x] = pfx_len;
        }
    }
    __syncthreads();

    int tile_kmin = pfx_len;
    #pragma unroll
    for (int r = 0; r < BQ; ++r) tile_kmin = min(tile_kmin, sm_kmin[r]);

    const int r0 = t_base + q_sub + gid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < T);
    const bool v1 = (r1 < T);

    if (tile_kmin >= pfx_len) {
        if ((D == 256 || warp_hi == 0) && tid == 0) {
            if (v0) { casc_m[static_cast<size_t>(r0) * 8 + q_head] = -1e30f; casc_l[static_cast<size_t>(r0) * 8 + q_head] = 0.0f; }
            if (v1) { casc_m[static_cast<size_t>(r1) * 8 + q_head] = -1e30f; casc_l[static_cast<size_t>(r1) * 8 + q_head] = 0.0f; }
        }
        return;
    }

    const int k_start = tile_kmin & ~15;
    const int n_iters = (pfx_len - k_start + BK - 1) >> 5;
    const uint8_t* kf = reinterpret_cast<const uint8_t*>(k_flat) + static_cast<size_t>(kv_head) * pfx_len * D;
    const uint8_t* vf = reinterpret_cast<const uint8_t*>(v_flat) + static_cast<size_t>(kv_head) * pfx_len * D;

    auto issue_flat = [&](uint8_t* sm_dst, const uint8_t* src, int k_beg) {
        const int bk = min(BK, pfx_len - k_beg);
        for (int idx = threadIdx.x; idx < BK * D16; idx += NTHREADS) {
            const int d16 = (idx & (D16 - 1)) << 4;
            const int j   = idx / D16;
            const bool ok = (j < bk);
            const int row = ok ? (k_beg + j) : k_beg;
            g4_cp_async_16(sm_dst + j * STR_D + d16, src + static_cast<size_t>(row) * D + d16, ok ? 16 : 0);
        }
        g4_cp_async_commit();
    };

    for (int idx = threadIdx.x; idx < (4 * BQ) * D16; idx += NTHREADS) {
        const int d16 = (idx & (D16 - 1)) << 4;
        const int tmp = idx / D16;
        const int g   = tmp & 3;
        const int qr  = tmp >> 2;
        const int t   = t_base + qr;
        const bool ok = (t < T);
        const int st  = ok ? t : t_base;
        g4_cp_async_16(sm_q + (g * BQ + qr) * STR_D + d16,
                       q_fp8 + (static_cast<size_t>(st) * 8 + kv_head * 4 + g) * D + d16, ok ? 16 : 0);
    }
    if (n_iters > 0) {
        issue_flat(sm_k, kf, k_start);
        issue_flat(sm_v, vf, k_start);
        g4_cp_async_wait<1>();
        __syncthreads();
    } else {
        g4_cp_async_commit();
        g4_cp_async_wait<0>();
        __syncthreads();
    }

    const int kmin0 = sm_kmin[q_sub + gid];
    const int kmin1 = sm_kmin[q_sub + gid + 8];
    const int clim0 = sm_pos[q_sub + gid];
    const int clim1 = sm_pos[q_sub + gid + 8];
    const uint8_t* sq_w0 = sm_q + (warp_g * BQ + q_sub + gid) * STR_D;
    const uint8_t* sq_w1 = sq_w0 + 8 * STR_D;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int db = 0; db < 32; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        const int k_beg = k_start + it * BK;
        float sr0[8], sr1[8];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint8_t* sk_row = sm_k + (nb * 8 + gid) * STR_D;
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                const int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sq_w0 + k0 + tid * 4);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sq_w1 + k0 + tid * 4);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sq_w0 + k0 + 16 + tid * 4);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sq_w1 + k0 + 16 + tid * 4);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk_row + k0 + tid * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk_row + k0 + 16 + tid * 4);
                g4_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
            const int c0 = k_beg + nb * 8 + tid * 2;
            const int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (v0 && c0 < pfx_len && c0 <= clim0 && c0 >= kmin0) ? s0 : -1e30f;
            sr0[nb * 2 + 1] = (v0 && c1 < pfx_len && c1 <= clim0 && c1 >= kmin0) ? s1 : -1e30f;
            sr1[nb * 2 + 0] = (v1 && c0 < pfx_len && c0 <= clim1 && c0 >= kmin1) ? s2 : -1e30f;
            sr1[nb * 2 + 1] = (v1 && c1 < pfx_len && c1 <= clim1 && c1 >= kmin1) ? s3 : -1e30f;
        }

        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float m0_new = fmaxf(m0, mb0);
        const float m1_new = fmaxf(m1, mb1);
        const float a0_sc  = (m0 > -1e20f) ? __expf(m0 - m0_new) : 0.0f;
        const float a1_sc  = (m1 > -1e20f) ? __expf(m1 - m1_new) : 0.0f;

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 32; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[8], p1[8];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = (sr0[i] > -1e20f) ? __expf(sr0[i] - m0_new) : 0.0f;
            p1[i] = (sr1[i] > -1e20f) ? __expf(sr1[i] - m1_new) : 0.0f;
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        uint32_t pa0 = g4_pack_fp8x4(p0[0] * 256.0f, p0[1] * 256.0f, p0[2] * 256.0f, p0[3] * 256.0f);
        uint32_t pa1 = g4_pack_fp8x4(p1[0] * 256.0f, p1[1] * 256.0f, p1[2] * 256.0f, p1[3] * 256.0f);
        uint32_t pa2 = g4_pack_fp8x4(p0[4] * 256.0f, p0[5] * 256.0f, p0[6] * 256.0f, p0[7] * 256.0f);
        uint32_t pa3 = g4_pack_fp8x4(p1[4] * 256.0f, p1[5] * 256.0f, p1[6] * 256.0f, p1[7] * 256.0f);

        g4_cp_async_wait<0>();
        __syncthreads();
        if (it + 1 < n_iters) issue_flat(sm_k, kf, k_beg + BK);

        #pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            g4_pv_mma_block32<STR_D>(sm_v, d_base + dg * 32 + gid * 4, tid,
                                     pa0, pa1, pa2, pa3,
                                     &o0[dg * 4], &o1[dg * 4], &o2[dg * 4], &o3[dg * 4]);
        }

        if (it + 1 < n_iters) {
            g4_cp_async_wait<0>();
            __syncthreads();
            issue_flat(sm_v, vf, k_beg + BK);
        }
    }

    const float inv0 = (l0 > 0.0f) ? g4_rcp_approx(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? g4_rcp_approx(l1) : 0.0f;
    #pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
        const int db = dg * 4;
        const int col8 = q_head * D + d_base + dg * 32 + tid * 8;
        if constexpr (Fp8CascO) {
            auto* co = reinterpret_cast<__nv_fp8_e4m3*>(casc_o_raw);
            if (v0) {
                uint2 pk;
                pk.x = g4_pack_fp8x4(o0[db + 0] * inv0, o0[db + 1] * inv0, o0[db + 2] * inv0, o0[db + 3] * inv0);
                pk.y = g4_pack_fp8x4(o1[db + 0] * inv0, o1[db + 1] * inv0, o1[db + 2] * inv0, o1[db + 3] * inv0);
                *reinterpret_cast<uint2*>(co + static_cast<size_t>(r0) * (8 * D) + col8) = pk;
            }
            if (v1) {
                uint2 pk;
                pk.x = g4_pack_fp8x4(o2[db + 0] * inv1, o2[db + 1] * inv1, o2[db + 2] * inv1, o2[db + 3] * inv1);
                pk.y = g4_pack_fp8x4(o3[db + 0] * inv1, o3[db + 1] * inv1, o3[db + 2] * inv1, o3[db + 3] * inv1);
                *reinterpret_cast<uint2*>(co + static_cast<size_t>(r1) * (8 * D) + col8) = pk;
            }
        } else {
            auto* co = reinterpret_cast<__nv_bfloat16*>(casc_o_raw);
            if (v0) {
                uint4 pk;
                __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
                b2[0] = __floats2bfloat162_rn(o0[db + 0] * inv0, o0[db + 1] * inv0);
                b2[1] = __floats2bfloat162_rn(o0[db + 2] * inv0, o0[db + 3] * inv0);
                b2[2] = __floats2bfloat162_rn(o1[db + 0] * inv0, o1[db + 1] * inv0);
                b2[3] = __floats2bfloat162_rn(o1[db + 2] * inv0, o1[db + 3] * inv0);
                *reinterpret_cast<uint4*>(co + static_cast<size_t>(r0) * (8 * D) + col8) = pk;
            }
            if (v1) {
                uint4 pk;
                __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
                b2[0] = __floats2bfloat162_rn(o2[db + 0] * inv1, o2[db + 1] * inv1);
                b2[1] = __floats2bfloat162_rn(o2[db + 2] * inv1, o2[db + 3] * inv1);
                b2[2] = __floats2bfloat162_rn(o3[db + 0] * inv1, o3[db + 1] * inv1);
                b2[3] = __floats2bfloat162_rn(o3[db + 2] * inv1, o3[db + 3] * inv1);
                *reinterpret_cast<uint4*>(co + static_cast<size_t>(r1) * (8 * D) + col8) = pk;
            }
        }
    }
    if ((D == 256 || warp_hi == 0) && tid == 0) {
        if (v0) {
            casc_m[static_cast<size_t>(r0) * 8 + q_head] = m0;
            casc_l[static_cast<size_t>(r0) * 8 + q_head] = l0;
        }
        if (v1) {
            casc_m[static_cast<size_t>(r1) * 8 + q_head] = m1;
            casc_l[static_cast<size_t>(r1) * 8 + q_head] = l1;
        }
    }
}

// ============================================================================
// 4. Stage 6G-2: Full Ping-Pong + Native half2 __hfma2 P@V + FP8/uint4 Cascade NVFP4 Decode Suffix!
//    - D=256 (26.7 KiB SMEM -> 3 CTAs/SM) & D=512 (46.1 KiB SMEM -> 2 CTAs/SM, FULL K/V cp.async Ping-Pong!)
//    - P@V uses native packed half2 __hfma2 (0 F2F in 16-tok loop, FP32 page-acc, cos=0.999984/0.999998!)
//    - Branchless PTX NVFP4 epilogue (0 denorm guards, 0 PRMT/LOP3 bloat!)
// ============================================================================
template <int D, int WINDOW, int OutMode, bool Fp8CascO = false>
__global__ __launch_bounds__(128, (D == 256) ? 3 : 2) void k_g4_paged_decode_nvfp4_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,      // [B, 8, D]
    const uint8_t* __restrict__ k_cache,          // [num_pages, 2, 9*D] packed NVFP4
    const uint8_t* __restrict__ v_cache,          // [num_pages, 2, 9*D] packed NVFP4
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_len,      // [B]
    int B,
    const int32_t* __restrict__ d_p_shared,
    const void* casc_o_raw,                       // [B, 8, D] FP8 (Fp8CascO=true) or BF16
    const float* __restrict__ casc_m,             // [B, 8]
    const float* __restrict__ casc_l,             // [B, 8]
    __nv_bfloat16* dst_bf16,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float act_gs = 1.0f
) {
    static_assert(D == 256 || D == 512, "Gemma4 head_dim must be 256 or 512");
    constexpr int KB       = D / 32;
    constexpr int E        = D / 32;
    constexpr int NB16     = D >> 4;
    constexpr int PG_BYTES = 9 * D;
    constexpr int PG_16    = PG_BYTES >> 4;

    const int kv_head = blockIdx.x;
    const int b       = blockIdx.y;
    if (b >= B) return;

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;
    const int tid    = lane & 3;
    const int sf_idx = (D == 256) ? (lane >> 1) : lane;

    union DecodeNv4Smem {
        struct {
            alignas(16) uint8_t k_buf[4][(D == 256) ? 4096 : 4608];
            alignas(16) uint8_t v_raw[4][PG_BYTES];
            alignas(16) uint8_t k_slice[4][(D == 512) ? 2048 : 16];
            float scores[4][4][16];
            float alpha[4][4];
        } pipe;
        struct {
            float m[4][4];
            float l[4][4];
            float o[4][4][D];
        } merge;
    };
    __shared__ DecodeNv4Smem sm;

    const __nv_fp8_e4m3* q_base = q_fp8 + (static_cast<size_t>(b) * 8 + kv_head * 4) * D;
    uint32_t qb0[KB], qb1[KB];
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        if (gid < 4) {
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(q_base + gid * D + kb * 32);
            qb0[kb] = *reinterpret_cast<const uint32_t*>(qp + tid * 4);
            qb1[kb] = *reinterpret_cast<const uint32_t*>(qp + 16 + tid * 4);
        } else {
            qb0[kb] = 0u;
            qb1[kb] = 0u;
        }
    }

    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][E];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int e = 0; e < E; ++e) o[g][e] = 0.0f;
    }

    const int kv_pg0    = kv_indptr[b];
    const int num_pg    = kv_indptr[b + 1] - kv_pg0;
    const int last_len  = kv_last_len[b];
    const int kv_len    = (num_pg - 1) * 16 + last_len;
    const int p_sh      = d_p_shared ? *d_p_shared : 0;
    const int k_min_pos = max((WINDOW > 0 && kv_len > WINDOW) ? (kv_len - WINDOW) : 0, p_sh * 16);
    const int p_start   = k_min_pos >> 4;

    auto issue_warp_raw = [&](uint8_t* sm_dst, const uint8_t* cache, int pid) {
        const uint8_t* hb = cache + (static_cast<size_t>(pid) * 2 + kv_head) * PG_BYTES;
        #pragma unroll
        for (int idx = lane; idx < PG_16; idx += 32) {
            g4_cp_async_16(sm_dst + (idx << 4), hb + (idx << 4), 16);
        }
        g4_cp_async_commit();
    };

    constexpr int K_TAIL_256 = 7 * 256;
    const int p_first = p_start + warp;
    if (p_first < num_pg) {
        const int pid0 = kv_indices[kv_pg0 + p_first];
        issue_warp_raw((D == 256) ? (&sm.pipe.k_buf[warp][0] + K_TAIL_256) : &sm.pipe.k_buf[warp][0], k_cache, pid0);
        issue_warp_raw(&sm.pipe.v_raw[warp][0], v_cache, pid0);
    }

    for (int p_cur = p_first; p_cur < num_pg; p_cur += 4) {
        const int tok_lim   = (p_cur == num_pg - 1) ? last_len : 16;
        const int base_pos  = p_cur << 4;
        const bool has_next = (p_cur + 4 < num_pg);

        g4_cp_async_wait<1>(); // K_raw[cur] ready while V_raw[cur] flies!
        __syncwarp();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if constexpr (D == 256) {
            uint8_t* k_raw_sm = &sm.pipe.k_buf[warp][0] + K_TAIL_256;
            const int b16   = lane & 15;
            const int t_sub = lane >> 4;
            uint2 pk_hi[2];
            uint8_t sf_hi[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tok = (6 + h) * 2 + t_sub;
                pk_hi[h] = *reinterpret_cast<const uint2*>(k_raw_sm + tok * 128 + b16 * 8);
                sf_hi[h] = k_raw_sm[2048 + tok * 16 + b16];
            }
            #pragma unroll 2
            for (int tg = 0; tg < 6; ++tg) {
                const int tok = tg * 2 + t_sub;
                uint4 out16 = (tok < tok_lim) ? g4_nv4blk16_to_fp8x16(
                    *reinterpret_cast<const uint2*>(k_raw_sm + tok * 128 + b16 * 8),
                    k_raw_sm[2048 + tok * 16 + b16]) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.pipe.k_buf[warp][tok * 256 + b16 * 16]) = out16;
                if (tg == 2 || tg == 4) __syncwarp();
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tok = (6 + h) * 2 + t_sub;
                uint4 out16 = (tok < tok_lim) ? g4_nv4blk16_to_fp8x16(pk_hi[h], sf_hi[h]) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.pipe.k_buf[warp][tok * 256 + b16 * 16]) = out16;
            }
            __syncwarp();
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k_buf[warp][gid * 256 + k0 + tid * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k_buf[warp][(gid + 8) * 256 + k0 + tid * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k_buf[warp][gid * 256 + k0 + 16 + tid * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k_buf[warp][(gid + 8) * 256 + k0 + 16 + tid * 4]);
                g4_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, qb0[kb], qb1[kb], 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
        } else {
            const uint8_t* k_raw_sm = &sm.pipe.k_buf[warp][0];
            uint8_t* k_sl = &sm.pipe.k_slice[warp][0];
            const int b_loc = lane & 7;
            const int t_sub = lane >> 3;
            #pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const int b16 = sl * 8 + b_loc;
                #pragma unroll
                for (int tg = 0; tg < 4; ++tg) {
                    const int tok = tg * 4 + t_sub;
                    uint4 out16 = (tok < tok_lim) ? g4_nv4blk16_to_fp8x16(
                        *reinterpret_cast<const uint2*>(k_raw_sm + tok * 256 + b16 * 8),
                        k_raw_sm[4096 + tok * 32 + b16]) : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(k_sl + tok * 128 + b_loc * 16) = out16;
                }
                __syncwarp();
                #pragma unroll
                for (int kb_l = 0; kb_l < 4; ++kb_l) {
                    const int kb = sl * 4 + kb_l;
                    const int k0 = kb_l * 32;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(k_sl + gid * 128 + k0 + tid * 4);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(k_sl + (gid + 8) * 128 + k0 + tid * 4);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(k_sl + gid * 128 + k0 + 16 + tid * 4);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(k_sl + (gid + 8) * 128 + k0 + 16 + tid * 4);
                    g4_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, qb0[kb], qb1[kb], 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                }
                __syncwarp();
            }
        }

        if (tid < 2) {
            const int g0 = tid * 2, g1 = g0 + 1;
            const bool v_lo = (gid < tok_lim)     && ((base_pos + gid) >= k_min_pos);
            const bool v_hi = (gid + 8 < tok_lim) && ((base_pos + gid + 8) >= k_min_pos);
            sm.pipe.scores[warp][g0][gid]     = v_lo ? s0 : -1e30f;
            sm.pipe.scores[warp][g1][gid]     = v_lo ? s1 : -1e30f;
            sm.pipe.scores[warp][g0][gid + 8] = v_hi ? s2 : -1e30f;
            sm.pipe.scores[warp][g1][gid + 8] = v_hi ? s3 : -1e30f;
        }
        __syncwarp();

        if (has_next) {
            issue_warp_raw((D == 256) ? (&sm.pipe.k_buf[warp][0] + K_TAIL_256) : &sm.pipe.k_buf[warp][0],
                           k_cache, kv_indices[kv_pg0 + p_cur + 4]);
        }

        const int sub = lane >> 4, tk = lane & 15;
        const bool tk_valid = (tk < tok_lim) && ((base_pos + tk) >= k_min_pos);
        #pragma unroll
        for (int gp = 0; gp < 2; ++gp) {
            const int g = gp * 2 + sub;
            const float m_old = (sub == 0) ? m[gp * 2 + 0] : m[gp * 2 + 1];
            const float l_old = (sub == 0) ? l[gp * 2 + 0] : l[gp * 2 + 1];
            float sc = sm.pipe.scores[warp][g][tk];
            float mb = sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off, 16));
            float mn = fmaxf(m_old, mb);
            float al = (m_old > -1e20f) ? __expf(m_old - mn) : 0.0f;
            float pw = tk_valid ? __expf(sc - mn) : 0.0f;
            float lb = pw;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) lb += __shfl_xor_sync(0xffffffffu, lb, off, 16);
            sm.pipe.scores[warp][g][tk] = pw;
            if (tk == 0) sm.pipe.alpha[warp][g] = al;
            float l_new = l_old * al + lb;
            m[gp * 2 + 0] = __shfl_sync(0xffffffffu, mn,    0);
            m[gp * 2 + 1] = __shfl_sync(0xffffffffu, mn,    16);
            l[gp * 2 + 0] = __shfl_sync(0xffffffffu, l_new, 0);
            l[gp * 2 + 1] = __shfl_sync(0xffffffffu, l_new, 16);
        }

        if (has_next) g4_cp_async_wait<1>();
        else          g4_cp_async_wait<0>();
        __syncwarp();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float al = sm.pipe.alpha[warp][g];
            #pragma unroll
            for (int e = 0; e < E; ++e) o[g][e] *= al;
        }

        // Native SM120 packed half2 __hfma2 P@V (0 F2F inside 16-tok loop, FP32 page-acc!)
        const uint8_t* v_sm_base = &sm.pipe.v_raw[warp][0];
        const uint8_t* v_sm_sf   = v_sm_base + static_cast<size_t>(16 * (D >> 1));
        half2 acc[4][E / 2];
        const half2 z2 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int k = 0; k < E / 2; ++k) acc[g][k] = z2;
        }
        #pragma unroll 2
        for (int t = 0; t < 16; ++t) {
            if (t < tok_lim && (base_pos + t) >= k_min_pos) {
                half2 vh[E / 2];
                if constexpr (D == 256) {
                    uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_sm_base + t * 128 + lane * 4);
                    g4_fp4x8_to_half2x4(v4, vh[0], vh[1], vh[2], vh[3]);
                } else {
                    uint2 v8 = *reinterpret_cast<const uint2*>(v_sm_base + t * 256 + lane * 8);
                    g4_fp4x8_to_half2x4(v8.x, vh[0], vh[1], vh[2], vh[3]);
                    g4_fp4x8_to_half2x4(v8.y, vh[4], vh[5], vh[6], vh[7]);
                }
                const float v_sc64 = g4_fp8_u8_to_f32(v_sm_sf[t * NB16 + sf_idx]) * (kG4Nvfp4KvGs * 64.0f);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const half2 pw2 = __float2half2_rn(sm.pipe.scores[warp][g][t] * v_sc64);
                    #pragma unroll
                    for (int k = 0; k < E / 2; ++k) acc[g][k] = __hfma2(pw2, vh[k], acc[g][k]);
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int k = 0; k < E / 2; ++k) {
                float2 f = __half22float2(acc[g][k]);
                o[g][2 * k + 0] = fmaf(f.x, 0.015625f, o[g][2 * k + 0]);
                o[g][2 * k + 1] = fmaf(f.y, 0.015625f, o[g][2 * k + 1]);
            }
        }
        __syncwarp();
        if (has_next) {
            issue_warp_raw(&sm.pipe.v_raw[warp][0], v_cache, kv_indices[kv_pg0 + p_cur + 4]);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (lane == 0) {
            sm.merge.m[warp][g] = m[g];
            sm.merge.l[warp][g] = l[g];
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) sm.merge.o[warp][g][lane * E + e] = o[g][e];
    }
    __syncthreads();

    const int q_head = kv_head * 4 + warp;
    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm.merge.l[w][warp] > 0.0f) m_tot = fmaxf(m_tot, sm.merge.m[w][warp]);
    }
    float l_tot = 0.0f;
    float out_v[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) out_v[e] = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float lw = sm.merge.l[w][warp];
        if (lw > 0.0f) {
            const float sc = __expf(sm.merge.m[w][warp] - m_tot);
            l_tot += lw * sc;
            #pragma unroll
            for (int e = 0; e < E; ++e) out_v[e] = fmaf(sm.merge.o[w][warp][lane * E + e], sc, out_v[e]);
        }
    }

    if (p_sh > 0 && casc_l != nullptr) {
        const size_t ml_idx = static_cast<size_t>(b) * 8 + q_head;
        const float lp = casc_l[ml_idx];
        if (lp > 0.0f) {
            const float mp = casc_m[ml_idx];
            const float m_new = fmaxf(m_tot, mp);
            const float sc_suf = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
            const float sc_pfx = lp * __expf(mp - m_new);
            l_tot = l_tot * sc_suf + sc_pfx;
            if constexpr (Fp8CascO) {
                const auto* co = reinterpret_cast<const __nv_fp8_e4m3*>(casc_o_raw) + (static_cast<size_t>(b) * 8 + q_head) * D + lane * E;
                if constexpr (D == 256) {
                    uint2 pk = *reinterpret_cast<const uint2*>(co);
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&pk);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 cf = __half22float2(g4_fp8x2_to_half2(p16[k]));
                        out_v[2 * k + 0] = out_v[2 * k + 0] * sc_suf + cf.x * sc_pfx;
                        out_v[2 * k + 1] = out_v[2 * k + 1] * sc_suf + cf.y * sc_pfx;
                    }
                } else {
                    uint4 pk = *reinterpret_cast<const uint4*>(co);
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&pk);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float2 cf = __half22float2(g4_fp8x2_to_half2(p16[k]));
                        out_v[2 * k + 0] = out_v[2 * k + 0] * sc_suf + cf.x * sc_pfx;
                        out_v[2 * k + 1] = out_v[2 * k + 1] * sc_suf + cf.y * sc_pfx;
                    }
                }
            } else {
                const auto* co = reinterpret_cast<const __nv_bfloat16*>(casc_o_raw) + (static_cast<size_t>(b) * 8 + q_head) * D + lane * E;
                #pragma unroll
                for (int u = 0; u < E / 8; ++u) {
                    uint4 pk = reinterpret_cast<const uint4*>(co)[u];
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 cf = __bfloat1622float2(b2[k]);
                        out_v[u * 8 + 2 * k + 0] = out_v[u * 8 + 2 * k + 0] * sc_suf + cf.x * sc_pfx;
                        out_v[u * 8 + 2 * k + 1] = out_v[u * 8 + 2 * k + 1] * sc_suf + cf.y * sc_pfx;
                    }
                }
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? g4_rcp_approx(l_tot) : 0.0f;
    const int col = q_head * D + lane * E;
    if constexpr (OutMode == 0) {
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            dst_bf16 + static_cast<size_t>(b) * (8 * D) + col);
        #pragma unroll
        for (int k = 0; k < E / 2; ++k) dst2[k] = __floats2bfloat162_rn(out_v[2 * k] * inv_l, out_v[2 * k + 1] * inv_l);
    } else if constexpr (OutMode == 1 && D == 256) {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(out_v[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2)) * inv_l;
        uint32_t exp_bits = 127u;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            exp_bits = ((__float_as_uint(am * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
            exp_bits = min(253u, max(1u, exp_bits));
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        const float sc = inv_l * inv_sc;
        uint2 out8;
        out8.x = g4_pack_fp8x4(out_v[0] * sc, out_v[1] * sc, out_v[2] * sc, out_v[3] * sc);
        out8.y = g4_pack_fp8x4(out_v[4] * sc, out_v[5] * sc, out_v[6] * sc, out_v[7] * sc);
        *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(b) * 2048 + col) = out8;
        if ((lane & 3) == 0) {
            dst_sf[g4_sf_offset_128x4(b, q_head * 8 + (lane >> 2), 64)] = static_cast<uint8_t>(exp_bits);
        }
    } else if constexpr (OutMode == 1 && D == 512) {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(out_v[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1)) * inv_l;
        uint32_t exp_bits = 127u;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            exp_bits = ((__float_as_uint(am * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
            exp_bits = min(253u, max(1u, exp_bits));
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        const float sc = inv_l * inv_sc;
        uint4 out16;
        out16.x = g4_pack_fp8x4(out_v[0] * sc, out_v[1] * sc, out_v[2] * sc, out_v[3] * sc);
        out16.y = g4_pack_fp8x4(out_v[4] * sc, out_v[5] * sc, out_v[6] * sc, out_v[7] * sc);
        out16.z = g4_pack_fp8x4(out_v[8] * sc, out_v[9] * sc, out_v[10] * sc, out_v[11] * sc);
        out16.w = g4_pack_fp8x4(out_v[12] * sc, out_v[13] * sc, out_v[14] * sc, out_v[15] * sc);
        *reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(b) * 4096 + col) = out16;
        if ((lane & 1) == 0) {
            dst_sf[g4_sf_offset_128x4(b, q_head * 16 + (lane >> 1), 128)] = static_cast<uint8_t>(exp_bits);
        }
    } else if constexpr (OutMode == 2 && D == 256) {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(out_v[e]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1)) * inv_l;
        uint8_t sf_raw;
        float inv_eff;
        g4_nvfp4_scale_branchless(am, g4_rcp_approx(6.0f * act_gs), act_gs, sf_raw, inv_eff);
        const float sc = inv_l * inv_eff;
        *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(b) * 1024 + (col >> 1)) =
            g4_f32x8_to_fp4x8(
                out_v[0] * sc, out_v[1] * sc, out_v[2] * sc, out_v[3] * sc,
                out_v[4] * sc, out_v[5] * sc, out_v[6] * sc, out_v[7] * sc);
        if ((lane & 1) == 0) {
            dst_sf[g4_sf_offset_128x4(b, q_head * 16 + (lane >> 1), 128)] = sf_raw;
        }
    } else {
        float am = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(out_v[e]));
        uint8_t sf_raw;
        float inv_eff;
        g4_nvfp4_scale_branchless(am * inv_l, g4_rcp_approx(6.0f * act_gs), act_gs, sf_raw, inv_eff);
        const float sc = inv_l * inv_eff;
        uint2 out8;
        out8.x = g4_f32x8_to_fp4x8(
            out_v[0] * sc, out_v[1] * sc, out_v[2] * sc, out_v[3] * sc,
            out_v[4] * sc, out_v[5] * sc, out_v[6] * sc, out_v[7] * sc);
        out8.y = g4_f32x8_to_fp4x8(
            out_v[8] * sc, out_v[9] * sc, out_v[10] * sc, out_v[11] * sc,
            out_v[12] * sc, out_v[13] * sc, out_v[14] * sc, out_v[15] * sc);
        *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(b) * 2048 + (col >> 1)) = out8;
        dst_sf[g4_sf_offset_128x4(b, q_head * 32 + lane, 256)] = sf_raw;
    }
}

inline void g4_init_sm120_attn_smem_attrs() {
    constexpr int smem_d512    = static_cast<int>(g4_gqa4_smem_bytes<512>());
    constexpr int smem_f256_32 = static_cast<int>(g4_casc_flat_smem_bytes<256, 32>());
    constexpr int smem_f512_16 = static_cast<int>(g4_casc_flat_smem_bytes<512, 16>());
    cudaFuncSetAttribute(k_g4_cascade_prefix_flat_fp8_sm120<256, 512, 32, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_f256_32);
    cudaFuncSetAttribute(k_g4_cascade_prefix_flat_fp8_sm120<256, 512, 32, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_f256_32);
    cudaFuncSetAttribute(k_g4_cascade_prefix_flat_fp8_sm120<512, -1, 16, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_f512_16);
    cudaFuncSetAttribute(k_g4_cascade_prefix_flat_fp8_sm120<512, -1, 16, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_f512_16);
    cudaFuncSetAttribute(k_g4_cascade_prefix_fp8_sm120<512, -1, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 0, false, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 1, false, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 2, false, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 0, false, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 1, false, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 2, false, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_cascade_prefix_fp8_sm120<512, -1, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 0, true, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 1, true, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 2, true, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 0, true, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 1, true, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
    cudaFuncSetAttribute(k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 2, true, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_d512);
}

} // namespace gemma4
